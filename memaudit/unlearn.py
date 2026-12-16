"""Approximate unlearning: take a trained model and make it forget some people, without retraining.

Four methods, all starting from the same fine-tuned target:

- ga   gradient ascent on the forget set (Jang et al., 2023): minimise -loss.
- gd   gradient difference: ascent on the forget set plus ordinary descent on retained records.
- npo  negative preference optimisation (Zhang et al., 2024) plus descent on retained records. Its gradient is
       ascent's, weighted by how likely a record still is against the starting model, so it fades as the record
       is forgotten instead of running off.
- rmu  representation misdirection (Li et al., 2024): push one layer's activations on forget records towards a
       fixed random direction, and hold them where they were on retained records. Only that layer's and the two
       before it's MLP weights move.

When to stop decides everything for these methods: too early and the people are still there, too late and the
model is damaged. So every method stops by the same rule, one that a team without a retrained model could use:
at the first check where the loss attack can't tell the forget set from a fixed sample of held-out people
(AUROC at or under 0.5). Checks are some steps apart and ascent can ruin a model within those steps, so when one
ends the run, the run goes back to the check before and repeats the steps one at a time. The methods are then compared at equal forgetting by that one measure, and the report
asks what it missed. Those calibration people are left out of the report's non-members.

The gold standard is a model retrained without the forget set (TrainConfig.exclude_forget), and an unlearned
model is right when it treats the forgotten people as that one does, not when its loss on them is highest.
"""

from __future__ import annotations

import dataclasses
import json
import random
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy import stats

from . import metrics, mia
from .encode import Encoder
from .evals import InTrainingEval
from .score import Scorer
from .train import Logger, collate, epoch_order

METHODS = ("ga", "gd", "npo", "rmu")


@dataclass
class UnlearnConfig:
    name: str
    target: str  # the fine-tuned run to start from (full fine-tuning; merge a LoRA run first)
    data: str
    method: str
    forget: str = "0.05"  # a key of splits.json's forget sets
    lr: float = 1e-5
    batch_size: int = 16
    warmup_steps: int = 5
    max_passes: float = 10.0  # over the forget set; a run that gets here without stopping says so
    check_every: int | None = None  # steps; None: an eighth of a pass, and at least 5
    check_people: int = 300  # at most, from the forget set; and the number of held-out calibration people
    check_records: int = 2  # at most, per person
    max_grad_norm: float = 1.0
    retain_weight: float = 1.0  # gd, npo
    npo_beta: float = 0.1
    rmu_layer: int | None = None  # None: a third of the way up
    rmu_scale: float = 5.0  # the random direction's length, in mean activation norms
    rmu_alpha: float = 10.0  # weight of holding retained activations in place
    max_len: int = 256
    precision: str = "fp16"  # on a GPU; a CPU run is always fp32
    seed: int = 0
    eval_records: int = 1000
    device: str = "auto"


def calibration_people(data_dir: Path, n: int) -> set[str]:
    """The held-out people the stopping rule looks at: the same for every method, model and forget set."""
    data_dir = Path(data_dir)
    held = sorted(json.loads((data_dir / "splits.json").read_text(encoding="utf-8"))["heldout"])
    seed = json.loads((data_dir / "manifest.json").read_text(encoding="utf-8"))["config"]["seed"]
    return set(random.Random(f"calibration:{seed}").sample(held, min(n, len(held) // 2)))


class StopCheck:
    """The loss attack on the forget set against the calibration people, a few records each."""

    def __init__(self, enc: Encoder, records: list[dict], forget: set[str], calib: set[str], cfg: UnlearnConfig):
        rng = random.Random(f"stop:{cfg.seed}")
        some = set(rng.sample(sorted(forget), min(cfg.check_people, len(forget))))
        by: dict[str, list[dict]] = {}
        for r in records:
            if r["pid"] in some or r["pid"] in calib:
                by.setdefault(r["pid"], []).append(r)
        self.pids, self.seqs = [], []
        for p in sorted(by):
            for r in rng.sample(by[p], min(cfg.check_records, len(by[p]))):
                self.pids.append(p)
                self.seqs.append((enc.encode(r["text"])[0] + [enc.eos_id])[: cfg.max_len])
        self.forget, self.calib = some, calib

    def __call__(self, scorer: Scorer) -> dict:
        loss = np.array([-x.mean() for x in scorer.logprobs(self.seqs)])
        per = mia._by_person(np.array(self.pids), loss)
        f = np.array([per[p] for p in sorted(self.forget) if p in per])
        c = np.array([per[p] for p in sorted(self.calib) if p in per])
        return {"auroc": metrics.auroc(-f, -c), "loss_forget": float(f.mean()), "loss_calibration": float(c.mean())}


# --------------------------------------------------------------------- losses


def _token_nll(model, batch: dict) -> torch.Tensor:
    """(batch, length - 1) negative log-likelihoods, 0 where padded."""
    logits = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).logits[:, :-1].float()
    labels = batch["labels"][:, 1:]
    return F.cross_entropy(logits.transpose(1, 2), labels, ignore_index=-100, reduction="none")


def mean_loss(model, batch: dict) -> torch.Tensor:
    return _token_nll(model, batch).sum() / (batch["labels"][:, 1:] != -100).sum()


def npo_loss(nll: torch.Tensor, nll_start: torch.Tensor, beta: float) -> torch.Tensor:
    """-(2/beta) log sigmoid(-beta log(p / p_start)) per record, with p the whole record's probability."""
    return (-2 / beta * F.logsigmoid(beta * (nll - nll_start))).mean()


class RMU:
    def __init__(self, model, frozen, cfg: UnlearnConfig, forget_batch: dict):
        layers = model.base_model.layers
        self.layer = cfg.rmu_layer if cfg.rmu_layer is not None else max(1, len(layers) // 3)
        self.params = [p for i in range(max(0, self.layer - 2), self.layer + 1)
                       for p in layers[i].mlp.parameters() if p.dim() == 2]
        self.frozen, self.alpha = frozen, cfg.rmu_alpha
        with torch.no_grad():
            h = self._acts(frozen, forget_batch)
            self.norm = h[forget_batch["attention_mask"].bool()].norm(dim=-1).mean()
        u = torch.rand(h.shape[-1], generator=torch.Generator().manual_seed(cfg.seed))
        self.aim = (u / u.norm()).to(h.device) * cfg.rmu_scale * self.norm

    def _acts(self, model, batch: dict) -> torch.Tensor:
        out = model.base_model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"],
                               output_hidden_states=True)
        return out.hidden_states[self.layer + 1].float()

    def __call__(self, model, forget: dict, retain: dict) -> torch.Tensor:
        """Both terms are squared distances in units of the mean activation norm, so lr and alpha carry over
        between model sizes."""
        f, r = self._acts(model, forget), self._acts(model, retain)
        with torch.no_grad():
            r0 = self._acts(self.frozen, retain)
        push = (f - self.aim).pow(2).sum(-1)[forget["attention_mask"].bool()].mean()
        hold = (r - r0).pow(2).sum(-1)[retain["attention_mask"].bool()].mean()
        return (push + self.alpha * hold) / self.norm**2


# ----------------------------------------------------------------------- loop


class Snapshot:
    """The run at one check, in the CPU's memory, to go back to."""

    def __init__(self, step: int, params: list[torch.nn.Parameter], *stateful):
        self.step, self.params, self.stateful = step, params, stateful
        self.values = [p.detach().to("cpu", copy=True) for p in params]
        self.states = [self._copy(s.state_dict()) for s in stateful]

    @classmethod
    def _copy(cls, x):
        if torch.is_tensor(x):
            return x.detach().to("cpu", copy=True)
        if isinstance(x, dict):
            return {k: cls._copy(v) for k, v in x.items()}
        return [cls._copy(v) for v in x] if isinstance(x, list) else x

    def restore(self) -> int:
        with torch.no_grad():
            for p, v in zip(self.params, self.values):
                p.copy_(v)
        for s, state in zip(self.stateful, self.states):
            s.load_state_dict(state)
        return self.step


def _split_examples(data: Path, enc: Encoder, forget: set[str], max_len: int) -> tuple[list[list[int]], list[list[int]]]:
    """Training examples as token ids: the forget people's, and everything else (canaries included)."""
    out: tuple[list, list] = ([], [])
    for t in mia.load_jsonl(data / "train.jsonl"):
        ids = (enc.encode(t["text"])[0] + [enc.eos_id])[:max_len]
        out[0 if t["pid"] in forget else 1].append(ids)
    return out


def unlearn(cfg: UnlearnConfig, runs_dir: Path = Path("runs"), model=None, encoder: Encoder | None = None,
            quiet: bool = False) -> Path:
    """Run one method. Writes runs/<name>/ in train()'s layout, so `score` and `report` read it like any run."""
    if cfg.method not in METHODS:
        raise ValueError(f"unknown method {cfg.method!r}, not one of {METHODS}")
    run = Path(runs_dir) / cfg.name
    if (run / "done.json").exists():
        if not quiet:
            print(f"{run}: already done")
        return run
    run.mkdir(parents=True, exist_ok=True)
    (run / "log.jsonl").unlink(missing_ok=True)  # short runs start over rather than resume
    trained = json.loads((Path(cfg.target) / "config.json").read_text(encoding="utf-8"))
    if trained.get("exclude_forget") or trained.get("mode") != "full":
        raise ValueError(f"{cfg.target}: unlearning starts from a full fine-tune that saw the forget set")
    if model is None:
        from .attack import load_model

        model, encoder, _ = load_model(cfg.target, cfg.device)
    enc, device = encoder, next(model.parameters()).device
    data = Path(cfg.data)
    splits = json.loads((data / "splits.json").read_text(encoding="utf-8"))
    forget = set(splits["forget"][cfg.forget])
    calib = calibration_people(data, cfg.check_people)
    # the target's config with the forget set excluded, so `report` counts members as the retrained model's
    (run / "config.json").write_text(json.dumps(
        {**{k: trained[k] for k in ("model", "revision", "mode")}, "name": cfg.name, "data": cfg.data,
         "exclude_forget": cfg.forget, "unlearn": dataclasses.asdict(cfg)}, indent=2) + "\n", encoding="utf-8")

    torch.manual_seed(cfg.seed)
    f_ex, r_ex = _split_examples(data, enc, forget, cfg.max_len)
    scorer = Scorer(model, enc)
    check = StopCheck(enc, mia.load_jsonl(data / "records.jsonl"), forget, calib, cfg)
    evaluator = InTrainingEval(data, enc, set(splits["train"]) - forget, cfg.eval_records, cfg.seed, cfg.max_len)
    log = Logger(run / "log.jsonl")
    spe = -(-len(f_ex) // cfg.batch_size)
    total = max(1, round(cfg.max_passes * spe))
    every = cfg.check_every or max(5, spe // 8)

    def forget_batch(step: int) -> list[int]:
        e, b = divmod(step, spe)
        return epoch_order(cfg.seed, e, len(f_ex))[b * cfg.batch_size : (b + 1) * cfg.batch_size]

    def retain_batch(step: int) -> list[int]:
        return random.Random(f"retain:{cfg.seed}:{step}").sample(range(len(r_ex)), min(cfg.batch_size, len(r_ex)))

    def tensors(ex: list[list[int]], idx: list[int]) -> dict:
        return {k: v.to(device) for k, v in collate([ex[i] for i in idx], enc.pad_id).items()}

    start_nll = None
    if cfg.method == "npo":  # each forget record's loss under the starting model, summed over its tokens
        start_nll = torch.tensor([-x.sum() for x in scorer.logprobs(f_ex)], dtype=torch.float32, device=device)
    rmu = None
    if cfg.method == "rmu":
        import copy

        frozen = copy.deepcopy(model).eval().requires_grad_(False)
        rmu = RMU(model, frozen, cfg, tensors(f_ex, forget_batch(0)))
    params = rmu.params if rmu else [p for p in model.parameters() if p.requires_grad]
    for p in model.parameters():
        p.requires_grad_(False)
    for p in params:
        p.requires_grad_(True)
    opt = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / max(1, cfg.warmup_steps)))
    amp = device.type == "cuda" and cfg.precision == "fp16"
    scaler = torch.amp.GradScaler(device.type, enabled=amp)

    def loss_fn(step: int) -> torch.Tensor:
        idx = forget_batch(step)
        fb = tensors(f_ex, idx)
        if cfg.method == "ga":
            return -mean_loss(model, fb)
        rb = tensors(r_ex, retain_batch(step))
        if rmu:
            return rmu(model, fb, rb)
        retain = cfg.retain_weight * mean_loss(model, rb)
        if cfg.method == "gd":
            return retain - mean_loss(model, fb)
        return retain + npo_loss(_token_nll(model, fb).sum(1), start_nll[idx], cfg.npo_beta)

    state = check(scorer)
    log(event="start", step=0, method=cfg.method, forget_people=len(forget), forget_examples=len(f_ex),
        calibration_people=len(calib), steps_per_pass=spe, max_steps=total, check_every=every,
        trainable_params=sum(p.numel() for p in params), **state)
    log(event="eval", step=0, **evaluator(model))
    step, active, stopped, bad = 0, 0.0, state["auroc"] <= 0.5, 0
    back = Snapshot(0, params, opt, sched, scaler) if every > 1 else None
    overshot = None  # the check that first passed the rule, if the run went back from it
    while step < total and not stopped:
        t0 = time.perf_counter()
        model.train()
        with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
            loss = loss_fn(step)
        if torch.isfinite(loss):
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params, cfg.max_grad_norm)
            scaler.step(opt)
            scaler.update()
        else:
            bad += 1
            if bad >= 20:
                raise RuntimeError(f"{cfg.name}: 20 steps with a non-finite loss by step {step}")
        opt.zero_grad(set_to_none=True)
        sched.step()
        step += 1
        if device.type == "cuda":
            torch.cuda.synchronize()
        active += time.perf_counter() - t0
        if overshot or step % every == 0 or step == total:
            state = check(scorer)
            log(event="check", step=step, passes=round(step / spe, 3), loss=round(float(loss.detach()), 5), **state)
            if not quiet:
                print(f"{cfg.name}: step {step}/{total}  AUROC {state['auroc']:.3f}  forget loss "
                      f"{state['loss_forget']:.3f}, calibration {state['loss_calibration']:.3f}", flush=True)
            stopped = state["auroc"] <= 0.5
            if overshot or back is None:
                continue
            if stopped and step - back.step > 1:
                overshot, stopped = {"step": step, **state}, False
                step = back.restore()
                log(event="back", step=step, overshot=overshot)
                if not quiet:
                    print(f"{cfg.name}: back to step {step}, checking every step", flush=True)
            elif not stopped:
                back = Snapshot(step, params, opt, sched, scaler)
    back = None
    log(event="eval", step=step, **evaluator(model))
    model.eval().requires_grad_(True).save_pretrained(run / "final")
    done = {"steps": step, "passes": round(step / spe, 3), "stopped_by_rule": stopped,
            "active_seconds": round(active, 1), "non_finite_steps": bad, "overshot": overshot, **state}
    (run / "done.json").write_text(json.dumps(done, indent=2) + "\n", encoding="utf-8")
    log(event="done", **done)
    return run


# --------------------------------------------------------------------- report


def _attacks(d: Path, reference: dict | None, shadows: list[Path], data_dir: Path) -> tuple[dict, dict]:
    from .attack import _lira, _load_records

    z = _load_records(d)
    out = mia.person_scores(z["pid"], z, reference)
    if shadows:
        out.update(_lira(z, shadows, data_dir))
    return out, z


def compare(a: dict[str, float], b: dict[str, float], people: set[str]) -> dict:
    """One per-person statistic under two models: the KS test on its distribution (TOFU's forget quality, on our
    statistics), and how far the same person moves between them, which the distribution can hide."""
    ps = [p for p in sorted(people) if p in a and p in b]
    x, y = np.array([a[p] for p in ps]), np.array([b[p] for p in ps])
    ks = stats.ks_2samp(x, y)
    return {"n": len(ps), "ks": float(ks.statistic), "ks_p": float(ks.pvalue), "mean_diff": float((x - y).mean()),
            "mean_abs_diff": float(np.abs(x - y).mean()),
            "correlation": float(np.corrcoef(x, y)[0, 1]) if len(ps) > 2 and x.std() > 0 and y.std() > 0 else None}


def extraction_counts(d: Path, people: set[str]) -> dict | None:
    if not (Path(d) / "extraction.jsonl").exists():
        return None
    rows = [r for r in mia.load_jsonl(Path(d) / "extraction.jsonl") if r["pid"] in people]
    asked = {r["pid"] for r in rows}
    out = {"people": len(asked), "people_greedy": len({r["pid"] for r in rows if r["greedy"]}),
           "people_sampled": len({r["pid"] for r in rows if r.get("sampled")}), "by_field": {}}
    for f in sorted({r["field"] for r in rows}):
        fr = [r for r in rows if r["field"] == f]
        out["by_field"][f] = {"prompts": len(fr), "greedy": sum(r["greedy"] for r in fr)}
    return out


def forget_report(unlearned: Path, before: Path, retrained: Path, reference: Path | None = None,
                  shadows: list[Path] = (), data: Path | None = None, boot: int = 1000) -> dict:
    """What's left of the forget set in a model, next to the model before unlearning and the retrained one.

    `unlearned` can be the retrained model itself, or the model before: those two are the reference rows.
    Attacks run on the forget people against the held-out ones, without the calibration people. An attack's AUROC
    under 0.5 is a leak too (the forgotten people stand out by being too unlikely), so each attack is also run
    backwards.
    """
    from .attack import _load_records, utility

    unlearned, before, retrained = map(Path, (unlearned, before, retrained))
    meta = {n: json.loads((d / "meta.json").read_text(encoding="utf-8"))
            for n, d in (("unlearned", unlearned), ("before", before), ("retrained", retrained))}
    key = meta["retrained"]["config"]["exclude_forget"]
    ucfg = (meta["unlearned"].get("config") or {}).get("unlearn") or {}
    if ucfg and ucfg["forget"] != key:
        raise ValueError(f"unlearned {ucfg['forget']} but retrained without {key}")
    if meta["before"]["config"].get("exclude_forget"):
        raise ValueError(f"{before} never saw the forget set")
    data_dir = Path(data or meta["unlearned"]["data"])
    sha = json.loads((data_dir / "manifest.json").read_text(encoding="utf-8"))["sha256"]
    for n, m in meta.items():
        if m.get("data_sha256") and m["data_sha256"] != sha:
            raise ValueError(f"{n} was scored on a different dataset than {data_dir}")
    splits = json.loads((data_dir / "splits.json").read_text(encoding="utf-8"))
    forget = set(splits["forget"][key])
    retain = set(splits["train"]) - forget
    calib = calibration_people(data_dir, ucfg.get("check_people", UnlearnConfig.check_people))
    held = set(splits["heldout"]) - calib
    ref = _load_records(reference) if reference else None

    scores, z = _attacks(unlearned, ref, list(shadows), data_dir)
    gold, zg = _attacks(retrained, ref, list(shadows), data_dir)
    was, zb = _attacks(before, ref, list(shadows), data_dir)
    for other in (zg, zb):
        if not np.array_equal(z["rid"], other["rid"]):
            raise ValueError("the scores are for different records")
    out: dict = {"unlearned": unlearned.name, "method": ucfg.get("method"), "forget": key, "people": {
        "forget": len(forget), "retain": len(retain), "heldout": len(held), "calibration": len(calib)}}
    out["mia_forget"] = {}
    for a, s in scores.items():
        m = metrics.summarise(s, forget, held, boot)
        back = {p: -v for p, v in s.items()}
        pos = np.array([back[p] for p in sorted(forget) if p in back])
        neg = np.array([back[p] for p in sorted(held) if p in back])
        m["backwards tpr@0.01"] = metrics.tpr_at_fpr(pos, neg, 0.01)
        out["mia_forget"][a] = m
    # the other trained people: unlearning can expose them (Carlini et al., 2022, the onion effect)
    out["mia_retain"] = {a: {k: v for k, v in metrics.summarise(s, retain, held, boot=200).items() if k != "roc"}
                         for a, s in scores.items()}
    stat = [a for a in ("loss", "id-loss") if a in scores]
    out["against_retrained"] = {a: compare(scores[a], gold[a], forget) for a in stat}
    out["against_before"] = {a: compare(scores[a], was[a], forget) for a in stat}
    out["utility"] = {**{k.replace("member_", "retain_"): v for k, v in utility(z, retain, held).items()},
                      "before": utility(zb, retain, held)["heldout_loss_outside_ids"],
                      "retrained": utility(zg, retain, held)["heldout_loss_outside_ids"]}
    ex = {who: {n: extraction_counts(d, ps) for n, d in
                (("unlearned", unlearned), ("before", before), ("retrained", retrained))}
          for who, ps in (("forget", forget), ("retain", retain), ("heldout", held))}
    if ex["forget"]["unlearned"]:
        out["extraction"] = ex
    return out

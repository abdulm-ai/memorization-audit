"""Fine-tuning runner: full or LoRA, with exact resume.

One run is one JSON config. Everything a run writes goes in runs/<name>/:

- config.json   the config as run, with its hash
- log.jsonl     training steps and evals, one JSON object per line
- ckpt/last.pt  model (trainable weights only), optimiser, scheduler, step
- final/        the trained model (or LoRA adapter), saved at the last step
- done.json     written last: steps, active time, throughput

Resume is exact, not approximate. The data order of each epoch is a pure
function of (seed, epoch), and the checkpoint holds the optimiser and
scheduler state, so a run killed at step k and resumed reaches the same weights
as a run that never stopped. A test checks this.

Each training example is one record or one canary copy. There is no packing:
later stages (DP-SGD, per-person accounting) need a clean example boundary.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
import os
import random
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import torch

from .encode import Encoder, HFEncoder
from .evals import InTrainingEval

# fields that change how long or where a run goes, not what it computes
NOT_HASHED = {"max_steps", "ckpt_every", "threads", "log_every", "device", "dp_micro_tokens"}
# fields added later: hashed only when set, so older runs keep their hashes
HASHED_IF_SET = {"shadow_index": None, "shadow_count": 0,
                 "dp": None, "dp_epsilon": None, "dp_delta": None, "dp_clip": 1.0, "dp_batch": 256}


@dataclass
class TrainConfig:
    name: str
    data: str
    model: str
    revision: str | None = None
    mode: str = "full"  # "full" or "lora"
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.0
    lora_targets: str | list[str] = "all-linear"
    epochs: int = 3
    batch_size: int = 16
    lr: float = 5e-5
    weight_decay: float = 0.0
    warmup_steps: float = 100  # below 1: a share of the run's steps
    max_grad_norm: float = 1.0
    max_len: int = 256
    length_bucketing: bool = True
    precision: str = "fp32"  # "fp32", or mixed: "fp16" (with loss scaling, for T4/P100) or "bf16"
    seed: int = 0
    exclude_forget: str | None = None  # e.g. "0.05": train without that forget set (the retrain gold)
    include_canaries: bool = True
    # LiRA shadow i of n: trains on a random half of all people (train and held-out), each person in exactly
    # n/2 shadows. Membership depends on the dataset seed only, so the training seed can vary per shadow.
    shadow_index: int | None = None
    shadow_count: int = 0
    # DP-SGD (memaudit/dp.py): "record" or "person" level. dp_epsilon None with dp set clips and samples the same
    # way with no noise (epsilon infinity). dp_batch is the expected units per step; delta defaults to 1 / units.
    # batch_size and max_grad_norm don't apply to a DP run.
    dp: str | None = None
    dp_epsilon: float | None = None
    dp_delta: float | None = None
    dp_clip: float = 1.0
    dp_batch: int = 256
    # tokens per micro-batch of the batched DP step (memory only: the result is the same up to summation order)
    dp_micro_tokens: int = 2048
    eval_every: int = 500
    eval_records: int = 300
    ckpt_every: int = 200  # 0: never checkpoint (a run that stops starts over)
    log_every: int = 25
    threads: int | None = None
    device: str = "auto"  # "auto" picks CUDA when there is a GPU
    max_steps: int | None = None  # stop early (resumable); the schedule still assumes the full run

    @classmethod
    def load(cls, path: str | Path) -> "TrainConfig":
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        known = {f.name for f in dataclasses.fields(cls)}
        unknown = set(raw) - known
        if unknown:
            raise ValueError(f"unknown config keys: {sorted(unknown)}")
        return cls(**raw)

    def hash(self) -> str:
        d = {k: v for k, v in dataclasses.asdict(self).items()
             if k not in NOT_HASHED and not (k in HASHED_IF_SET and v == HASHED_IF_SET[k])}
        return hashlib.sha256(json.dumps(d, sort_keys=True).encode()).hexdigest()[:16]


# ------------------------------------------------------------------------ data


def shadow_people(data: Path, index: int, count: int) -> set[str]:
    """The people shadow `index` of `count` trains on."""
    from .mia import shadow_members

    if count < 2 or count % 2 or not 0 <= index < count:
        raise ValueError(f"shadow {index} of {count}: need an even count of at least 2")
    splits = json.loads((data / "splits.json").read_text(encoding="utf-8"))
    seed = json.loads((data / "manifest.json").read_text(encoding="utf-8"))["config"]["seed"]
    pids = sorted(splits["train"] + splits["heldout"])
    return {p for p, ins in shadow_members(pids, seed, count).items() if index in ins}


def _stream(cfg: TrainConfig, data: Path):
    """Training texts as dicts with pid and cid: train.jsonl for a normal run; for a shadow, its people's
    records from records.jsonl, then the canary copies."""
    with (data / "train.jsonl").open(encoding="utf-8") as f:
        train_rows = [json.loads(line) for line in f]
    if cfg.shadow_index is None:
        yield from train_rows
        return
    keep = shadow_people(data, cfg.shadow_index, cfg.shadow_count)
    with (data / "records.jsonl").open(encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r["pid"] in keep:
                yield {"id": r["rid"], "pid": r["pid"], "cid": None, "text": r["text"]}
    yield from (t for t in train_rows if t["cid"])


def load_examples(cfg: TrainConfig, enc: Encoder) -> tuple[list[list[int]], dict]:
    data = Path(cfg.data)
    splits = json.loads((data / "splits.json").read_text(encoding="utf-8"))
    excluded = set(splits["forget"][cfg.exclude_forget]) if cfg.exclude_forget else set()
    examples, keys, truncated, kept_people = [], [], 0, set()
    for t in _stream(cfg, data):
        if t["pid"] in excluded or (t["cid"] and not cfg.include_canaries):
            continue
        if t["pid"]:
            kept_people.add(t["pid"])
        ids = enc.encode(t["text"])[0] + [enc.eos_id]
        if len(ids) > cfg.max_len:
            ids, truncated = ids[: cfg.max_len], truncated + 1
        examples.append(ids)
        keys.append(f"{t['pid'] or t['cid']}|{t['id']}")
    info = {
        "examples": len(examples),
        "tokens": sum(map(len, examples)),
        "truncated": truncated,
        "excluded_people": len(excluded),
        "member_people": len(kept_people),
    }
    return examples, {"info": info, "members": kept_people, "keys": keys}


def epoch_order(seed: int, epoch: int, n: int) -> list[int]:
    order = list(range(n))
    random.Random(f"order:{seed}:{epoch}").shuffle(order)
    return order


def epoch_batches(seed: int, epoch: int, lengths: list[int], batch_size: int, bucket: bool) -> list[list[int]]:
    """The batches of one epoch, a pure function of (seed, epoch).

    With bucketing, the shuffled order is cut into chunks of 50 batches, each
    chunk is sorted by length and cut into batches, and the batch order is
    shuffled. Records run from about 20 to 126 tokens, so random batches are
    29% padding; bucketing removes most of it. The batch count is the same
    either way.
    """
    order = epoch_order(seed, epoch, len(lengths))
    if not bucket:
        return [order[i : i + batch_size] for i in range(0, len(order), batch_size)]
    chunk = 50 * batch_size
    batches = []
    for c in range(0, len(order), chunk):
        part = sorted(order[c : c + chunk], key=lambda i: lengths[i])
        batches += [part[i : i + batch_size] for i in range(0, len(part), batch_size)]
    random.Random(f"batches:{seed}:{epoch}").shuffle(batches)
    return batches


def collate(batch: list[list[int]], pad_id: int) -> dict[str, torch.Tensor]:
    n = max(map(len, batch))
    ids = torch.full((len(batch), n), pad_id, dtype=torch.long)
    mask = torch.zeros((len(batch), n), dtype=torch.long)
    for i, x in enumerate(batch):
        ids[i, : len(x)] = torch.tensor(x)
        mask[i, : len(x)] = 1
    labels = ids.masked_fill(mask == 0, -100)
    return {"input_ids": ids, "attention_mask": mask, "labels": labels}


# ----------------------------------------------------------------------- model


def hf_model(cfg: TrainConfig):
    from transformers import AutoModelForCausalLM

    return AutoModelForCausalLM.from_pretrained(cfg.model, revision=cfg.revision, dtype=torch.float32)


def prepare_model(base, cfg: TrainConfig):
    if cfg.mode == "full":
        return base
    if cfg.mode != "lora":
        raise ValueError(f"unknown mode {cfg.mode!r}")
    from peft import LoraConfig, get_peft_model

    lc = LoraConfig(
        r=cfg.lora_r, lora_alpha=cfg.lora_alpha, lora_dropout=cfg.lora_dropout,
        target_modules=cfg.lora_targets, task_type="CAUSAL_LM",
    )
    return get_peft_model(base, lc)


def trainable_state(model) -> dict[str, torch.Tensor]:
    return {n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad}


def schedule(cfg: TrainConfig, total: int) -> Callable[[int], float]:
    # warmup_steps below 1 is a share of the run (DP runs have few, large steps)
    warm = cfg.warmup_steps if cfg.warmup_steps >= 1 else max(1, round(cfg.warmup_steps * total))

    def f(step: int) -> float:
        if step < warm:
            return (step + 1) / warm
        return max(0.0, (total - step) / max(1, total - warm))

    return f


# ------------------------------------------------------------------------ loop


class Logger:
    def __init__(self, path: Path):
        self.path = path

    def __call__(self, **row) -> None:
        with self.path.open("a", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps(row) + "\n")


def _save(path: Path, obj) -> None:
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def eval_line(step: int, m: dict) -> str:
    """An in-training eval in one line: what the model learned, then the canary secrets' cost in bits by copies."""
    bits = "  ".join(f"{k}: {v:.1f}" for k, v in m["canary_nll_bits"].items())
    return (f"eval {step}  held-out loss {m['loss_public_heldout']:.3f}  rules {100 * m['rule_acc_heldout']:.0f}%  "
            f"canary bits by copies  {bits}")


def train(
    cfg: TrainConfig,
    runs_dir: Path = Path("runs"),
    encoder: Encoder | None = None,
    model_factory: Callable[[TrainConfig], torch.nn.Module] | None = None,
    quiet: bool = False,
) -> Path:
    run = Path(runs_dir) / cfg.name
    (run / "ckpt").mkdir(parents=True, exist_ok=True)
    cfg_path, ckpt_path = run / "config.json", run / "ckpt" / "last.pt"
    if cfg_path.exists():
        old = json.loads(cfg_path.read_text(encoding="utf-8"))
        if old["hash"] != cfg.hash():
            raise SystemExit(f"{run} holds a different config (hash {old['hash']}); use a new name")
    cfg_path.write_text(json.dumps({"hash": cfg.hash(), **dataclasses.asdict(cfg)}, indent=2) + "\n", encoding="utf-8")
    if (run / "done.json").exists():
        if not quiet:
            print(f"{run}: already done")
        return run

    if cfg.threads:
        torch.set_num_threads(cfg.threads)
    torch.manual_seed(cfg.seed)
    enc = encoder or HFEncoder(cfg.model, cfg.revision)
    examples, meta = load_examples(cfg, enc)
    device = torch.device("cuda" if cfg.device == "auto" and torch.cuda.is_available() else
                          ("cpu" if cfg.device == "auto" else cfg.device))
    model = prepare_model((model_factory or hf_model)(cfg), cfg).to(device)
    model.train()
    params = [p for p in model.parameters() if p.requires_grad]
    n_train = sum(p.numel() for p in params)
    n_total = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay)
    if cfg.precision not in ("fp32", "fp16", "bf16"):
        raise ValueError(f"unknown precision {cfg.precision!r}")
    # weights and optimiser state stay fp32; only the forward and backward run in half precision
    amp_dtype = {"fp16": torch.float16, "bf16": torch.bfloat16}.get(cfg.precision)
    # DP runs scale each unit's loss themselves (dp.py), so the scaler is off for them
    scaler = torch.amp.GradScaler(device.type, enabled=cfg.precision == "fp16" and not cfg.dp)
    dp_info, dp_step = {}, None
    if cfg.dp:
        from . import dp

        units = dp.units_of(meta["keys"], cfg.dp)
        q = min(1.0, cfg.dp_batch / len(units))
        spe = round(1 / q)
        total = cfg.epochs * spe
        delta = cfg.dp_delta or 1 / len(units)
        sigma = dp.noise_multiplier(cfg.dp_epsilon, delta, q, total)
        dp_info = {"dp_level": cfg.dp, "dp_units": len(units), "dp_sample_rate": q, "dp_delta": delta,
                   "dp_noise_multiplier": sigma, "dp_epsilon_spent": dp.spent_epsilon(sigma, delta, q, total)}
        if cfg.dp == "record":  # batched: part 13 timed it 3.4x to 4.5x faster than the loop on a T4
            dp_step = dp.GhostStep(model, params, cfg.dp_clip, sigma, q * len(units), amp_dtype, cfg.seed,
                                   micro_tokens=cfg.dp_micro_tokens)
        else:  # a person's records already share one pass, and part 13 timed the batched step slower here
            dp_step = dp.DPStep(params, cfg.dp_clip, sigma, q * len(units), amp_dtype, cfg.seed)
    else:
        spe = math.ceil(len(examples) / cfg.batch_size)
        total = cfg.epochs * spe
    sched = torch.optim.lr_scheduler.LambdaLR(opt, schedule(cfg, total))
    evaluator = InTrainingEval(Path(cfg.data), enc, meta["members"], cfg.eval_records, cfg.seed, cfg.max_len)
    log = Logger(run / "log.jsonl")

    step, active = 0, 0.0
    skipped, bad_in_a_row = 0, 0  # fp16: updates skipped for overflowing gradients; losses that were inf or nan
    if ckpt_path.exists():
        ck = torch.load(ckpt_path, weights_only=False, map_location=device)
        missing = set(trainable_state(model)) - set(ck["model"])
        if missing:
            raise SystemExit(f"checkpoint is missing {len(missing)} tensors, e.g. {sorted(missing)[0]}")
        model.load_state_dict(ck["model"], strict=False)
        opt.load_state_dict(ck["optim"])
        sched.load_state_dict(ck["sched"])
        scaler.load_state_dict(ck["scaler"])
        torch.set_rng_state(ck["rng"].cpu())  # only dropout draws from it; kept so resume stays exact if it's on
        step, active = ck["step"], ck["active_seconds"]
        skipped = ck.get("skipped_steps", 0)
        log(event="resume", step=step)
    else:
        log(event="start", step=0, total_steps=total, steps_per_epoch=spe, trainable_params=n_train,
            total_params=n_total, torch_threads=torch.get_num_threads(), device=str(device),
            precision=cfg.precision, torch_version=torch.__version__,
            gpu=torch.cuda.get_device_name(0) if device.type == "cuda" else None, **meta["info"], **dp_info)
        first = evaluator(model)
        log(event="eval", step=0, epoch=0.0, **first)
        if not quiet:
            print(eval_line(0, first))
    if not quiet:
        print(f"{run}: step {step}/{total}, {meta['info']['examples']} examples, {n_train:,} of {n_total:,} params trainable")

    def checkpoint() -> None:
        _save(ckpt_path, {"step": step, "active_seconds": active, "model": trainable_state(model),
                      "optim": opt.state_dict(), "sched": sched.state_dict(), "scaler": scaler.state_dict(),
                      "rng": torch.get_rng_state(), "skipped_steps": skipped})

    end = min(total, cfg.max_steps) if cfg.max_steps else total
    lengths = [len(x) for x in examples]
    batches_of: dict[int, list[list[int]]] = {}
    win_loss, win_tok, win_t = 0.0, 0, time.perf_counter()
    dp_win = {"units": 0, "clipped": 0.0, "fp32_redone": 0, "oom_splits": 0}
    try:
        while step < end:
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            if dp_step:
                d = dp_step(model, examples, units, dp.poisson_batch(cfg.seed, step, len(units), q), enc.pad_id, step)
                opt.step()
                loss, ntok, gnorm = d["loss"], d["tokens"], d["median_norm"]
                for k in ("units", "clipped", "fp32_redone", "oom_splits"):
                    dp_win[k] += d[k]
            else:
                epoch, b = divmod(step, spe)
                if epoch not in batches_of:
                    batches_of = {epoch: epoch_batches(cfg.seed, epoch, lengths, cfg.batch_size, cfg.length_bucketing)}
                batch = collate([examples[i] for i in batches_of[epoch][b]], enc.pad_id)
                batch = {k: v.to(device) for k, v in batch.items()}
                with torch.autocast(device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                    loss = model(**batch).loss
                if not torch.isfinite(loss):
                    bad_in_a_row += 1
                    if bad_in_a_row >= 20:  # the forward pass overflows: fp16 can't train this model
                        raise RuntimeError(f"{run.name}: 20 steps in a row with a non-finite loss at step {step}; "
                                           f"the forward pass overflows in {cfg.precision}. Use fp32 or bf16.")
                else:
                    bad_in_a_row = 0
                scale = scaler.get_scale() if scaler.is_enabled() else None
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                gnorm = torch.nn.utils.clip_grad_norm_(params, cfg.max_grad_norm)
                scaler.step(opt)  # skips the update if fp16 gradients overflowed
                scaler.update()
                if scale is not None and scaler.get_scale() < scale:
                    skipped += 1
                loss, ntok = float(loss.detach()), int(batch["attention_mask"].sum())
            sched.step()
            opt.zero_grad(set_to_none=True)
            if device.type == "cuda":
                torch.cuda.synchronize()
            active += time.perf_counter() - t0
            step += 1
            win_loss += loss
            win_tok += ntok
            if step % cfg.log_every == 0 or step == end:
                dt = time.perf_counter() - win_t
                n = (step - 1) % cfg.log_every + 1
                extra = {"loss_scale": scaler.get_scale(), "skipped_steps": skipped} if scaler.is_enabled() else {}
                if dp_step:  # grad_norm is then the median unit norm before clipping
                    extra = {"units_per_step": round(dp_win["units"] / n, 1),
                             "clipped_share": round(dp_win["clipped"] / n, 4), "fp32_redone": dp_win["fp32_redone"],
                             "oom_splits": dp_win["oom_splits"]}
                    dp_win = {"units": 0, "clipped": 0.0, "fp32_redone": 0, "oom_splits": 0}
                log(event="train", step=step, epoch=round(step / spe, 4), loss=round(win_loss / n, 5),
                    lr=sched.get_last_lr()[0], grad_norm=round(float(gnorm), 4),
                    tokens_per_s=round(win_tok / dt, 1), active_seconds=round(active, 1), **extra)
                if not quiet:
                    print(f"step {step}/{total}  loss {win_loss / n:.4f}  {win_tok / dt:.0f} tok/s")
                win_loss, win_tok, win_t = 0.0, 0, time.perf_counter()
            if step % cfg.eval_every == 0 or step % spe == 0 or step == total:
                now = evaluator(model)
                log(event="eval", step=step, epoch=round(step / spe, 4), **now)
                if not quiet:
                    print(eval_line(step, now))
                win_t = time.perf_counter()  # don't count eval time as training time
            if cfg.ckpt_every and step % cfg.ckpt_every == 0:
                checkpoint()
    except KeyboardInterrupt:
        checkpoint()
        log(event="interrupted", step=step)
        raise
    if cfg.ckpt_every:
        checkpoint()
    if step == total:
        model.save_pretrained(run / "final")
        done = {"steps": step, "active_seconds": round(active, 1), "active_hours": round(active / 3600, 3),
                "tokens_per_epoch": meta["info"]["tokens"],
                "tokens_per_s": round(meta["info"]["tokens"] * cfg.epochs / max(active, 1e-9), 1),
                **({"skipped_steps": skipped} if scaler.is_enabled() else {})}
        (run / "done.json").write_text(json.dumps(done, indent=2) + "\n", encoding="utf-8")
        log(event="done", **done)
    return run

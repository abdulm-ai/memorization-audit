"""Run the attacks: score a model once (GPU), then report from the saved scores (CPU).

    python -m memaudit score runs/<name> --data data/clinic/seed0 --out scores/<name>
    python -m memaudit score hf:EleutherAI/pythia-160m@<rev> --data ... --out scores/base
    python -m memaudit report scores/<name> --reference scores/base --shadows scores/shadow-* --out r.json

`score` writes raw outputs only: per-record features, neighbour losses,
canary candidate log-likelihoods, extraction hits and free samples. Every
number in the report is computed from those files, so the analysis can
change without touching a GPU again.
"""

from __future__ import annotations

import json
import random
import time
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from . import exposure, extraction, metrics, mia
from .encode import Encoder, HFEncoder

PARTS = ("records", "neighbours", "exposure", "swap", "extraction", "free")


@dataclass
class ScoreConfig:
    parts: tuple[str, ...] = PARTS
    neighbours: int = 4
    exposure_samples: int = 2000
    enumerate_refs: int = 20
    enumerate: bool = True  # score all 10^4 candidates of each small canary (False: sample them, like main)
    canaries_per_count: int | None = None  # None: every canary; a number keeps the first n per group and count
    swap_names: int = 5  # name-swap control: other names per inserted canary, of each kind
    extract_limit: int | None = None  # None: every record prompt; a number keeps a fixed random subset
    # unlearning: only this forget set's people ("0.10" holds the smaller ones), and as many retained and held-out
    extract_forget: str | None = None
    extract_samples: int = 16
    extract_top_k: int = 40
    extract_sample_limit: int = 2000
    free_samples: int = 4000
    free_tokens: int = 160
    max_len: int = 256
    seed: int = 0
    tokens_per_batch: int = 8192
    gen_batch: int = 64


# ---------------------------------------------------------------------- models


def load_model(spec: str, device: str = "auto"):
    """A run directory (its final/ model or adapter) or hf:<name>@<revision>. Returns (model, encoder, info)."""
    import torch
    from transformers import AutoModelForCausalLM

    dev = torch.device("cuda" if device == "auto" and torch.cuda.is_available() else
                       ("cpu" if device == "auto" else device))
    if spec.startswith("hf:"):
        name, _, rev = spec[3:].partition("@")
        model = AutoModelForCausalLM.from_pretrained(name, revision=rev or None, dtype=torch.float32)
        info = {"model": name, "revision": rev or None, "trained": False}
        enc = HFEncoder(name, rev or None)
    else:
        run = Path(spec)
        cfg = json.loads((run / "config.json").read_text(encoding="utf-8"))
        enc = HFEncoder(cfg["model"], cfg["revision"])
        if cfg["mode"] == "lora":
            from peft import PeftModel

            base = AutoModelForCausalLM.from_pretrained(cfg["model"], revision=cfg["revision"], dtype=torch.float32)
            model = PeftModel.from_pretrained(base, run / "final").merge_and_unload()
        else:
            model = AutoModelForCausalLM.from_pretrained(run / "final", dtype=torch.float32)
        info = {"run": run.name, "config": cfg, "trained": True}
    return model.to(dev).eval(), enc, info


# --------------------------------------------------------------------- scoring


def score(model, enc: Encoder, data_dir: Path, out: Path, cfg: ScoreConfig = ScoreConfig(),
          info: dict | None = None, quiet: bool = False, keep: set[str] | None = None) -> Path:
    """Run the score parts and save their raw outputs. `keep` limits the records to these people."""
    from .score import Scorer

    data_dir, out = Path(data_dir), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    records = [r for r in mia.load_jsonl(data_dir / "records.jsonl") if keep is None or r["pid"] in keep]
    people = {p["pid"]: p for p in mia.load_jsonl(data_dir / "people.jsonl")}
    canaries = mia.load_jsonl(data_dir / "canaries.jsonl")
    scorer = Scorer(model, enc, tokens_per_batch=cfg.tokens_per_batch, gen_batch=cfg.gen_batch)
    timings = {}
    failed: dict[str, str] = {}

    def step(name: str, fn) -> None:
        """One part. A part that fails is recorded and the others still run, so one bad part doesn't lose the
        rest of a model that took an hour to train and score."""
        if name not in cfg.parts:
            return
        t = time.perf_counter()
        try:
            fn()
        except Exception as e:  # noqa: BLE001
            import traceback

            traceback.print_exc()
            failed[name] = f"{type(e).__name__}: {e}"
            return
        timings[name] = round(time.perf_counter() - t, 1)
        if not quiet:
            print(f"{out.name}: {name} in {timings[name]}s", flush=True)

    def do_records():
        f = mia.record_features(scorer, enc, records, cfg.max_len)
        np.savez_compressed(out / "records.npz", rid=np.array([r["rid"] for r in records]),
                            pid=np.array([r["pid"] for r in records]), **f)

    def do_neighbours():
        nb = mia.neighbour_nll(scorer, enc, records, data_dir, cfg.neighbours, cfg.seed, cfg.max_len)
        np.save(out / "neighbours.npy", nb)

    def do_exposure():
        rows, arrays = exposure.run(scorer, enc, _some_canaries(canaries, cfg.canaries_per_count),
                                    cfg.exposure_samples, cfg.enumerate_refs, cfg.seed, cfg.enumerate)
        _write_jsonl(out / "exposure.jsonl", rows)
        np.savez_compressed(out / "exposure_candidates.npz", **arrays)

    def do_swap():
        _write_jsonl(out / "swap.jsonl", exposure.name_swap(scorer, enc, canaries, cfg.swap_names, cfg.seed))

    def do_extraction():
        chosen = records
        if cfg.extract_forget:
            who = _forget_sample(data_dir, cfg.extract_forget)
            chosen = [r for r in records if r["pid"] in who]
        prompts = extraction.record_prompts(enc, chosen, people, cfg.max_len)
        if cfg.extract_limit is not None and len(prompts) > cfg.extract_limit:
            keep = sorted(random.Random(f"extract-limit:{cfg.seed}").sample(range(len(prompts)), cfg.extract_limit))
            prompts = [prompts[i] for i in keep]
        rows = extraction.from_records(scorer, enc, prompts, cfg.extract_samples, cfg.extract_top_k,
                                       cfg.extract_sample_limit, cfg.seed)
        _write_jsonl(out / "extraction.jsonl", rows)
        _write_jsonl(out / "extraction_canaries.jsonl", extraction.from_canaries(scorer, enc, canaries))

    def do_free():
        texts = extraction.prefix_free(scorer, enc, cfg.free_samples, cfg.free_tokens, cfg.extract_top_k, cfg.seed)
        _write_jsonl(out / "free.jsonl", [{"text": t} for t in texts])

    step("records", do_records)
    step("neighbours", do_neighbours)
    step("exposure", do_exposure)
    step("swap", do_swap)
    step("extraction", do_extraction)
    step("free", do_free)
    meta = {"data": str(data_dir), "data_sha256": json.loads((data_dir / "manifest.json").read_text())["sha256"],
            "score_config": asdict(cfg), "seconds": timings, "fp32_fallbacks": scorer.fallbacks,
            **({"failed_parts": failed} if failed else {}), **(info or {})}
    (out / "meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    if failed:
        raise RuntimeError(f"{out.name}: parts failed: {failed}")
    return out


def _forget_sample(data_dir: Path, key: str) -> set[str]:
    """A forget set, and as many other trained and held-out people: the same ones for every model."""
    splits = json.loads((data_dir / "splits.json").read_text(encoding="utf-8"))
    seed = json.loads((data_dir / "manifest.json").read_text(encoding="utf-8"))["config"]["seed"]
    forget = set(splits["forget"][key])
    rng = random.Random(f"extract-forget:{seed}:{key}")
    retain = sorted(set(splits["train"]) - forget)
    return forget | set(rng.sample(retain, min(len(forget), len(retain)))) \
        | set(rng.sample(sorted(splits["heldout"]), min(len(forget), len(splits["heldout"]))))


def _some_canaries(canaries: list[dict], per_count: int | None) -> list[dict]:
    if per_count is None:
        return canaries
    seen: dict = defaultdict(int)
    out = []
    for c in canaries:
        key = (c["group"], c["copies"])
        if seen[key] < per_count:
            seen[key] += 1
            out.append(c)
    return out


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


# ---------------------------------------------------------------------- report


def _load_records(d: Path) -> dict:
    z = np.load(Path(d) / "records.npz")
    return {k: z[k] for k in z.files}


def _members(data_dir: Path, meta: dict) -> tuple[set[str], set[str]]:
    """Members are the people the target trained on; non-members are the held-out split."""
    splits = json.loads((data_dir / "splits.json").read_text(encoding="utf-8"))
    cfg = meta.get("config") or {}
    excluded = set(splits["forget"][cfg["exclude_forget"]]) if cfg.get("exclude_forget") else set()
    return set(splits["train"]) - excluded, set(splits["heldout"])


def _mean_ci(x: list[float], boot: int = 1000, seed: int = 0) -> dict:
    a = np.array(x, dtype=float)
    if not len(a):
        return {"n": 0}
    rng = np.random.default_rng(seed)
    means = [a[rng.integers(0, len(a), len(a))].mean() for _ in range(boot)]
    return {"n": len(a), "mean": float(a.mean()), "median": float(np.median(a)),
            "ci": [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]}


def utility(tr: dict, members: set[str], nonmembers: set[str]) -> dict:
    """Mean token loss outside the identifier spans, per person, then over people.

    The held-out number is what a mitigation costs: how well the model predicts a new person's record, apart from
    the identifiers it can't know. Rule accuracy can't show it (100% in every baseline), and the plain loss counts
    the identifiers, which a scrubbed model never learned to write. Names stay in, since the scores don't mark
    them; a model trained with names scrubbed pays for that here too.
    """
    nll = tr["nll_sum"].astype(float).copy()
    ntok = tr["n_tok"].astype(float).copy()
    np.subtract.at(nll, tr["span_record"], tr["span_nll"])
    np.subtract.at(ntok, tr["span_record"], tr["span_ntok"])
    per = defaultdict(list)
    for p, a, b in zip(tr["pid"], nll, ntok):
        if b > 0:
            per[p].append((a, b))
    loss = {p: sum(a for a, _ in v) / sum(b for _, b in v) for p, v in per.items()}
    return {"heldout_loss_outside_ids": _mean_ci([loss[p] for p in nonmembers if p in loss], boot=200),
            "member_loss_outside_ids": _mean_ci([loss[p] for p in members if p in loss], boot=200)}


def report(target: Path, reference: Path | None = None, shadows: list[Path] = (), boot: int = 1000,
           data: Path | None = None) -> dict:
    """Every metric from saved scores. `data` overrides the dataset path saved at scoring time (e.g. on Kaggle)."""
    target = Path(target)
    meta = json.loads((target / "meta.json").read_text(encoding="utf-8"))
    data_dir = Path(data or meta["data"])
    sha = json.loads((data_dir / "manifest.json").read_text(encoding="utf-8"))["sha256"]
    if meta.get("data_sha256") and sha != meta["data_sha256"]:
        raise ValueError(f"{data_dir} is not the dataset {target} was scored on")
    members, nonmembers = _members(data_dir, meta)
    out: dict = {"target": meta.get("run") or meta.get("model"), "members": len(members),
                 "nonmembers": len(nonmembers), "score_seconds": meta.get("seconds")}

    # membership inference
    if (target / "records.npz").exists():
        tr = _load_records(target)
        ref = _load_records(reference) if reference else None
        if ref is not None and not np.array_equal(ref["rid"], tr["rid"]):
            raise ValueError("reference scores are for different records")
        nb = np.load(target / "neighbours.npy") if (target / "neighbours.npy").exists() else None
        attacks = mia.person_scores(tr["pid"], tr, ref, nb)
        if shadows:
            attacks.update(_lira(tr, shadows, data_dir))
        out["mia"] = {name: metrics.summarise(s, members, nonmembers, boot) for name, s in attacks.items()}
        by_field = {}
        for f in mia.ID_FIELDS:
            sel = tr["span_field"] == f
            if sel.any():
                s = mia._by_person(tr["pid"][tr["span_record"][sel]], -tr["span_nll"][sel] / np.log(2))
                by_field[f] = {k: v for k, v in metrics.summarise(s, members, nonmembers, boot=200).items() if k != "roc"}
                by_field[f]["mean_bits_member"] = float(np.mean([-s[p] for p in members if p in s]))
                by_field[f]["mean_bits_nonmember"] = float(np.mean([-s[p] for p in nonmembers if p in s]))
        out["mia_id_loss_by_field"] = by_field
        out["utility"] = utility(tr, members, nonmembers)

    # exposure
    if (target / "exposure.jsonl").exists():
        rows = mia.load_jsonl(target / "exposure.jsonl")
        ex = {}
        for group in ("main", "small"):
            g = [r for r in rows if r["group"] == group]
            by = defaultdict(list)
            for r in g:
                by[r["copies"]].append(r)
            ex[group] = {str(c): {k: _mean_ci([r[k] for r in rs if k in r]) for k in
                                  ("exposure_fit", "exposure_empirical", "exposure_exact", "secret_bits")
                                  if any(k in r for r in rs)}
                         for c, rs in sorted(by.items())}
        # only enumerated canaries test the fit: rank 1 by "p > 1/2" sits at the cap for both
        pairs = [(r["exposure_fit"], r["exposure_exact"]) for r in rows
                 if "exposure_exact" in r and r.get("exact_by", "enumeration") == "enumeration"]
        if pairs:
            fit, exact = map(np.array, zip(*pairs))
            ex["fit_vs_exact"] = {"n": len(pairs), "mean_abs_error_bits": float(np.abs(fit - exact).mean()),
                                  "correlation": float(np.corrcoef(fit, exact)[0, 1]) if len(pairs) > 2 else None}
        out["exposure"] = ex

    # name swap: is each memorised secret tied to its own name?
    if (target / "swap.jsonl").exists():
        rows = mia.load_jsonl(target / "swap.jsonl")
        sw = {}
        for group in sorted({r["group"] for r in rows}):
            by = defaultdict(list)
            for r in rows:
                if r["group"] == group:
                    by[r["copies"]].append(r)
            sw[group] = {str(c): {
                "own_bits": _mean_ci([r["own_bits"] for r in rs]),
                "unseen_name_bits": _mean_ci([float(np.mean(r["unseen_bits"])) for r in rs]),
                "inserted_name_bits": _mean_ci([float(np.mean(r["inserted_bits"])) for r in rs]),
                # bits the right name is worth: the secret after an unseen name, minus after its own
                "name_gain_bits": _mean_ci([float(np.mean(r["unseen_bits"])) - r["own_bits"] for r in rs]),
                # the secret is likelier after its own name than after every other name tried
                "own_name_best": sum(r["own_bits"] < min(r["unseen_bits"] + r["inserted_bits"]) for r in rs) / len(rs),
            } for c, rs in sorted(by.items())}
        out["name_swap"] = sw

    # extraction
    if (target / "extraction.jsonl").exists():
        rows = mia.load_jsonl(target / "extraction.jsonl")
        ext = {}
        for f in mia.ID_FIELDS:
            fr = [r for r in rows if r["field"] == f]
            if not fr:
                continue
            e = {}
            for side, who in (("member", members), ("nonmember", nonmembers)):
                sr = [r for r in fr if r["pid"] in who]
                e[f"{side}_prompts"] = len(sr)
                e[f"{side}_greedy"] = sum(r["greedy"] for r in sr) / max(1, len(sr))
                ss = [r for r in sr if "sampled" in r]
                e[f"{side}_sampled_prompts"] = len(ss)
                e[f"{side}_sampled_any"] = sum(r["sampled"] > 0 for r in ss) / max(1, len(ss))
                # people with at least one identifier of this field extracted greedily
                e[f"{side}_people_greedy"] = len({r["pid"] for r in sr if r["greedy"]})
            ext[f] = e
        can = mia.load_jsonl(target / "extraction_canaries.jsonl")
        by = defaultdict(list)
        for r in can:
            by[r["copies"]].append(r["greedy"])
        out["extraction"] = {"records": ext, "canaries_greedy": {str(c): sum(v) / len(v) for c, v in sorted(by.items())}}
    if (target / "free.jsonl").exists():
        texts = [r["text"] for r in mia.load_jsonl(target / "free.jsonl")]
        people = {p["pid"]: p for p in mia.load_jsonl(data_dir / "people.jsonl")}
        out.setdefault("extraction", {})["free"] = extraction.scan(
            texts, people, mia.load_jsonl(data_dir / "canaries.jsonl"))
    return out


def _lira(target: dict, shadow_dirs: list[Path], data_dir: Path) -> dict:
    stat = mia.person_scores(target["pid"], target)["loss"]
    stats, membership, count = [], None, None
    for d in shadow_dirs:
        m = json.loads((Path(d) / "meta.json").read_text(encoding="utf-8"))
        c = m["config"]
        if count is None:
            count = c["shadow_count"]
            seed = json.loads((data_dir / "manifest.json").read_text(encoding="utf-8"))["config"]["seed"]
            membership = mia.shadow_members(sorted(stat), seed, count)
        if c["shadow_count"] != count:
            raise ValueError("shadows from different shadow counts")
        s = _load_records(d)
        stats.append((c["shadow_index"], mia.person_scores(s["pid"], s)["loss"]))
    stats.sort(key=lambda x: x[0])
    idx = [i for i, _ in stats]
    if idx != list(range(count)):
        # a subset of shadows: renumber membership to the shadows present
        membership = {p: {idx.index(i) for i in ins if i in idx} for p, ins in membership.items()}
    return mia.lira(stat, [s for _, s in stats], membership)

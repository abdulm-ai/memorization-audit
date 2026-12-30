"""Does unlearning some people expose the ones who were kept (the onion effect, Carlini et al., 2022)?

Attacks on the kept people against held-out ones, for the model before unlearning, the retrained one and the four
unlearned ones, with a paired bootstrap over people for each change. It needs the raw scores, which are too large
for the repo (about 12 MB per model), so results/unlearning/kept_people.json keeps what it computed.

    python scripts/kept_people.py --parts <unpacked parts 23 to 29> --baseline <unpacked parts 1 to 8> --out DIR

One file per dataset and seed. --only support-0 runs a single one, so the six can run side by side.
"""

import argparse
import functools
import json
from pathlib import Path

import numpy as np

from memaudit import attack, metrics
from memaudit.unlearn import UnlearnConfig, _attacks, calibration_people, extraction_counts

attack._load_records = functools.lru_cache(maxsize=None)(attack._load_records)  # the shadows are reused per model

PART = {("support", 0): 24, ("clinic", 0): 25, ("support", 1): 26, ("clinic", 1): 27, ("support", 2): 28, ("clinic", 2): 29}
HOME = {("clinic", 0): 1, ("support", 0): 2, ("clinic", 1): 3, ("clinic", 2): 4, ("support", 1): 5, ("support", 2): 6}
FORGET = {"01": "0.01", "05": "0.05", "10": "0.1"}


def shadows(base: Path, s: str, k: int, m: str) -> list[Path]:
    if (s, k, m) == ("clinic", 0, "pythia160m"):
        pat = "attacks/scores/shadow-pythia160m-lora-*of16"
    elif m == "pythia160m":
        pat = f"grid-part{HOME[s, k]}/scores/{s}-s{k}-{m}-shadow*of16"
    elif k == 0:
        pat = f"grid-part{7 if s == 'clinic' else 8}/scores/{s}-s0-{m}-shadow*of8"
    else:
        return []  # no shadows for the larger model on seeds 1 and 2
    return sorted(base.glob(pat))


def paired(a: dict, b: dict, kept: list, held: list, rng, boot: int = 200) -> list[float]:
    """95% interval of the AUROC under b minus the one under a, resampling the same people for both."""
    ks, hs = ([p for p in ps if p in a and p in b] for ps in (kept, held))
    A, B, C, D = (np.array([x[p] for p in ps]) for x, ps in ((a, ks), (b, ks), (a, hs), (b, hs)))
    d = []
    for _ in range(boot):
        i, j = rng.integers(len(ks), size=len(ks)), rng.integers(len(hs), size=len(hs))
        d.append(metrics.auroc(B[i], D[j]) - metrics.auroc(A[i], C[j]))
    return [float(x) for x in np.percentile(d, [2.5, 97.5])]


def found(s: dict, kept: list, held: list, fpr: float = 0.01) -> set:
    t = np.quantile([s[p] for p in held if p in s], 1 - fpr)
    return {p for p in kept if p in s and s[p] > t}


def run(parts: Path, base: Path, data_root: Path, s: str, k: int) -> list[dict]:
    rng, out = np.random.default_rng(0), []
    X, data = parts / f"part{PART[s, k]}" / "x" / "scores", data_root / s / f"seed{k}"
    splits = json.loads((data / "splits.json").read_text(encoding="utf-8"))
    held = sorted(set(splits["heldout"]) - calibration_people(data, UnlearnConfig.check_people))
    for m, fs in (("pythia160m", ("01", "05", "10")), ("pythia410m", ("05",))):
        ref = attack._load_records(base / f"grid-part{HOME[s, k]}/scores/{s}-s{k}-{m}-base")
        sh, stem = shadows(base, s, k, m), f"{s}-s{k}-{m}-full"
        before, _ = _attacks(X / f"{stem}-unlearn", ref, sh, data)
        for f in fs:
            key = FORGET[f] if FORGET[f] in splits["forget"] else "0.10"
            kept = sorted(set(splits["train"]) - set(splits["forget"][key]))
            wo = X / f"{stem}-wo{f}"
            if not wo.exists():  # some retrained models were trained with the sweep
                wo = parts / "part23/x/scores" / f"{stem}-wo{f}"
            row = {"set": s, "seed": k, "model": m, "forget": f, "kept": len(kept), "shadows": len(sh), "who": {}}
            dirs = {"before": X / f"{stem}-unlearn", "retrained": wo}
            dirs |= {u: X / f"{stem}-{u}{f}" for u in ("ga", "gd", "npo", "rmu")}
            for who, d in dirs.items():
                sc = before if who == "before" else _attacks(d, ref, sh, data)[0]
                r = {}
                for a in ("loss", "id-loss", "lira online"):
                    if a not in sc:
                        continue
                    pos, neg = (np.array([sc[a][p] for p in ps if p in sc[a]]) for ps in (kept, held))
                    r[a] = {"auroc": metrics.auroc(pos, neg), "tpr": metrics.tpr_at_fpr(pos, neg, 0.01)}
                    if who != "before":
                        r[a]["change_ci"] = paired(before[a], sc[a], kept, held, rng)
                        f0, f1 = found(before[a], kept, held), found(sc[a], kept, held)
                        r[a]["newly found"], r[a]["no longer found"] = len(f1 - f0), len(f0 - f1)
                ex = extraction_counts(d, set(kept)) or {}
                r["extracted"], r["asked"] = ex.get("people_greedy"), ex.get("people")
                row["who"][who] = r
            out.append(row)
            print(f"{s} s{k} {m} {f}: kept {len(kept)}, shadows {len(sh)}", flush=True)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--parts", type=Path, required=True)
    ap.add_argument("--baseline", type=Path, required=True)
    ap.add_argument("--data", type=Path, default=Path("data"))
    ap.add_argument("--only", help="one dataset and seed, e.g. support-0")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    for s, k in PART:
        if a.only in (None, f"{s}-{k}"):
            res = run(a.parts, a.baseline, a.data, s, k)
            (a.out / f"{s}-{k}.json").write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8")

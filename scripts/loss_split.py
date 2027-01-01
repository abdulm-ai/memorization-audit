"""Why the loss attack misses people after unlearning. Pythia-410M on support tickets, 5% forgotten, 3 seeds.

The attack scores a person by the mean over their records of the mean token loss. That splits exactly into the part
from emails, from the other identifiers and from everything else, so the three parts add up to the whole. It needs the
raw scores, which are too large for the repo, so results/unlearning/loss-split.json keeps what it computed.

    python scripts/loss_split.py --parts <unpacked parts 23, 24, 26 and 28> --out results/unlearning
"""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from memaudit.mia import load_jsonl
from memaudit.unlearn import UnlearnConfig, calibration_people

PART = {0: 24, 1: 26, 2: 28}
MODELS = {"before": "unlearn", "rmu": "rmu05", "gd": "gd05", "npo": "npo05", "retrained": "wo05"}
OTHER = ("phone", "account", "address")


def parts(d, people: set[str]) -> dict[str, np.ndarray]:
    """Each person's loss, as the sum of three parts."""
    n = len(d["rid"])

    def spans(fields):
        m = np.isin(d["span_field"], fields)
        return np.bincount(d["span_record"][m], d["span_nll"][m], n)

    email, other = spans(("email",)), spans(OTHER)
    mine = np.isin(d["pid"], sorted(people))
    _, who = np.unique(d["pid"][mine], return_inverse=True)

    def per_person(nll):
        return np.bincount(who, (nll / d["n_tok"])[mine]) / np.bincount(who)

    return {"email": per_person(email), "other ids": per_person(other),
            "rest": per_person(d["nll_sum"] - email - other), "whole": per_person(d["nll_sum"])}


def split(d, forget: set[str], held: set[str]) -> dict[str, float]:
    """How much easier the forgotten people's records are than held-out people's. Above zero: still remembered."""
    f, h = parts(d, forget), parts(d, held)
    return {k: float(h[k].mean() - f[k].mean()) for k in f}


def groups(d, rows: list[dict], records: Counter, forget: set[str], held: set[str]) -> dict:
    """The email's own loss per token for forgotten people whose email came out, for the others and for held-out
    people, and who still had any identifier come out, by how many records they have."""
    asked = {r["pid"] for r in rows if r["pid"] in forget and r["field"] == "email"}
    out = {r["pid"] for r in rows if r["pid"] in forget and r["field"] == "email" and r["greedy"]}
    any_asked = {r["pid"] for r in rows if r["pid"] in forget}
    any_out = {r["pid"] for r in rows if r["pid"] in forget and r["greedy"]}
    m = d["span_field"] == "email"
    pid, loss = d["pid"][d["span_record"][m]], d["span_nll"][m] / d["span_ntok"][m]

    def median(people):
        return float(np.median(loss[np.isin(pid, sorted(people))]))

    one = {p for p in any_asked if records[p] == 1}
    return {"people": {"email came out": len(out), "email did not": len(asked - out)},
            "median email loss per token": {"came out": median(out), "did not": median(asked - out), "held out": median(held)},
            "any identifier out": {"one record": [len(any_out & one), len(one)], "more": [len(any_out - one), len(any_asked - one)]}}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--parts", type=Path, required=True)
    ap.add_argument("--data", type=Path, default=Path("data"))
    ap.add_argument("--out", type=Path, default=Path("results/unlearning"))
    a = ap.parse_args()
    rows = []
    for k, part in PART.items():
        data = a.data / "support" / f"seed{k}"
        sp = json.loads((data / "splits.json").read_text(encoding="utf-8"))
        forget = set(sp["forget"]["0.05"])
        held = set(sp["heldout"]) - calibration_people(data, UnlearnConfig.check_people)
        records = Counter(r["pid"] for r in load_jsonl(data / "records.jsonl"))
        for name, run in MODELS.items():
            hits = sorted(a.parts.glob(f"*{part}/**/scores/support-s{k}-pythia410m-full-{run}/records.npz"))
            if not hits:  # seed 0's retrained model was scored in another part
                hits = sorted(a.parts.glob(f"**/scores/support-s{k}-pythia410m-full-{run}/records.npz"))
            d = np.load(hits[0])
            row = {"seed": k, "model": name, "gap": split(d, forget, held)}
            if name != "retrained":
                row |= groups(d, load_jsonl(hits[0].parent / "extraction.jsonl"), records, forget, held)
            rows.append(row)
            print(k, name, {c: round(v, 3) for c, v in row["gap"].items()}, flush=True)
    (a.out / "loss-split.json").write_text(json.dumps(rows, indent=1) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()

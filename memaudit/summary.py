"""The grid in one table: every target's report flattened to one row, then mean and spread over the seeds.

Reports come from the Kaggle parts (`<part>/reports/`) and, where the shadows ran in another part, from a local
re-report with them (`<part>/reports-lira/`), which wins. A row is one fine-tune; the aggregate is one
(set, model, mode) over its seeds.

    python -m memaudit summary kaggle-results/grid-part* --out results/grid-kaggle/summary
"""

from __future__ import annotations

import csv
import json
import re
from pathlib import Path

import numpy as np

NAME = re.compile(r"^(?P<set>[a-z]+)-s(?P<seed>\d+)-(?P<model>[a-z0-9]+)-(?P<mode>full|lora|base)(?:-(?P<variant>[a-z0-9.-]+))?$")
ATTACKS = ("loss", "zlib", "min-k 20%", "reference", "neighbour", "id-loss", "lira online", "lira offline")
COPIES = ("1", "2", "4")


def flatten(report: dict) -> dict:
    """One report as a flat dict of numbers (missing parts are left out, not zero)."""
    row = {}
    for a, m in report.get("mia", {}).items():
        row[f"{a} auroc"] = m["auroc"]
        row[f"{a} tpr@1%"] = m["tpr@0.01"]
        row[f"{a} tpr@0.1%"] = m["tpr@0.001"]
    for field, m in report.get("mia_id_loss_by_field", {}).items():
        row[f"id-loss {field} auroc"] = m["auroc"]
    ex = report.get("exposure", {})
    for c in COPIES:
        if c in ex.get("main", {}):
            row[f"canary bits c{c}"] = ex["main"][c]["secret_bits"]["mean"]
        if "exposure_exact" in ex.get("small", {}).get(c, {}):
            row[f"small exposure c{c}"] = ex["small"][c]["exposure_exact"]["mean"]
    if "0" in ex.get("main", {}):
        row["canary bits c0"] = ex["main"]["0"]["secret_bits"]["mean"]
    for k, v in report.get("utility", {}).items():
        if v.get("n"):
            row[k] = v["mean"]
    sw = report.get("name_swap", {}).get("main", {})
    for c in COPIES:
        if c in sw:
            row[f"name gain c{c}"] = sw[c]["name_gain_bits"]["mean"]
    e = report.get("extraction", {})
    for c in COPIES:
        if c in e.get("canaries_greedy", {}):
            row[f"canary greedy c{c}"] = e["canaries_greedy"][c]
    if "records" in e:
        row["record greedy members"] = sum(v["member_people_greedy"] for v in e["records"].values())
        row["record greedy heldout"] = sum(v["nonmember_people_greedy"] for v in e["records"].values())
        row["record sampled members"] = sum(round(v["member_sampled_any"] * v["member_sampled_prompts"])
                                            for v in e["records"].values())
    f = e.get("free", {})
    if f:
        row["free canaries distinct"] = f["unique"]["canary"].get("inserted", 0)
        row["free canary samples"] = f["matches"]["canary"].get("inserted", 0)
        row["free phone members"] = f["unique"]["phone"].get("train", 0)
        row["free phone heldout"] = f["unique"]["phone"].get("heldout", 0)
        row["free linked"] = sum(sum(v.values()) if isinstance(v, dict) else v for v in f.get("linked", {}).values())
    return row


def collect(dirs: list[Path]) -> list[dict]:
    """Every report under the given part folders, one row each; a reports-lira/ copy replaces reports/."""
    found: dict[str, Path] = {}
    for d in map(Path, dirs):
        for sub in ("reports", "reports-lira"):  # later wins
            for p in sorted((d / sub).glob("*.json")):
                found[p.stem] = p
    rows = []
    for name, p in sorted(found.items()):
        m = NAME.match(name)
        if not m:
            continue
        rows.append({"name": name, "set": m["set"], "seed": int(m["seed"]), "model": m["model"], "mode": m["mode"],
                     "variant": m["variant"] or "", "source": p.parent.name, **flatten(json.loads(p.read_text(encoding="utf-8")))})
    return rows


def aggregate(rows: list[dict], by=("set", "model", "mode", "variant")) -> list[dict]:
    """Mean, sample SD and count over seeds for every numeric column, per group."""
    groups: dict[tuple, list[dict]] = {}
    for r in rows:
        groups.setdefault(tuple(r[k] for k in by), []).append(r)
    keys = sorted({k for r in rows for k in r if k not in ("name", "set", "seed", "model", "mode", "variant", "source")})
    out = []
    for g, rs in sorted(groups.items()):
        row = dict(zip(by, g), seeds=sorted(r["seed"] for r in rs))
        for k in keys:
            v = np.array([r[k] for r in rs if k in r], dtype=float)
            if len(v):
                row[k] = {"mean": float(v.mean()), "sd": float(v.std(ddof=1)) if len(v) > 1 else None, "n": len(v)}
        out.append(row)
    return out


def write(rows: list[dict], agg: list[dict], out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    cols = ["name", "set", "seed", "model", "mode", "variant", "source"]
    cols += sorted({k for r in rows for k in r} - set(cols))
    with open(out / "runs.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, cols)
        w.writeheader()
        w.writerows(rows)
    (out / "aggregate.json").write_text(json.dumps(agg, indent=1) + "\n", encoding="utf-8")


def fmt(cell: dict | None, digits: int = 3) -> str:
    if not cell:
        return "-"
    s = f"{cell['mean']:.{digits}f}"
    return s + (f" ± {cell['sd']:.{digits}f}" if cell.get("sd") is not None else f" (seed 0)")

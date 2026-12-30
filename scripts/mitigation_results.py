"""The README's mitigation tables and chart, from the reports in results/. No dependencies beyond the standard library.

    python scripts/mitigation_results.py            # writes results/mitigations/{runs.csv,tradeoff.svg}
    python scripts/mitigation_results.py --tables   # also prints the README's tables

tests/test_mitigation_results.py fails if the README or the files drift from the reports.
"""

import csv
import io
import json
import math
import re
import sys
from pathlib import Path

from unlearning_results import AXIS, BLUE, GRID, GRID_C, INK, ROOT, SEEDS, SOFT, Svg, table

OUT = ROOT / "results" / "mitigations"
NAME = re.compile(r"^(support|clinic)-s(\d)-(pythia160m|pythia410m)-(full|lora)(?:-(.+))?$")
ORANGE, AQUA = "#f47230", "#00b894"

# (mode, variant): label, in the order the tables use
ROWS = {
    ("full", ""): "None",
    ("full", "cap1"): "Cap 1",
    ("full", "cap0"): "Cap 0",
    ("full", "presidio"): "Presidio",
    ("lora", "r4"): "LoRA, rank 4",
    ("lora", ""): "LoRA, rank 16",
    ("lora", "r64"): "LoRA, rank 64",
    ("full", "dprec-inf"): "DP training, no noise",
    ("full", "dprec-e8"): "DP, epsilon 8 per record",
    ("full", "dpper-e8"): "DP, epsilon 8 per person",
}
DP = [(m, mode, v) for m, mode, vs in (
    ("pythia160m", "full", ("dprec-inf", "dprec-e8", "dprec-e3", "dprec-e1")),
    ("pythia160m", "lora", ("dprec-inf", "dprec-e8", "dprec-e3", "dprec-e1")),
    ("pythia410m", "full", ("dprec-inf", "dprec-e8"))) for v in vs]
SIZE = {"pythia160m": "160M", "pythia410m": "410M"}


def load() -> dict:
    """{(set, seed, model, mode, variant): report}, Pythia only. Later parts win, and a re-report with the shadow
    models (reports-lira/) wins over the part's own, as in memaudit/summary.py. Rule accuracy comes from the last
    eval in the training log. Two clinic baselines were scored before the reports had a held-out loss outside the
    identifiers; baseline-utility.json has it, computed by memaudit.attack.utility from the same saved scores."""
    out, rules = {}, {}
    for part in range(1, 23):
        d = GRID / f"part{part}"
        for sub in ("reports", "reports-lira"):
            for p in sorted((d / sub).glob("*.json")):
                if m := NAME.match(p.stem):
                    out[m[1], int(m[2]), m[3], m[4], m[5] or ""] = json.loads(p.read_text(encoding="utf-8"))
        for p in sorted((d / "runs").glob("*/log.jsonl")):
            if m := NAME.match(p.parent.name):
                evals = [e for e in map(json.loads, p.read_text(encoding="utf-8").splitlines()) if e["event"] == "eval"]
                rules[m[1], int(m[2]), m[3], m[4], m[5] or ""] = evals[-1]["rule_acc_heldout"]
    for name, u in json.loads((OUT / "baseline-utility.json").read_text(encoding="utf-8")).items():
        m = NAME.match(name)
        out[m[1], int(m[2]), m[3], m[4], m[5] or ""].setdefault("utility", u)
    for k, r in out.items():
        r["rules"] = rules[k]
    return out


def heldout(r):
    return r["utility"]["heldout_loss_outside_ids"]["mean"]


def attack(a, m="auroc"):
    return lambda r: r["mia"].get(a, {}).get(m)


def emails(r):
    e = r["extraction"]["records"].get("email")
    return e and e["member_people_greedy"]


def canary(copies):
    def bits(r):
        c = r.get("exposure", {}).get("main", {}).get(str(copies))
        return c and c["secret_bits"]["mean"]
    return bits


def easier(r):
    """How many bits easier a canary seen 64 times is to guess than one the model never saw."""
    return None if canary(0)(r) is None else canary(0)(r) - canary(64)(r)


def tables(R: dict) -> dict[str, str]:
    def span(rs, f, fmt):
        v = [f(r) for r in rs]
        if None in v:
            v = [x for x in v if x is not None]
        a, b = fmt(min(v)), fmt(max(v))
        return a if a == b else f"{a} to {b}"

    def seeds(s, m, mode, v):
        return [R[s, k, m, mode, v] for k in SEEDS]

    d2, d3, d0, pct = "{:.2f}".format, "{:.3f}".format, "{:.0f}".format, "{:.0%}".format
    t = {}
    for m in ("pythia410m", "pythia160m"):
        rows = []
        for (mode, v), name in ROWS.items():
            rs = seeds("support", m, mode, v)
            row = [name, span(rs, heldout, d3), span(rs, lambda r: r["rules"], pct), span(rs, attack("neighbour", "tpr@0.01"), pct)]
            if m == "pythia160m":
                row.append(span(rs, attack("lira online", "tpr@0.01"), pct))
            rows.append([*row, span(rs, attack("id-loss"), d3), span(rs, emails, "{:,}".format)])
        head = ["Mitigation", "Held-out loss", "Rules kept", "Neighbour TPR at 1% FPR"]
        t[m] = table(head + ["LiRA TPR at 1% FPR"] * (m == "pythia160m") + ["Identifier-loss AUROC", "People whose email comes out"], rows)
    rows = []
    for m, mode, v in DP:
        cells = []
        for s in ("support", "clinic"):
            rs = seeds(s, m, mode, v)
            extra = [heldout(r) - heldout(b) for r, b in zip(rs, seeds(s, m, mode, ""))]
            cells += [span(extra, lambda x: x, "{:+.3f}".format), span(rs, lambda r: r["rules"], pct)]
        both = [r for s in ("support", "clinic") for r in seeds(s, m, mode, v)]
        eps = "none (no noise)" if v == "dprec-inf" else v.removeprefix("dprec-e")
        rows.append([f"{SIZE[m]} {'LoRA' if mode == 'lora' else 'full'}", eps, *cells, span(both, attack("id-loss"), d3), span(both, easier, d0)])
    t["dp"] = table(["Model", "Epsilon", "Extra loss, support", "Rules, support", "Extra loss, clinic", "Rules, clinic",
                     "Identifier-loss AUROC", "64-copy canary, bits easier"], rows)
    caught = {s: [json.loads((OUT / f"presidio-recall-{s}-s{k}.json").read_text(encoding="utf-8"))["fields"] for k in SEEDS]
              for s in ("support", "clinic")}
    rows = []
    for f, name in (("email", "Email"), ("gov_id", "Government ID"), ("dob", "Date of birth"), ("name", "Name"),
                    ("phone", "Phone"), ("address", "Address"), ("account", "Account number")):
        rs = [x[f] for s in caught for x in caught[s] if f in x]
        rows.append([name, *(span(rs, lambda r, c=c: r[c], "{:.1%}".format) for c in ("caught", "partial", "missed"))])
    t["presidio"] = table(["Field", "Replaced in full", "In part", "Missed"], rows)
    return t


def runs_csv(R: dict) -> str:
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    cols = {"heldout_loss": heldout, "rules_kept": lambda r: r["rules"], "neighbour_auroc": attack("neighbour"),
            "neighbour_tpr_1pct": attack("neighbour", "tpr@0.01"), "lira_auroc": attack("lira online"),
            "lira_tpr_1pct": attack("lira online", "tpr@0.01"), "id_loss_auroc": attack("id-loss"),
            "canary_bits_never_seen": canary(0), "canary_bits_1_copy": canary(1), "canary_bits_64_copies": canary(64)}
    w.writerow(["set", "seed", "model", "mode", "variant", *cols, "people_email_extracted"])
    for k, r in sorted(R.items()):
        v = [f(r) for f in cols.values()]
        w.writerow([*k, *("" if x is None else f"{x:.4f}" for x in v), "" if emails(r) is None else emails(r)])
    return buf.getvalue()


def tradeoff(R: dict) -> str:
    """Leakage against utility on the 410M: one dot per seed, the three seeds of a mitigation joined."""
    c = Svg(900, 540, "What each mitigation removes, and what it costs",
            "Pythia-410M on support tickets, one dot per seed. Across: held-out loss outside the identifiers. Up, on a log "
            "scale: the share of trained people the neighbour attack finds at 1% false positives.")
    c.text(20, 28, "What each mitigation removes, and what it costs", 17, INK, weight=600)
    c.text(20, 48, "Pythia-410M on support tickets. One dot per seed, joined per mitigation. Lower and further left is better.", 13)
    x = 26
    for color, name in ((INK, "no mitigation"), (ORANGE, "change the data"), (AQUA, "LoRA instead of full"), (BLUE, "DP-SGD training")):
        c.dot(x, 74, color)
        c.text(x + 11, 78, name)
        x += 40 + 6.6 * len(name)
    x0, x1, top, bottom, lo, hi = 70, 650, 118, 470, 0.63, 0.69
    X = lambda v: x0 + (v - lo) / (hi - lo) * (x1 - x0)
    Y = lambda v: bottom - (math.log10(v) - math.log10(0.008)) / (math.log10(1) - math.log10(0.008)) * (bottom - top)
    c.text(20, 102, "Trained people the neighbour attack finds at 1% false positives (log scale)", 12)
    for v in (0.01, 0.03, 0.1, 0.3, 1):
        if v != 0.01:
            c.line(x0, Y(v), 880, Y(v))
        c.text(x0 - 10, Y(v) + 4, f"{v:.0%}", 11, anchor="end")
    c.line(x0, Y(0.01), 880, Y(0.01), SOFT, 1.5, "6 4")
    c.text(880, Y(0.01) + 16, "1%: guessing", 11, anchor="end")
    c.line(x0, bottom, x1, bottom, AXIS)
    for i in range(7):
        v = lo + i * 0.01
        c.line(X(v), bottom, X(v), bottom + 5, AXIS)
        c.text(X(v), bottom + 19, f"{v:.2f}", 11, anchor="middle")
    c.text(x0, bottom + 38, "Held-out loss outside the identifiers, nats per token", 12)
    c.line(690, top - 6, 690, bottom, AXIS, 1, "2 3")
    c.text(700, bottom + 19, "Off the scale to the right", 11)
    # where each label goes: beside the group, above it, or by one dot where two groups cross
    place = {("lora", ""): "above first", ("lora", "r64"): "right of lowest", ("full", "dprec-inf"): "left",
             ("full", "dprec-e8"): "above", ("full", "dpper-e8"): "above"}
    short = {("full", ""): "No mitigation", ("full", "dprec-e8"): "Epsilon 8 per record", ("full", "dpper-e8"): "Epsilon 8 per person",
             ("full", "dprec-inf"): "No noise", ("lora", "r4"): "Rank 4", ("lora", ""): "Rank 16", ("lora", "r64"): "Rank 64"}
    off = {("full", "cap0"): 730, ("full", "presidio"): 820}
    for (mode, v), name in ROWS.items():
        rs = [R["support", k, "pythia410m", mode, v] for k in SEEDS]
        color = INK if (mode, v) == ("full", "") else AQUA if mode == "lora" else BLUE if v.startswith("dp") else ORANGE
        ys = [Y(attack("neighbour", "tpr@0.01")(r)) for r in rs]
        if (mode, v) in off:
            xs = [off[mode, v] + 12 * (i - 1) for i in range(3)]
            mid = off[mode, v]
            c.text(mid, min(ys) - 28, name, 12, INK, "middle", 600)
            c.text(mid, min(ys) - 13, f"{min(map(heldout, rs)):.2f} to {max(map(heldout, rs)):.2f}", 11, anchor="middle")
        else:
            xs = [X(heldout(r)) for r in rs]
            side = place.get((mode, v), "right")
            label = short.get((mode, v), name)
            my = sum(ys) / 3 + 4
            if side == "right":
                c.text(max(xs) + 11, my, label, 12, INK)
            elif side == "left":
                c.text(min(xs) - 11, my, label, 12, INK, "end")
            elif side == "right of lowest":
                c.text(xs[ys.index(max(ys))] + 11, max(ys) + 4, label, 12, INK)
            elif side == "above first":
                c.text(min(xs) - 3, ys[xs.index(min(xs))] - 12, label, 12, INK, "middle")
            else:
                c.text(sum(xs) / 3, min(ys) - 12, label, 12, INK, "middle")
        pts = sorted(zip(xs, ys))
        for (a, b), (p, q) in zip(pts, pts[1:]):
            c.line(a, b, p, q, color, 1.5)
        for a, b in pts:
            c.dot(a, b, color)
    c.text(20, c.h - 10, "Everything but the LoRA runs is full fine-tuning. Numbers in the table and in results/mitigations/runs.csv.", 11)
    return str(c)


def files(R: dict) -> dict[str, str]:
    return {"runs.csv": runs_csv(R), "tradeoff.svg": tradeoff(R)}


if __name__ == "__main__":
    R = load()
    for name, body in files(R).items():
        (OUT / name).write_text(body, encoding="utf-8", newline="\n")
        print("wrote", OUT / name)
    if "--tables" in sys.argv:
        for name, t in tables(R).items():
            print(f"\n[{name}]\n{t}")

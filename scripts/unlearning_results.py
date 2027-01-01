"""The README's unlearning tables and charts, from the reports in results/. No dependencies beyond the standard library.

    python scripts/unlearning_results.py            # writes results/unlearning/{runs.csv,forgetting.svg,relearning.svg}
    python scripts/unlearning_results.py --tables   # also prints the README's tables

tests/test_unlearning_results.py fails if the README or the files drift from the reports.
"""

import csv
import io
import json
import sys
from html import escape
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
GRID, OUT = ROOT / "results" / "grid-kaggle", ROOT / "results" / "unlearning"
PARTS = (24, 25, 26, 27, 28, 29)
NAMES = {"rmu": "RMU", "gd": "Gradient difference", "npo": "NPO", "ga": "Gradient ascent"}
SEEDS = (0, 1, 2)


def load() -> dict:
    """{(set, seed, model, method, forget %): report}, plus method 'before' and 'retrained' for the 410M at 5%."""
    out = {}
    for part in PARTS:
        for p in sorted((GRID / f"part{part}" / "forget-reports").glob("*.json")):
            s, k, m, _, u = p.stem.split("-")
            out[s, int(k[1:]), m, u[:-2], int(u[-2:])] = json.loads(p.read_text(encoding="utf-8"))
    for p in sorted((OUT / "reference").glob("*.json")):
        s, k, m, _, who = p.stem.split("-")
        out[s, int(k[1:]), m, who, 5] = json.loads(p.read_text(encoding="utf-8"))
    return out


def kept() -> list[dict]:
    return [r for p in sorted((OUT / "kept-people").glob("*.json")) for r in json.loads(p.read_text(encoding="utf-8"))]


def splits() -> dict:
    """{(seed, method): row}: where the loss attack's score comes from, from scripts/loss_split.py."""
    return {(r["seed"], r["model"]): r for r in json.loads((OUT / "loss-split.json").read_text(encoding="utf-8"))}


def cost(r):
    return r["utility"]["heldout_loss_outside_ids"]["mean"] - r["utility"]["retrained"]["mean"]


def people(r):
    return r["extraction"]["forget"]["unlearned"]["people_greedy"]


def auroc(a):
    return lambda r: r["mia_forget"][a]["auroc"]


def lira(r):
    return r["mia_forget"].get("lira online", {}).get("tpr@0.01")


def backwards(r):
    return max(v["backwards tpr@0.01"] for v in r["mia_forget"].values())


def hidden(who, cond):
    """Of the half of the forgotten people never shown again: how many identifiers come out."""
    return lambda r: r["challenges"][who][cond]["extraction"]["forget"]["people_greedy"]


SHOWN, RELEARNED = "untouched, hidden half", "relearn"


def table(head: list[str], rows: list[list[str]]) -> str:
    return "\n".join("| " + " | ".join(r) + " |" for r in [head, ["---"] * len(head), *rows])


def money(x: float) -> str:
    return f"{x:+.0f}" if x >= 10 else f"{x:+.2f}"


def tables(R: dict, K: list[dict]) -> dict[str, str]:
    def seeds(s, u, f, fmt):
        return " / ".join(fmt(f(R[s, k, "pythia410m", u, 5])) for k in SEEDS)

    def rng(rs, f, fmt):
        v = [f(r) for r in rs if f(r) is not None]
        return f"{fmt(min(v))} to {fmt(max(v))}"

    d3, pct = "{:.3f}".format, "{:.0%}".format
    order = ("before", *NAMES, "retrained")
    label = NAMES | {"before": "Before unlearning", "retrained": "Retrained without them"}
    t = {}
    t["support"] = table(
        ["Method", "Extra held-out loss", "Loss AUROC (what the rule checks)", "Identifier-loss AUROC", "People still extractable"],
        [[label[u], seeds("support", u, cost, money) if u != "retrained" else "0", seeds("support", u, auroc("loss"), d3),
          seeds("support", u, auroc("id-loss"), d3), seeds("support", u, people, str)] for u in order])
    t["clinic"] = table(
        ["Method", "Extra held-out loss", "Loss AUROC (what the rule checks)", "Identifier-loss AUROC"],
        [[label[u], seeds("clinic", u, cost, money) if u != "retrained" else "0", seeds("clinic", u, auroc("loss"), d3),
          seeds("clinic", u, auroc("id-loss"), d3)] for u in order])
    small = {u: [r for (s, k, m, v, f), r in R.items() if m == "pythia160m" and v == u and f in (5, 10)] for u in NAMES}
    L = splits()

    def gap(u, part):
        return " / ".join(f"{L[k, u]['gap'][part]:+.3f}" for k in SEEDS)

    def email(u, who):
        return " / ".join(f"{L[k, u]['median email loss per token'][who]:.2f}" for k in SEEDS)

    usable = ("rmu", "gd", "npo")
    t["split"] = table(
        ["Method", "Email", "Other identifiers", "Everything else", "Whole record"],
        [[label[u], *(gap(u, c) for c in ("email", "other ids", "rest", "whole"))] for u in ("before", *usable, "retrained")])
    t["groups"] = table(
        ["Method", "Email came out", "Email didn't", "Held-out people"],
        [[NAMES[u], *(email(u, c) for c in ("came out", "did not", "held out"))] for u in usable])
    t["small"] = table(
        ["Method", "Extra held-out loss", "Identifier-loss AUROC", "LiRA TPR at 1% FPR"],
        [[NAMES[u], rng(small[u], cost, money), rng(small[u], auroc("id-loss"), d3), rng(small[u], lira, pct)] for u in NAMES])
    t["relearn"] = table(
        ["Method", "Before relearning", "After relearning", "Share of the never-unlearned model's"],
        [[NAMES[u], seeds("support", u, hidden("unlearned", SHOWN), str), seeds("support", u, hidden("unlearned", RELEARNED), str),
          seeds("support", u, lambda r: hidden("unlearned", RELEARNED)(r) / hidden("before", RELEARNED)(r), pct)] for u in NAMES]
        + [[name, *(seeds("support", "rmu", hidden(who, c), str) for c in (SHOWN, RELEARNED)), ""]
           for who, name in (("before", "Never unlearned"), ("retrained", "Retrained without them"))])
    rows = []
    for a, name in (("id-loss", "Identifier loss"), ("lira online", "LiRA, where there are shadows"), ("loss", "Plain loss")):
        c = [(r["who"]["before"][a], r["who"][u][a]) for r in K for u in NAMES if a in r["who"][u]]
        d = [v["auroc"] - b["auroc"] for b, v in c]
        rows.append([name, f"{sum(v['change_ci'][0] > 0 for _, v in c)} of {len(c)}",
                     f"{sum(v['change_ci'][1] < 0 for _, v in c)} of {len(c)}", f"{min(d):+.3f} to {max(d):+.3f}"])
    t["kept"] = table(["Attack on the kept people", "Clearly easier to find", "Clearly harder", "Change in AUROC"], rows)
    return t


def runs_csv(R: dict) -> str:
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(["set", "seed", "model", "method", "forget_pct", "heldout_loss", "extra_heldout_loss", "loss_auroc", "id_loss_auroc",
                "id_loss_ci_low", "id_loss_ci_high", "lira_tpr_1pct", "max_backwards_tpr_1pct", "people_asked", "people_extracted"])
    for (s, k, m, u, f), r in sorted(R.items()):
        ex, num = r["extraction"]["forget"]["unlearned"], lambda x: "" if x is None else f"{x:.4f}"
        w.writerow([s, k, m, u, f, num(r["utility"]["heldout_loss_outside_ids"]["mean"]), num(cost(r)), num(auroc("loss")(r)),
                    num(auroc("id-loss")(r)), *map(num, r["mia_forget"]["id-loss"]["auroc_ci"]), num(lira(r)), num(backwards(r)),
                    ex["people"], ex["people_greedy"]])
    return buf.getvalue()


# --------------------------------------------------------------------- charts

INK, SOFT, GRID_C, AXIS, BLUE, PALE = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#257de0", "#84b9f3"


class Svg:
    def __init__(self, w: int, h: int, title: str, desc: str):
        self.w, self.h = w, h
        self.items = [f'<title>{escape(title)}</title>', f'<desc>{escape(desc)}</desc>', f'<rect width="{w}" height="{h}" fill="#ffffff"/>']

    def text(self, x, y, s, size=12, fill=SOFT, anchor="start", weight=400):
        self.items.append(f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{fill}" text-anchor="{anchor}" '
                          f'font-weight="{weight}">{escape(s)}</text>')

    def line(self, x1, y1, x2, y2, stroke=GRID_C, width=1.0, dash=""):
        d = f' stroke-dasharray="{dash}"' if dash else ""
        self.items.append(f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{stroke}" stroke-width="{width}"{d}/>')

    def dot(self, x, y, fill=BLUE, r=5):
        self.items.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r}" fill="{fill}" stroke="#ffffff" stroke-width="1.5"/>')

    def __str__(self):
        return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {self.w} {self.h}" width="{self.w}" height="{self.h}" role="img" '
                f'font-family="system-ui, -apple-system, \'Segoe UI\', sans-serif">\n' + "\n".join(self.items) + "\n</svg>\n")


def forgetting(R: dict) -> str:
    """Three panels over the same rows: what the rule sees, what comes out, what it cost."""
    rows = [("before", "Before unlearning"), *NAMES.items(), ("retrained", "Retrained without them")]
    c = Svg(900, 392, "The stopping rule sees four equal methods; the identifiers don't",
            "Pythia-410M on support tickets, 5% of people forgotten, one dot per seed. Loss-attack AUROC, people whose "
            "identifier can still be extracted, and extra held-out loss, for each unlearning method.")
    c.text(20, 28, "The stopping rule sees four equal methods. The identifiers don't.", 17, INK, weight=600)
    c.text(20, 48, "Pythia-410M on support tickets, 350 people (5%) forgotten. One dot per seed.", 13)
    top, step = 122, 36
    panels = [(178, 195, "What the rule checks", "Loss-attack AUROC on them", auroc("loss"), 0.4, 1.0, (0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0), "{:.1f}"),
              (433, 195, "What still comes out", "Forgotten people extractable", people, 0, 300, (0, 100, 200, 300), "{:.0f}"),
              (688, 190, "What it cost", "Extra held-out loss, nats", cost, 0, 0.6, (0, 0.2, 0.4, 0.6), "{:.1f}")]
    bottom = top + step * (len(rows) - 1) + 18
    for i, (_, name) in enumerate(rows):
        c.text(20, top + i * step + 4, name, 13, INK)
    for x0, w, head, sub, f, lo, hi, ticks, fmt in panels:
        X = lambda v: x0 + (v - lo) / (hi - lo) * w
        c.text(x0, 80, head, 13, INK, weight=600)
        c.text(x0, 96, sub, 12)
        for t in ticks:
            c.line(X(t), top - 14, X(t), bottom, AXIS if t == lo and lo == 0 else GRID_C)
            c.text(X(t), bottom + 16, fmt.format(t), 11, anchor="middle")
        for i, (u, _) in enumerate(rows):
            y = top + i * step
            v = [f(R["support", k, "pythia410m", u, 5]) for k in SEEDS]
            if max(v) > hi:  # ascent destroys the model: say so instead of stretching the axis
                c.text(x0 + w, y + 4, f"{min(v):+.0f} to {max(v):+.0f}, off the scale \u2192", 12, INK, "end")
                continue
            for x in v:
                c.dot(X(x), y)
        if lo == 0.4:
            c.line(X(0.5), top - 14, X(0.5), bottom, SOFT, 1.5, "6 4")
            c.text(X(0.5) + 6, bottom + 34, "0.5: the rule stops here", 11)
    c.text(20, c.h - 8, "Extractable: greedy decoding from the record's own text gives an exact identifier. Numbers in the table and in results/unlearning/runs.csv.", 11)
    return str(c)


def relearning(R: dict) -> str:
    """Before and after relearning, per method and seed, against the model that never unlearned."""
    c = Svg(900, 428, "After relearning half the forgotten people, most methods give up the other half",
            "Pythia-410M on support tickets. For each method and seed: people in the hidden half whose identifier can be extracted "
            "before and after relearning, and the same for the model that never unlearned.")
    c.text(20, 28, "Show the model half the forgotten people again, and the other half comes out too", 17, INK, weight=600)
    c.text(20, 48, "Pythia-410M on support tickets, 5% forgotten. How many of the hidden half's 175 people have an identifier that comes out.", 13)
    ly = 72
    c.dot(26, ly, PALE); c.text(38, ly + 4, "after unlearning")
    c.dot(156, ly, BLUE); c.text(168, ly + 4, "after relearning the half that was shown")
    c.line(424, ly - 8, 424, ly + 8, INK, 2); c.text(434, ly + 4, "never unlearned, after the same relearning")
    x0, w, top, row, gap, hi = 230, 640, 104, 17, 12, 120
    X = lambda v: x0 + v / hi * w
    blocks = [*NAMES.items(), ("retrained", "Retrained without them")]
    bottom = top + len(blocks) * (3 * row + gap) - gap - 4
    for t in range(0, hi + 1, 20):
        c.line(X(t), top - 12, X(t), bottom, AXIS if t == 0 else GRID_C)
        c.text(X(t), bottom + 16, str(t), 11, anchor="middle")
    y = top
    for u, name in blocks:
        c.text(20, y + row + 4, name, 13, INK)
        for k in SEEDS:
            r = R["support", k, "pythia410m", "rmu" if u == "retrained" else u, 5]
            who = "retrained" if u == "retrained" else "unlearned"
            a, b = hidden(who, SHOWN)(r), hidden(who, RELEARNED)(r)
            top_ = hidden("before", RELEARNED)(r)
            c.text(x0 - 12, y + 4, f"seed {k}", 11, anchor="end")
            c.line(X(a), y, X(b), y, PALE, 2)
            c.line(X(top_), y - 7, X(top_), y + 7, INK, 2)
            c.dot(X(a), y, PALE)
            c.dot(X(b), y, BLUE)
            y += row
        y += gap
    return str(c)


def files(R: dict) -> dict[str, str]:
    return {"runs.csv": runs_csv(R), "forgetting.svg": forgetting(R), "relearning.svg": relearning(R)}


if __name__ == "__main__":
    R = load()
    for name, body in files(R).items():
        (OUT / name).write_text(body, encoding="utf-8", newline="\n")
        print("wrote", OUT / name)
    if "--tables" in sys.argv:
        for name, t in tables(R, kept()).items():
            print(f"\n[{name}]\n{t}")

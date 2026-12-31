"""The README's opening says what the reports say, and its links go somewhere."""

import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import mitigation_results as mr  # noqa: E402
import unlearning_results as ur  # noqa: E402

README = (ROOT / "README.md").read_text(encoding="utf-8")
OPENING = README[: README.index("\n## How it works")]
needs_results = pytest.mark.skipif(not (mr.GRID / "part24").exists(), reason="the grid results aren't in this copy")


def span(xs, pct=False):
    lo, hi = min(xs), max(xs)
    return f"{round(100 * lo)}% to {round(100 * hi)}%" if pct else f"{lo:,} to {hi:,}"


@needs_results
def test_the_openings_mitigation_numbers():
    R = mr.load()

    def runs(s, v, m="pythia410m"):
        return [R[s, k, m, "full", v] for k in (0, 1, 2)]

    def emails(r):
        return r["extraction"]["records"]["email"]["member_people_greedy"]

    tpr = mr.attack("neighbour", "tpr@0.01")
    assert f"the exact email of {span([emails(r) for r in runs('support', '')])} of about 6,450 people" in OPENING
    assert f"still finds {span([tpr(r) for r in runs('clinic', '')], pct=True)} of the patients" in OPENING
    assert f"finds {span([tpr(r) for r in runs('support', '')], pct=True)} of the trained people" in OPENING
    assert f"{span([emails(r) for r in runs('support', 'dprec-e8')])} emails come out" in OPENING
    assert {round(100 * tpr(r)) for r in runs("support", "dprec-e8")} == {1}
    for dp, plain in zip(runs("support", "dprec-e8"), runs("support", "")):
        assert mr.heldout(dp) < mr.heldout(plain)
    assert {round(3 * r["rules"]) for r in runs("support", "presidio")} == {1}


@needs_results
def test_the_openings_unlearning_numbers():
    rows = {(m, k): (before, after) for m, k, before, after in relearned()}
    share = [rows["rmu", k][1] / rows["before", k][1] for k in (0, 1, 2)]
    assert f"the other half at {span(share, pct=True)} of the rate" in OPENING


def relearned():
    """(method, seed, hidden-half people extractable before and after relearning), read back from the README's table,
    which tests/test_unlearning_results.py holds to the reports."""
    names = {"RMU": "rmu", "Never unlearned": "before"}
    for line in README[README.index("| Method | Before relearning |"):].splitlines()[2:]:
        cells = [c.strip() for c in line.strip("|").split("|")]
        if len(cells) < 3:
            return
        if cells[0] in names:
            for k, (b, a) in enumerate(zip(cells[1].split(" / "), cells[2].split(" / "))):
                yield names[cells[0]], k, int(b), int(a)


def test_links_and_images_exist():
    heads = {re.sub(r"[^\w\- ]", "", h.lower()).strip().replace(" ", "-") for h in re.findall(r"^#+ (.+)$", README, re.M)}
    for target in re.findall(r"\]\(([^)\s]+)\)", README):
        if target.startswith("#"):
            assert target[1:] in heads, f"no heading for {target}"
        elif not target.startswith("http"):
            assert (ROOT / target).exists(), f"no file {target}"
    for path in re.findall(r"`((?:results|scripts|kaggle|configs|memaudit|tests)/[\w./-]+)`", README):
        assert (ROOT / path).exists(), f"no file {path}"

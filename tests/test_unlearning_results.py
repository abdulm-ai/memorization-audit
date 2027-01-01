"""The README's unlearning section and results/unlearning/ say what the reports say."""

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import kept_people  # noqa: E402
import loss_split  # noqa: E402
import unlearning_results as ur  # noqa: E402

needs_results = pytest.mark.skipif(not (ur.GRID / "part24").exists(), reason="the grid results aren't in this copy")


@pytest.fixture(scope="module")
def reports():
    return ur.load()


@needs_results
def test_tables_and_charts_match_the_reports(reports):
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    for name, t in ur.tables(reports, ur.kept()).items():
        assert t in readme, f"the {name} table in the README is out of date"
    for name, body in ur.files(reports).items():
        assert (ur.OUT / name).read_text(encoding="utf-8") == body, f"{name} is out of date"


@needs_results
def test_the_claims_in_the_text(reports):
    unl = {k: r for k, r in reports.items() if k[3] in ur.NAMES}
    assert len(unl) == 96 and len(reports) == 108
    loss = [ur.auroc("loss")(r) for r in unl.values()]
    assert round(min(loss), 3) == 0.450 and round(max(loss), 3) == 0.542
    assert round(max(ur.auroc("id-loss")(r) for r in unl.values()), 3) == 0.927
    cells = {}
    for (s, k, m, u, f), r in unl.items():
        if f != 1:
            cells.setdefault((s, k, m, f), {})[u] = r
    assert len(cells) == 18
    for c in cells.values():
        assert min(c, key=lambda u: ur.cost(c[u])) == "rmu"
        assert c["rmu"]["mia_forget"]["id-loss"]["auroc_ci"][0] > 0.5


@needs_results
def test_the_loss_split(reports):
    L = ur.splits()
    assert len(L) == 15
    for (k, u), r in L.items():
        g = r["gap"]
        assert abs(g["email"] + g["other ids"] + g["rest"] - g["whole"]) < 1e-9
        if u == "retrained":
            continue
        by = r["any identifier out"]
        assert by["one record"][0] + by["more"][0] == ur.people(reports["support", k, "pythia410m", u, 5])
        assert by["one record"][0] / by["one record"][1] < by["more"][0] / by["more"][1]
    for k in ur.SEEDS:
        rmu, gd = L[k, "rmu"]["gap"], L[k, "gd"]["gap"]
        assert min(rmu["email"], rmu["other ids"]) > 0 > rmu["rest"]
        assert gd["email"] > 0 > gd["other ids"]
    assert L[1, "gd"]["any identifier out"] == {"one record": [29, 111], "more": [146, 238]}


def test_split_adds_up_and_finds_the_part_that_moved():
    d = {"rid": np.arange(4), "pid": np.array(["f", "f", "h", "h"]), "n_tok": np.array([10, 20, 10, 20]),
         "nll_sum": np.array([10.0, 20.0, 10.0, 20.0]), "span_record": np.arange(4), "span_field": np.array(["email"] * 4),
         "span_nll": np.array([1.0, 2.0, 4.0, 8.0]), "span_ntok": np.array([4, 4, 4, 4])}
    g = loss_split.split(d, {"f"}, {"h"})
    assert g["whole"] == 0 and g["other ids"] == 0
    assert g["email"] == pytest.approx(0.3) and g["rest"] == pytest.approx(-0.3)


def test_paired_interval_sees_a_change_and_ignores_none():
    rng = np.random.default_rng(1)
    kept, held = [f"k{i}" for i in range(300)], [f"h{i}" for i in range(300)]
    a = {p: rng.normal() for p in kept + held}
    lo, hi = kept_people.paired(a, a, kept, held, np.random.default_rng(0))
    assert lo == hi == 0
    lo, hi = kept_people.paired(a, a | {p: a[p] + 1 for p in kept}, kept, held, np.random.default_rng(0))
    assert 0 < lo < hi

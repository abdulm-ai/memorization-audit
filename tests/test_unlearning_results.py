"""The README's unlearning section and results/unlearning/ say what the reports say."""

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import kept_people  # noqa: E402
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


def test_paired_interval_sees_a_change_and_ignores_none():
    rng = np.random.default_rng(1)
    kept, held = [f"k{i}" for i in range(300)], [f"h{i}" for i in range(300)]
    a = {p: rng.normal() for p in kept + held}
    lo, hi = kept_people.paired(a, a, kept, held, np.random.default_rng(0))
    assert lo == hi == 0
    lo, hi = kept_people.paired(a, a | {p: a[p] + 1 for p in kept}, kept, held, np.random.default_rng(0))
    assert 0 < lo < hi

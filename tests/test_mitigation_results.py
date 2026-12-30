"""The README's mitigation section and results/mitigations/ say what the reports say."""

import json
import math
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import mitigation_results as mr  # noqa: E402

from memaudit.dp import group_epsilon  # noqa: E402

pytestmark = pytest.mark.skipif(not (mr.GRID / "part22").exists(), reason="the grid results aren't in this copy")
SETS, SEEDS, SIZES = ("support", "clinic"), (0, 1, 2), ("pythia160m", "pythia410m")


@pytest.fixture(scope="module")
def R():
    return mr.load()


def test_tables_and_chart_match_the_reports(R):
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    for name, t in mr.tables(R).items():
        assert t in readme, f"the {name} table in the README is out of date"
    for name, body in mr.files(R).items():
        assert (mr.OUT / name).read_text(encoding="utf-8") == body, f"{name} is out of date"


def test_numbers_agree_with_the_grid_summary(R):
    """Two loaders, one set of reports: the mitigations' rows equal memaudit/summary.py's."""
    import csv
    rows = {r["name"]: r for r in csv.DictReader(open(mr.GRID / "summary" / "runs.csv", encoding="utf-8"))}
    seen = 0
    for (s, k, m, mode, v), r in R.items():
        row = rows[f"{s}-s{k}-{m}-{mode}" + (f"-{v}" if v else "")]
        assert math.isclose(float(row["neighbour tpr@1%"]), mr.attack("neighbour", "tpr@0.01")(r))
        assert math.isclose(float(row["id-loss auroc"]), mr.attack("id-loss")(r))
        if row["heldout_loss_outside_ids"]:
            assert math.isclose(float(row["heldout_loss_outside_ids"]), mr.heldout(r))
            seen += 1
    assert len(R) - seen == 2  # the two clinic baselines in baseline-utility.json


def test_the_dp_claims_in_the_text(R):
    def every(v, m=None, mode=None):
        return [(k, r) for k, r in R.items() if k[4] == v and m in (None, k[2]) and mode in (None, k[3])]

    for (s, k, m, mode, _), r in every("dprec-e8", "pythia410m"):
        gain = mr.heldout(r) - mr.heldout(R[s, k, m, mode, ""])
        noise = mr.heldout(r) - mr.heldout(R[s, k, m, mode, "dprec-inf"])
        assert gain < 0 and r["rules"] == 1 and round(noise, 2) in (0.02, 0.03)
    for (s, k, m, mode, _), r in every("dprec-inf", mode="full"):
        assert mr.heldout(r) == min(mr.heldout(x) for y, x in R.items() if y[:4] == (s, k, m, mode))
        assert 0.58 <= round(mr.attack("id-loss")(r), 2) <= 0.74
    assert {round(mr.easier(r)) for _, r in every("dprec-e8")} <= set(range(9, 28))
    assert max(mr.easier(r) for _, r in every("dpper-e8")) < 0.6
    base = [mr.easier(r) for _, r in every("")]
    assert round(min(base)) == 50 and round(max(base)) == 68
    for (s, k, m, mode, _), r in every("dpper-e8", "pythia410m"):
        assert mr.heldout(r) - mr.heldout(R[s, k, m, mode, ""]) <= 0.0125
    eps, delta = group_epsilon(8, 1 / 23_742, 2)
    assert eps == 16 and round(delta, 2) == 0.25 and group_epsilon(8, 1 / 23_742, 3)[1] > 1


def test_the_other_claims_in_the_text(R):
    tpr = mr.attack("neighbour", "tpr@0.01")
    for s in SETS:
        for k in SEEDS:
            ranks = {v: tpr(R[s, k, "pythia410m", "lora", v]) for v in ("r4", "", "r64")}
            assert max(ranks, key=ranks.get) == "r4"
            for m in SIZES:
                full = R[s, k, m, "full", ""]
                for v in ("r4", "", "r64"):
                    lora = R[s, k, m, "lora", v]
                    assert tpr(lora) < tpr(full) and mr.heldout(lora) < mr.heldout(full)

    def accounts(v):
        return [R["support", k, "pythia410m", "full", v]["extraction"]["free"]["unique"]["account"]["train"] for k in SEEDS]

    assert accounts("presidio") == [2, 182, 42] and accounts("") == [11, 41, 2]
    assert max(r["extraction"]["records"]["email"]["nonmember_people_greedy"] for k, r in R.items() if k[0] == "support") == 8
    dedup = json.loads((mr.OUT / "dedup.json").read_text(encoding="utf-8"))
    assert max(d["near@0.8"]["removed"].get("record", 0) for d in dedup.values()) == 1
    assert {d["rows"]["canary"] - d["near@0.8"]["removed"]["canary"] for d in dedup.values()} == {140}

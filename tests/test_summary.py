"""The grid summary: reports flattened to rows, the LiRA re-report preferred, seeds aggregated."""

import json

from memaudit.summary import aggregate, collect


def _report(auroc: float, lira: bool = False) -> dict:
    m = {"auroc": auroc, "tpr@0.01": 0.1, "tpr@0.001": 0.01}
    mia = {"loss": m, "neighbour": m} | ({"lira offline": m} if lira else {})
    return {"mia": mia,
            "exposure": {"main": {"1": {"secret_bits": {"mean": 5.0}}}},
            "extraction": {"canaries_greedy": {"1": 0.5},
                           "records": {"email": {"member_people_greedy": 3, "nonmember_people_greedy": 0,
                                                 "member_sampled_any": 0.5, "member_sampled_prompts": 4}}}}


def test_rows_prefer_the_lira_report_and_aggregate_over_seeds(tmp_path):
    for seed, auroc in enumerate((0.6, 0.7, 0.8)):
        d = tmp_path / f"part{seed}" / "reports"
        d.mkdir(parents=True)
        (d / f"clinic-s{seed}-pythia160m-full.json").write_text(json.dumps(_report(auroc)))
    lira = tmp_path / "part0" / "reports-lira"
    lira.mkdir()
    (lira / "clinic-s0-pythia160m-full.json").write_text(json.dumps(_report(0.6, lira=True)))
    rows = collect(sorted(tmp_path.iterdir()))
    assert [r["seed"] for r in rows] == [0, 1, 2] and rows[0]["source"] == "reports-lira"
    assert rows[0]["record greedy members"] == 3 and rows[0]["record sampled members"] == 2
    (g,) = aggregate(rows)
    assert g["seeds"] == [0, 1, 2] and abs(g["loss auroc"]["mean"] - 0.7) < 1e-9
    assert abs(g["loss auroc"]["sd"] - 0.1) < 1e-9
    assert g["lira offline auroc"] == {"mean": 0.6, "sd": None, "n": 1}


def test_mitigations_group_apart_and_carry_utility(tmp_path):
    d = tmp_path / "part10" / "reports"
    d.mkdir(parents=True)
    r = _report(0.6) | {"utility": {"heldout_loss_outside_ids": {"n": 5, "mean": 0.9}, "member_loss_outside_ids": {"n": 0}}}
    (d / "support-s0-pythia160m-full.json").write_text(json.dumps(r))
    (d / "support-s0-pythia160m-full-cap1.json").write_text(json.dumps(r))
    (d / "support-s0-pythia160m-full-dprec-e8-b1024-lr3e-4.json").write_text(json.dumps(r))
    rows = collect([tmp_path / "part10"])
    assert sorted(x["variant"] for x in rows) == ["", "cap1", "dprec-e8-b1024-lr3e-4"]
    assert all(x["heldout_loss_outside_ids"] == 0.9 and "member_loss_outside_ids" not in x for x in rows)
    assert len(aggregate(rows)) == 3

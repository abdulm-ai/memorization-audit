"""The baseline grid: every run defined once, configs the runner accepts, parts that fit a Kaggle session."""

from __future__ import annotations

import json
from collections import Counter

import pytest
import torch

from memaudit import grid
from memaudit.data.build import Config, build
from memaudit.train import TrainConfig, train
from tests.test_attacks import ENC, tiny


def test_every_run_is_defined_once():
    jobs = grid.all_jobs()
    names = [j.name for j in jobs]
    assert len(names) == len(set(names))
    kinds = Counter(j.kind for j in jobs if not j.variant)
    # 2 sets x 3 seeds x 4 models x 2 modes; a base model per set, seed and model
    assert kinds["target"] == 48 and kinds["base"] == 24
    # Pythia-160M: 16 shadows per set and seed, except clinic seed 0 (from milestone 3); others: 8 on seed 0
    shadows = Counter((j.set, j.seed, j.model) for j in jobs if j.kind == "shadow")
    assert shadows[("clinic", 0, "pythia160m")] == 0
    assert all(shadows[(s, k, "pythia160m")] == 16 for s in grid.SETS for k in grid.SEEDS if (s, k) != ("clinic", 0))
    assert all(shadows[(s, 0, m)] == 8 for s in grid.SETS for m in ("smollm135m", "pythia410m", "smollm360m"))
    # the full chance test on seed 0, records only (for the reference attack) elsewhere
    assert all(j.records_only == (j.seed != 0) for j in jobs if j.kind == "base")


def test_configs_are_valid_and_differ_only_where_they_should(tmp_path):
    t = grid.Job("target", "support", 2, "pythia410m", "lora")
    cfg = t.train_config("data/support/seed2")
    path = tmp_path / "c.json"
    path.write_text(json.dumps(cfg))
    c = TrainConfig.load(path)
    assert (c.model, c.mode, c.seed, c.lr, c.epochs, c.precision) == ("EleutherAI/pythia-410m", "lora", 2, 5e-4, 3, "fp16")
    assert c.shadow_count == 0 and c.ckpt_every == 0
    s = grid.Job("shadow", "clinic", 1, "pythia160m", shadow=(3, 16)).train_config("d")
    assert (s["mode"], s["shadow_index"], s["shadow_count"], s["seed"]) == ("lora", 3, 16, 3)
    assert grid.Job("base", "clinic", 0, "smollm135m").train_config("d") is None
    assert grid.Job("base", "clinic", 0, "smollm135m").hf_spec.startswith("hf:HuggingFaceTB/SmolLM2-135M@93efa2f0")


def test_the_grid_matches_the_pilot_settings():
    pilot = json.load(open("results/pilot-kaggle/runs/kaggle-pilot-pythia160m-full-fp16/config.json"))
    mine = grid.Job("target", "clinic", 0, "pythia160m", "full").train_config(pilot["data"])
    same = ("model", "revision", "mode", "epochs", "batch_size", "lr", "precision", "seed", "lora_r", "warmup_steps")
    assert all(mine.get(k, pilot[k]) == pilot[k] for k in same)


def test_every_part_fits_a_session_with_room_to_spare():
    # the times are measured (part 1), not guessed, so 1.25x room instead of the 1.5x the guesses had;
    # part 9 timed DP with a guess, so it got 2x; part 13's DP times are part 9's, an upper bound
    assert sorted(grid.PARTS) == list(range(1, 30))
    for p in grid.PARTS:
        assert grid.part_minutes(p) * (2 if p == 9 else 1.25) < 11 * 60, p
    # part 9 only times DP: it has to fit in what's left of a week's quota
    assert grid.part_minutes(9) * 2 < 90 and all(j.max_steps for j in grid.PARTS[9])


def test_mitigation_jobs():
    m5 = [j for p in (10, 11, 12) for j in grid.PARTS[p]]
    assert len(m5) == 3 * 14 and {j.model for j in m5} == set(grid.M5_MODELS)
    by = Counter((j.set, j.mode, j.variant) for j in m5)
    assert by[("support", "full", "cap1")] == 6 and by[("clinic", "full", "cap1")] == 0
    assert by[("clinic", "lora", "r64")] == 6 and by[("support", "lora", "r4")] == 6
    cap = grid.Job("target", "support", 1, "pythia410m", "full", variant="cap1")
    assert cap.name == "support-s1-pythia410m-full-cap1" and cap.data_variant == "cap1"
    assert "exposure" not in cap.score_parts and grid.Job("target", "support", 1, "pythia410m", "full",
                                                           variant="presidio").score_parts is None
    r4 = grid.Job("target", "clinic", 0, "pythia160m", "lora", variant="r4").train_config("d")
    assert (r4["lora_r"], r4["lora_alpha"], r4["lr"]) == (4, 8, 5e-4)


def test_dp_variants_make_valid_configs(tmp_path):
    # the sweep's settings (batch 1024, lr 1e-3 for full), person level at batch 256; -b and -lr override them
    for v, want in [("dprec-e8", ("record", 8.0, 1024, 1e-3, "fp16")), ("dpper-inf", ("person", None, 256, 1e-4, "fp16")),
                    ("dprec-e1-b256-lr3e-4", ("record", 1.0, 256, 3e-4, "fp16")),
                    ("dprec-e8-fp32", ("record", 8.0, 1024, 1e-3, "fp32"))]:
        cfg = grid.Job("probe", "support", 0, "pythia160m", "full", variant=v).train_config("d")
        (tmp_path / "c.json").write_text(json.dumps(cfg))
        c = TrainConfig.load(tmp_path / "c.json")
        assert (c.dp, c.dp_epsilon, c.dp_batch, c.lr, c.precision) == want, v
        assert c.warmup_steps < 1
    with pytest.raises(ValueError):
        grid.variant_settings("dprec-e8-b", "full")
    probe = grid.Job("probe", "support", 0, "pythia410m", "lora", variant="dprec-e8", max_steps=10)
    assert probe.name.endswith("-lora-dprec-e8-10steps") and probe.train_config("d")["max_steps"] == 10


def test_training_stops_when_every_loss_overflows(tmp_path):
    data = build(Config(set_name="clinic", people=40, canaries_per_count=1, reference_canaries=1,
                        canary_copies=[1]), tmp_path / "data")

    class Overflowing(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.m = tiny(0)
            self.config = self.m.config

        def forward(self, **kw):
            out = self.m(**kw)
            if out.loss is not None:  # the evals call it without labels
                out.loss = out.loss * float("inf")
            return out

    cfg = TrainConfig(name="inf", data=str(data), model="tiny", epochs=1, batch_size=4, warmup_steps=1,
                      eval_every=10_000, eval_records=2, ckpt_every=0, log_every=1000)
    with pytest.raises(RuntimeError, match="non-finite loss"):
        train(cfg, tmp_path / "runs", encoder=ENC, model_factory=lambda c: Overflowing(), quiet=True)


def test_part_13_times_the_batched_step_first_under_new_names():
    probes = [j for j in grid.PARTS[13] if j.max_steps]
    assert len(probes) == 6 and {j.model for j in probes} == set(grid.M5_MODELS)
    # different names from part 9's, so attaching part 9's output never skips them
    assert not {j.name for j in probes} & {j.name for j in grid.PARTS[9]}
    sweep = [j for j in grid.PARTS[13] if not j.max_steps]
    assert len(sweep) == 12 and all(j.model == "pythia160m" and "-e8-b" in j.variant for j in sweep)
    person = grid.Job("probe", "support", 0, "pythia410m", "full", variant="dpper-e8", max_steps=20)
    assert person.minutes == pytest.approx((2 + 61.0 / 1.1 * 20 / 84) * 1.1)


def test_dp_parts():
    dp = [j for p in range(14, 20) for j in grid.PARTS[p]]
    assert len(dp) == 3 * (9 + 7) and all(j.kind == "target" for j in dp)
    by = Counter((j.set, j.model, j.mode, j.variant) for j in dp)
    assert by[("clinic", "pythia160m", "lora", "dprec-e1")] == 3 and by[("support", "pythia410m", "full", "dprec-e8")] == 3
    # epsilon infinity: its own lr from part 20, in parts 21 (support) and 22 (clinic), every seed
    assert not any(j.variant == "dprec-inf" for j in dp)
    inf = grid.PARTS[21] + grid.PARTS[22]
    assert len(inf) == 18 and {(j.set, j.seed) for j in grid.PARTS[21]} == {("support", s) for s in grid.SEEDS}
    full = grid.Job("target", "support", 0, "pythia160m", "full", variant="dprec-inf").train_config("d")
    lora = grid.Job("target", "clinic", 1, "pythia160m", "lora", variant="dprec-inf").train_config("d")
    assert (full["lr"], full["dp_epsilon"], lora["lr"]) == (1e-4, None, 1e-3)
    # an explicit lr in the variant still wins (the sweep)
    assert grid.Job("probe", "support", 0, "pythia160m", "full", variant="dprec-inf-lr3e-5").train_config("d")["lr"] == 3e-5
    sweep = grid.PARTS[20]
    assert all(j.kind == "probe" and not j.max_steps for j in sweep) and len(sweep) == 5
    assert sorted(j.train_config("d")["lr"] for j in sweep if j.mode == "full") == [3e-5, 1e-4, 3e-4]
    assert all(j.train_config("d")["dp_epsilon"] is None for j in sweep) and grid.part_minutes(20) < 90
    assert by[("support", "pythia410m", "full", "dpper-e8")] == 3 and by[("clinic", "pythia160m", "full", "dpper-e8")] == 0
    assert not any(j.model == "pythia410m" and j.variant in ("dprec-e1", "dprec-e3") for j in dp)
    assert {(j.set, j.seed) for j in grid.PARTS[16]} == {("support", 1)}
    lora = grid.Job("target", "clinic", 2, "pythia160m", "lora", variant="dprec-e3").train_config("d")
    assert (lora["dp_batch"], lora["lr"], lora["lora_r"]) == (1024, 3e-3, 16) and lora["dp_epsilon"] == 3.0
    big = grid.Job("target", "support", 0, "pythia410m", "full", variant="dprec-e8").train_config("d")
    assert big["dp_micro_tokens"] == 1024
    assert all(j.score_parts is None for j in dp)  # DP trains on the raw data, canaries too: every part is scored


def test_unlearning_parts(monkeypatch):
    sweep = grid.PARTS[23]
    big = next(j for j in sweep if j.variant == "sweep")
    assert len(big.methods) == 13 and not big.scored and all(grid.unlearn_settings(v)["lr"] for v in big.methods)
    assert grid.unlearn_settings("rmu05-lr1e-4-a10") == {"method": "rmu", "forget": "0.05", "lr": 1e-4, "rmu_alpha": 10.0}
    for bad in ("npo05-lr1e-5-a1", "npo5", "ngd05"):  # alpha is RMU's only
        with pytest.raises(ValueError):
            grid.unlearn_settings(bad)
    # without the sweep's settings a real run refuses to start, rather than running on a default
    monkeypatch.setattr(grid, "UNLEARN_SETTINGS", None)
    with pytest.raises(ValueError, match="sweep"):
        grid.unlearn_settings("npo05")
    monkeypatch.setattr(grid, "UNLEARN_SETTINGS", {"npo": {"lr": 2e-5}})
    assert grid.unlearn_settings("npo10") == {"method": "npo", "forget": "0.10", "lr": 2e-5}
    runs = [j for p in range(24, 30) for j in grid.PARTS[p]]
    assert {(j.set, j.seed) for j in runs} == {(s, k) for s in grid.SETS for k in grid.SEEDS}
    small = next(j for j in runs if j.kind == "unlearn" and j.model == "pythia160m")
    assert len(small.methods) == 12 and small.method_name("npo05") == "support-s0-pythia160m-full-npo05"
    # every unlearned model has its retrained one in the same part (support seed 0's 5% ones are in part 23), and all are asked about the same people
    for p in range(24, 30):
        gold = {(j.model, j.variant[2:]) for j in grid.PARTS[p] + (sweep if p == 24 else [])
                if j.kind == "target"}
        assert gold == {(j.model, v[-2:]) for j in grid.PARTS[p] if j.kind == "unlearn" for v in j.methods}
    assert all(j.score_options == {"extract_forget": "0.10"} for j in runs)
    # the target is the baseline's, bit for bit the same config but the name; the retrained one only loses people
    base = grid.Job("target", "support", 0, "pythia160m", "full").train_config("d")
    start = small.train_config("d")
    assert {k for k in start if start[k] != base.get(k)} == {"name"}
    gold = grid.Job("target", "support", 0, "pythia160m", "full", variant="wo05").train_config("d")
    assert gold["exclude_forget"] == "0.05" and gold["epochs"] == base["epochs"]
    # older jobs still score as they did
    assert grid.Job("target", "support", 0, "pythia160m", "full").score_options == {}


def test_the_challenges_run_where_the_control_does():
    assert [grid.challenged(v) for v in ("wo05", "npo05", "rmu05-lr1e-4-a1", "wo01", "npo10", "", "dprec-e8", "cap1")] \
        == [True, True, True, False, False, False, False, False]
    for p in range(24, 30):  # every challenged method has a challenged retrained model of its size
        jobs = grid.PARTS[p] + (grid.PARTS[23] if p == 24 else [])
        control = {j.model for j in jobs if j.kind == "target" and grid.challenged(j.variant)}
        assert control == {j.model for j in grid.PARTS[p] if any(map(grid.challenged, j.methods))}

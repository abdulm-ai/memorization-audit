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
    kinds = Counter(j.kind for j in jobs)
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


def test_every_part_fits_a_session():
    # 1.5x room until part 1 measured SmolLM2-360M at about twice its guess; the parts get re-planned from part 1's
    # full timings, and until then a part that runs over is finished by a re-run with its output attached
    for p in grid.PARTS:
        assert grid.part_minutes(p) < 11 * 60, p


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

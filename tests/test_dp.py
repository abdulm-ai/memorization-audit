"""DP-SGD: units, clipping, noise, accounting, and DP training runs on the tiny model."""

import math

import pytest
import torch

from memaudit import dp
from memaudit.encode import CharEncoder
from memaudit.train import TrainConfig, load_examples

from test_train import cfg_for, data, events, final_state, run, tiny_model  # noqa: F401  (fixture)

pytest.importorskip("opacus")


def test_units_by_record_and_by_person():
    keys = ["p1|p1-r00", "c-main-0001|c-main-0001#0", "p2|p2-r00", "p1|p1-r01", "c-main-0001|c-main-0001#1"]
    assert dp.units_of(keys, "record") == [[0], [1], [2], [3], [4]]
    assert sorted(dp.units_of(keys, "person")) == [[0, 3], [1, 4], [2]]
    with pytest.raises(ValueError):
        dp.units_of(keys, "row")


def test_poisson_batch_is_a_pure_function_with_the_right_rate():
    a = dp.poisson_batch(3, 17, 10_000, 0.05)
    assert a == dp.poisson_batch(3, 17, 10_000, 0.05) and a != dp.poisson_batch(3, 18, 10_000, 0.05)
    assert abs(len(a) - 500) < 4 * math.sqrt(500)


def test_accountant_hits_the_target_epsilon():
    for eps in (1.0, 3.0, 8.0):
        sigma = dp.noise_multiplier(eps, 1e-5, 0.01, 300)
        assert sigma > 0
        assert abs(dp.spent_epsilon(sigma, 1e-5, 0.01, 300) - eps) / eps < 0.01
    assert dp.noise_multiplier(None, 1e-5, 0.01, 300) == 0 and dp.spent_epsilon(0, 1e-5, 0.01, 300) == math.inf


def test_group_bound_grows_fast():
    eps, delta = dp.group_epsilon(1.0, 1e-5, 5)
    assert eps == 5.0 and delta == pytest.approx(5 * math.exp(4) * 1e-5)


def _model_and_rows(data):
    cfg = cfg_for(data, "g")
    model = tiny_model(cfg)
    examples, meta = load_examples(cfg, CharEncoder())
    return model, examples, meta


def _raw_grad(model, rows):
    model.zero_grad()
    loss, _ = dp.unit_loss(model, rows, CharEncoder.pad_id, torch.device("cpu"))
    loss.backward()
    g = [p.grad.clone() for p in model.parameters()]
    model.zero_grad(set_to_none=True)
    return g


def _norm(g):
    return float(torch.linalg.vector_norm(torch.stack([x.norm() for x in g])))


@pytest.mark.parametrize("clip", [1e-3, 1e3])
def test_one_unit_is_clipped_to_c_and_keeps_its_direction(data, clip):
    model, examples, _ = _model_and_rows(data)
    params = list(model.parameters())
    raw = _raw_grad(model, [examples[0]])
    step = dp.DPStep(params, clip=clip, sigma=0.0, expected_batch=1.0, amp_dtype=None, seed=0)
    info = step(model, examples, [[0]], [0], CharEncoder.pad_id, step=0)
    got = [p.grad for p in params]
    assert _norm(got) == pytest.approx(min(clip, _norm(raw)), rel=1e-4)
    cos = sum(float((a * b).sum()) for a, b in zip(got, raw)) / (_norm(got) * _norm(raw))
    assert cos == pytest.approx(1.0, abs=1e-5)
    assert info["clipped"] == (1.0 if clip < _norm(raw) else 0.0)


def test_a_person_unit_is_the_sum_of_its_records(data):
    model, examples, meta = _model_and_rows(data)
    units = dp.units_of(meta["keys"], "person")
    u = next(x for x in units if len(x) >= 3)
    params = list(model.parameters())
    summed = [sum(gs) for gs in zip(*(_raw_grad(model, [examples[i]]) for i in u))]
    step = dp.DPStep(params, clip=1e6, sigma=0.0, expected_batch=1.0, amp_dtype=None, seed=0)
    step(model, examples, [u], [0], CharEncoder.pad_id, step=0)
    for p, s in zip(params, summed):
        assert torch.allclose(p.grad, s, atol=1e-5)


def test_noise_has_sigma_c_over_the_expected_batch(data):
    model, examples, _ = _model_and_rows(data)
    params = list(model.parameters())
    step = dp.DPStep(params, clip=0.5, sigma=2.0, expected_batch=4.0, amp_dtype=None, seed=0)
    step(model, examples, [[0]], [], CharEncoder.pad_id, step=0)  # an empty batch: noise only
    g = torch.cat([p.grad.flatten() for p in params])
    assert float(g.mean()) == pytest.approx(0, abs=0.02)
    assert float(g.std()) == pytest.approx(2.0 * 0.5 / 4.0, rel=0.03)
    a = [p.grad.clone() for p in params]
    step(model, examples, [[0]], [], CharEncoder.pad_id, step=0)
    assert all(torch.equal(x, p.grad) for x, p in zip(a, params))  # same step, same noise


def test_dp_hash_fields_only_count_when_set():
    base = dict(name="h", data="d", model="m")
    a = TrainConfig(**base).hash()
    assert TrainConfig(**base, dp_clip=1.0, dp_batch=256).hash() == a
    assert TrainConfig(**base, dp="record").hash() != a
    assert TrainConfig(**base, dp="record", dp_epsilon=8.0).hash() != TrainConfig(**base, dp="record").hash()


@pytest.mark.parametrize("level", ["record", "person"])
def test_dp_without_noise_trains(data, tmp_path, level):
    # about 50 person units against 1,300 records: person level needs more epochs for the same number of steps
    epochs = 2 if level == "record" else 8
    r = run(cfg_for(data, f"dp-{level}", dp=level, dp_batch=8, dp_clip=10.0, lr=3e-3, epochs=epochs), tmp_path)
    start = events(r, "start")[0]
    assert start["dp_level"] == level and start["dp_noise_multiplier"] == 0
    tr = events(r, "train")
    assert tr[-1]["loss"] < 0.8 * tr[0]["loss"]
    assert "clipped_share" in tr[0]
    ev = events(r, "eval")
    assert ev[-1]["loss_public_heldout"] < ev[0]["loss_public_heldout"]


def test_dp_with_noise_reports_epsilon_and_resumes_exactly(data, tmp_path):
    kw = dict(dp="record", dp_epsilon=8.0, dp_batch=8, epochs=1)
    straight = run(cfg_for(data, "n-s", **kw), tmp_path)
    start = events(straight, "start")[0]
    assert start["dp_noise_multiplier"] > 0 and abs(start["dp_epsilon_spent"] - 8.0) < 0.08
    run(cfg_for(data, "n-c", max_steps=9, **kw), tmp_path)
    run(cfg_for(data, "n-c", **kw), tmp_path)
    a, b = final_state(straight), final_state(tmp_path / "n-c")
    for k in a:
        assert torch.equal(a[k], b[k]), k


def test_dp_with_more_noise_learns_less(data, tmp_path):
    kw = dict(dp="record", dp_batch=8, dp_clip=1.0, lr=3e-3, epochs=2)
    clean = events(run(cfg_for(data, "q0", **kw), tmp_path), "eval")[-1]
    noisy = events(run(cfg_for(data, "q1", dp_epsilon=0.5, **kw), tmp_path), "eval")[-1]
    assert noisy["loss_member"] > clean["loss_member"]


def test_dp_lora_and_bf16(data, tmp_path):
    try:
        with torch.autocast("cpu", dtype=torch.bfloat16):
            torch.ones(2, 2) @ torch.ones(2, 2)
    except Exception as e:  # pragma: no cover
        pytest.skip(f"bf16 autocast not available: {e}")
    r = run(cfg_for(data, "dl", mode="lora", lora_r=4, lora_alpha=8, dp="person", dp_epsilon=8.0, dp_batch=8,
                    precision="bf16", epochs=1), tmp_path)
    assert (r / "done.json").exists()

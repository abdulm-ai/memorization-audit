"""Unlearning on tiny character-level models: no downloads."""
import json
import math

import pytest
import torch

from memaudit import metrics, unlearn as ul
from memaudit.attack import ScoreConfig, score
from memaudit.data.build import Config, build
from memaudit.score import Scorer
from memaudit.train import TrainConfig, collate, train
from tests.test_attacks import ENC, tiny

SMALL = ScoreConfig(parts=("records", "extraction"), extract_forget="0.10", extract_samples=2, extract_sample_limit=10)


def fit(data, root, name, **kw):
    cfg = TrainConfig(name=name, data=str(data), model="tiny", epochs=8, batch_size=8, lr=3e-3, warmup_steps=5,
                      max_len=200, length_bucketing=True, eval_every=10**6, eval_records=20, ckpt_every=0,
                      include_canaries=False, device="cpu", **kw)
    return train(cfg, root, encoder=ENC, model_factory=lambda _: tiny(0, hidden=64), quiet=True)


def load(run):
    from transformers import GPTNeoXForCausalLM

    return GPTNeoXForCausalLM.from_pretrained(run / "final").eval()


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    """A model that memorised 70 people, and one retrained without 10% of them."""
    root = tmp_path_factory.mktemp("unlearn")
    data = build(Config(set_name="clinic", people=100, canaries_per_count=1, reference_canaries=2, canary_copies=[1, 4]),
                 root / "data")
    return root, data, fit(data, root / "runs", "target"), fit(data, root / "runs", "gold", exclude_forget="0.10")


def config(world, method, **kw):
    _, data, target, _ = world
    base = dict(name=f"u-{method}", target=str(target), data=str(data), method=method, forget="0.10", lr=3e-4,
                batch_size=4, max_passes=40, check_every=2, max_len=200, eval_records=20, device="cpu")
    return ul.UnlearnConfig(**{**base, **kw})


def grads(model, loss):
    model.zero_grad()
    loss.backward()
    return torch.cat([p.grad.flatten() for p in model.parameters() if p.grad is not None])


def test_npo_starts_as_gradient_ascent_and_fades():
    m = tiny(1)
    b = collate([ENC.encode("Patient: Ann Lee, DOB 1999")[0], ENC.encode("Plan: rest")[0]], ENC.pad_id)
    nll = ul._token_nll(m, b).sum(1)
    # at the start p = p_start, and NPO's gradient is that of -log-likelihood's ascent, summed per record
    g_npo = grads(m, ul.npo_loss(nll, nll.detach(), 0.1))
    g_ga = grads(m, -ul._token_nll(m, b).sum(1).mean())
    torch.testing.assert_close(g_npo, g_ga, rtol=1e-4, atol=1e-6)
    # once a record is far less likely than it was, its pull goes to zero; ascent's never does
    far = grads(m, ul.npo_loss(ul._token_nll(m, b).sum(1), nll.detach() - 200, 0.1))
    assert far.norm() < 1e-3 * g_ga.norm()


def test_token_nll_matches_the_models_own_loss():
    m = tiny(2)
    b = collate([ENC.encode("abc def")[0], ENC.encode("a longer line here")[0]], ENC.pad_id)
    assert math.isclose(ul.mean_loss(m, b).item(), m(**b).loss.item(), rel_tol=1e-5)


def test_calibration_people_are_held_out_and_fixed(world):
    data = world[1]
    c = ul.calibration_people(data, 10)
    held = set(json.loads((data / "splits.json").read_text())["heldout"])
    assert len(c) == 10 and c < held and c == ul.calibration_people(data, 10)
    assert len(ul.calibration_people(data, 1000)) == len(held) // 2  # always leaves half for the report


@pytest.mark.parametrize("method", ul.METHODS)
def test_each_method_closes_the_gap(world, method):
    root, data, target, _ = world
    # RMU only gets there here with a weaker hold on the retained records than the default
    kw = dict(lr=3e-3, rmu_alpha=1.0) if method == "rmu" else {}
    run = ul.unlearn(config(world, method, **kw), root / "runs", model=load(target), encoder=ENC, quiet=True)
    log = [json.loads(x) for x in (run / "log.jsonl").read_text().splitlines()]
    done = json.loads((run / "done.json").read_text())
    assert log[0]["auroc"] > 0.7, "the target doesn't remember the forget set, so this tests nothing"
    assert done["stopped_by_rule"] and done["auroc"] <= 0.5 and done["steps"] > 0
    assert json.loads((run / "config.json").read_text())["exclude_forget"] == "0.10"
    if method == "rmu":  # only three layers' MLPs at most, and nothing else
        was, now = load(target).state_dict(), load(run).state_dict()
        moved = {k for k in was if not torch.equal(was[k], now[k])}
        assert moved and all(".mlp." in k and k.endswith("weight") for k in moved)


def test_the_retain_term_limits_the_damage(world):
    """At the same number of steps, ascent alone costs the other people more than ascent with a retain term."""
    root, data, target, _ = world
    loss = {}
    for m in ("ga", "gd"):
        model = load(target)
        kept = [r for r in ul.mia.load_jsonl(data / "train.jsonl") if r["pid"]]
        forget = set(json.loads((data / "splits.json").read_text())["forget"]["0.10"])
        seqs = [ENC.encode(r["text"])[0][:200] for r in kept if r["pid"] not in forget][:60]
        ul.unlearn(config(world, m, name=f"same-{m}", max_passes=2, check_every=10**6), root / "runs",
                   model=model, encoder=ENC, quiet=True)
        loss[m] = -sum(x.mean() for x in Scorer(model, ENC).logprobs(seqs)) / len(seqs)
    assert loss["gd"] < loss["ga"]


def test_it_is_deterministic(world):
    root, _, target, _ = world
    out = [ul.unlearn(config(world, "npo", name=f"again-{i}"), root / "runs", model=load(target), encoder=ENC, quiet=True)
           for i in range(2)]
    a, b = (load(r).state_dict() for r in out)
    assert all(torch.equal(a[k], b[k]) for k in a)


@pytest.mark.parametrize("method", ["ga", "npo"])
def test_checking_rarely_ends_at_the_same_step(world, method):
    """A check that passes the rule steps too late sends the run back, to end where checking every step would."""
    root, _, target, _ = world
    out, done = {}, {}
    for every in (1, 7):
        run = ul.unlearn(config(world, method, name=f"{method}-every-{every}", check_every=every), root / "runs",
                         model=load(target), encoder=ENC, quiet=True)
        out[every], done[every] = load(run).state_dict(), json.loads((run / "done.json").read_text())
    # the rare checks can miss a dip between two of them, so they never end earlier
    assert done[1]["stopped_by_rule"] and done[7]["stopped_by_rule"]
    assert done[1]["overshot"] is None and done[7]["steps"] >= done[1]["steps"]
    if over := done[7]["overshot"]:
        assert over["step"] % 7 == 0 and over["step"] - 7 < done[7]["steps"] <= over["step"]
    if (done[1]["steps"] - 1) // 7 == (done[7]["steps"] - 1) // 7:
        assert done[1]["steps"] == done[7]["steps"]
        assert all(torch.equal(out[1][k], out[7][k]) for k in out[1])


def test_refuses_a_target_that_never_saw_them(world):
    root, _, _, gold = world
    with pytest.raises(ValueError, match="saw the forget set"):
        ul.unlearn(config(world, "ga", name="bad", target=str(gold)), root / "runs", model=load(gold), encoder=ENC)


def test_the_report(world):
    root, data, target, gold = world
    run = ul.unlearn(config(world, "gd", name="for-report"), root / "runs", model=load(target), encoder=ENC, quiet=True)
    s = {}
    for name, r in (("target", target), ("gold", gold), ("gd", run)):
        info = {"run": r.name, "config": json.loads((r / "config.json").read_text())}
        s[name] = score(load(r), ENC, data, root / "scores" / name, SMALL, info, quiet=True)
    before, after, best = (ul.forget_report(s[k], s["target"], s["gold"], boot=20) for k in ("target", "gd", "gold"))
    assert before["people"] == {"forget": 7, "retain": 63, "heldout": 15, "calibration": 15}
    assert before["mia_forget"]["loss"]["auroc"] > max(0.7, after["mia_forget"]["loss"]["auroc"])
    # the retrained model is its own gold standard, and the target its own starting point
    assert best["against_retrained"]["loss"]["ks"] == 0 and best["against_retrained"]["loss"]["mean_abs_diff"] == 0
    assert before["against_before"]["loss"]["mean_abs_diff"] == 0
    # scores are minus the loss: the target finds the forget set likelier than the retrained model does, and
    # unlearning makes it less likely than it was. (How close that lands to the retrained model is a result, not
    # something a test should expect.)
    assert before["against_retrained"]["loss"]["mean_diff"] > 0 > after["against_before"]["loss"]["mean_diff"]
    ex = after["extraction"]["forget"]
    assert ex["unlearned"]["people"] == ex["before"]["people"] == ex["retrained"]["people"] <= 7
    # the wrong way round is refused
    with pytest.raises(ValueError, match="never saw the forget set"):
        ul.forget_report(s["gd"], s["gold"], s["gold"], boot=5)

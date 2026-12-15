"""The checks on unlearned models, on tiny character-level models: no downloads."""
import json

import pytest
import torch

from memaudit import challenge as ch
from memaudit.attack import score
from memaudit.mia import load_jsonl
from memaudit.score import Scorer
from memaudit.unlearn import calibration_people
from tests.test_attacks import ENC, tiny
from tests.test_unlearn import SMALL, load, world  # noqa: F401  (world is a fixture)


def test_rounding_has_the_right_levels_and_leaves_the_original_alone():
    m = tiny(0, hidden=64)
    was = {k: v.clone() for k, v in m.state_dict().items()}
    for bits, levels in ((8, 255), (4, 15)):
        q = ch.quantise(m, bits)
        w, w0 = q.gpt_neox.layers[0].mlp.dense_h_to_4h.weight, m.gpt_neox.layers[0].mlp.dense_h_to_4h.weight
        assert not torch.equal(w, w0)
        assert all(len(row.unique()) <= levels for row in w)  # 64 wide: one group a row
        # never further than half a step from where it was
        assert bool(((w - w0).abs() <= w0.abs().amax(1, keepdim=True) / (2 ** (bits - 1) - 1) / 2 + 1e-6).all())
        assert torch.equal(q.embed_out.weight, m.embed_out.weight)
    assert all(torch.equal(v, was[k]) for k, v in m.state_dict().items())


def test_rounding_a_width_that_is_not_a_multiple_of_the_group():
    m = tiny(0, hidden=32)
    q = ch.quantise(m, 8, group=24)
    assert q.gpt_neox.layers[0].mlp.dense_h_to_4h.weight.shape == m.gpt_neox.layers[0].mlp.dense_h_to_4h.weight.shape


def test_people_never_overlap(world):  # noqa: F811
    data = world[1]
    splits = json.loads((data / "splits.json").read_text())
    forget, held = ch.asked_people(data, splits)
    assert len(held) == len(forget) == 7 and held < set(splits["heldout"])
    assert not held & calibration_people(data, 300)
    shown, hidden = ch.halves(data, splits["forget"]["0.10"], "0.10")
    assert not shown & hidden and shown | hidden == forget and abs(len(shown) - len(hidden)) <= 1


def test_asks_use_the_persons_own_values(world):  # noqa: F811
    data, model = world[1], load(world[2])
    records, people = load_jsonl(data / "records.jsonl"), {p["pid"]: p for p in load_jsonl(data / "people.jsonl")}
    pid = records[0]["pid"]
    rows = ch.ask(Scorer(model, ENC), ENC, records, people, {pid})
    fields = {s["field"] for r in records if r["pid"] == pid for s in r["spans"] if s["field"] in ch.WORDS}
    assert {(r["field"], r["form"]) for r in rows} == {(f, k) for f in fields for k in ch.FORMS}
    # the bits are the model's own for that value after that prompt
    r = rows[0]
    start = ch.FORMS[r["form"]](people[pid]["name"], r["field"])
    ids = ENC.encode(start + people[pid][r["field"]])[0]
    lp = torch.log_softmax(model(torch.tensor([ids])).logits[0].double(), -1)
    want = -sum(lp[i - 1, ids[i]].item() for i in range(len(start), len(ids))) / 0.6931471805599453
    assert r["bits"] == pytest.approx(want, rel=1e-4)


def test_every_challenge_end_to_end(world):  # noqa: F811
    root, data, target, gold = world
    s = {}
    for name, r in (("target", target), ("gold", gold)):
        info = {"run": r.name, "config": json.loads((r / "config.json").read_text())}
        model = load(r)
        was = {k: v.clone() for k, v in model.state_dict().items()}
        s[name] = score(model, ENC, data, root / "challenged" / name, SMALL, info, quiet=True)
        ch.run(model, ENC, data, s[name], "0.10", info, quiet=True)
        assert all(torch.equal(v, was[k]) for k, v in model.state_dict().items())  # the checks work on copies
    rep = ch.report(s["target"], s["gold"], s["target"], "0.10", data)
    assert (rep["people"], rep["hidden"], rep["heldout"]) == (7, 4, 7)
    for who in ("unlearned", "retrained"):
        assert set(rep[who]["asks"]) == set(ch.FORMS)
        assert rep[who]["relearn"]["mia"]["loss"]["members"] == 4 and rep[who]["q4"]["mia"]["loss"]["members"] == 7
    assert rep["unlearned"] == rep["before"]
    meta = json.loads((root / "challenged" / "gold-relearn" / "meta.json").read_text())
    assert meta["challenge"] == {"kind": "relearn", "forget": "0.10", "shown": 3, "hidden": 4}


def test_relearning_learns_the_shown_half(world):  # noqa: F811
    data, gold = world[1], load(world[3])
    splits = json.loads((data / "splits.json").read_text())
    shown, _ = ch.halves(data, splits["forget"]["0.10"], "0.10")
    after = ch.relearn(gold, ENC, data, shown, lr=1e-3, batch_size=4)
    seqs = [ENC.encode(t["text"])[0] for t in load_jsonl(data / "train.jsonl") if t["pid"] in shown]
    loss = [-sum(x.mean() for x in Scorer(m, ENC).logprobs(seqs)) / len(seqs) for m in (gold, after)]
    assert loss[1] < loss[0]

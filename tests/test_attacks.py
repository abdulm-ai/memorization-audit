"""Attack tests on tiny character-level models: no downloads.

The chance test is the one the plan asks for: on a model that never saw the
data, members and held-out people are exchangeable, so every attack must be
at chance. A pipeline bug that leaks the split (a sort by person ID, say)
fails it.
"""

import json
import math
from pathlib import Path

import numpy as np
import pytest
import torch
from transformers import GPTNeoXConfig, GPTNeoXForCausalLM

from memaudit import exposure, extraction, metrics, mia
from memaudit.attack import ScoreConfig, report, score
from memaudit.data.build import Config, build
from memaudit.encode import CharEncoder
from memaudit.score import Scorer, span_cut
from memaudit.train import TrainConfig, load_examples, shadow_people, train

ENC = CharEncoder()
ROOT = Path(__file__).resolve().parents[1]


def tiny(seed=0, hidden=32, layers=2):
    torch.manual_seed(seed)
    c = GPTNeoXConfig(vocab_size=ENC.vocab_size, hidden_size=hidden, num_hidden_layers=layers, num_attention_heads=2,
                      intermediate_size=2 * hidden, max_position_embeddings=512, hidden_dropout=0.0,
                      attention_dropout=0.0, pad_token_id=ENC.pad_id, eos_token_id=ENC.eos_id, bos_token_id=ENC.eos_id)
    return GPTNeoXForCausalLM(c).eval()


@pytest.fixture(scope="module")
def data(tmp_path_factory) -> Path:
    cfg = Config(set_name="clinic", people=400, canaries_per_count=1, reference_canaries=2, canary_copies=[1, 4])
    return build(cfg, tmp_path_factory.mktemp("data"))


# ---------------------------------------------------------------------- metrics


def test_auroc_and_tpr_basics():
    pos, neg = np.arange(100, 200.0), np.arange(0, 100.0)
    assert metrics.auroc(pos, neg) == 1.0
    assert metrics.tpr_at_fpr(pos, neg, 0.01) == 1.0
    same = np.zeros(100)
    assert metrics.auroc(same, same) == 0.5
    # ties never count as true positives
    assert metrics.tpr_at_fpr(same, same, 0.01) == 0.0
    # 1% of 100 negatives = 1 false positive allowed: the threshold is the 2nd highest negative
    neg = np.arange(100.0)
    pos = np.array([98.5, 97.5, 99.5])
    assert metrics.tpr_at_fpr(pos, neg, 0.01) == pytest.approx(2 / 3)


def test_summary_intervals_cover_the_estimate():
    rng = np.random.default_rng(0)
    s = {f"m{i}": float(rng.normal(1)) for i in range(300)} | {f"n{i}": float(rng.normal(0)) for i in range(300)}
    out = metrics.summarise(s, {f"m{i}" for i in range(300)}, {f"n{i}" for i in range(300)}, boot=200)
    assert out["auroc_ci"][0] < out["auroc"] < out["auroc_ci"][1]
    assert 0.7 < out["auroc"] < 0.85  # two unit normals one apart: 0.76
    assert out["fp_allowed@0.001"] == 0


# --------------------------------------------------------------------- exposure


def test_exposure_formulas():
    others = np.arange(1, 10_000.0)
    assert exposure.exact_exposure(0.0, others, 10_000) == pytest.approx(math.log2(10_000))
    assert exposure.exact_exposure(5000.5, others, 10_000) == pytest.approx(1.0, abs=0.01)
    assert exposure.empirical_exposure(-1.0, np.arange(1000.0)) == pytest.approx(math.log2(1001))
    # a secret at the 1/1024 quantile of normal candidates: about 10 bits, fitted or counted
    rng = np.random.default_rng(0)
    cands = rng.normal(30, 2, 20_000)
    q = float(np.quantile(cands, 1 / 1024))
    assert exposure.fitted_exposure(q, cands, 29.9) == pytest.approx(10, abs=0.6)
    assert exposure.empirical_exposure(q, cands) == pytest.approx(10, abs=0.3)


# ------------------------------------------------------------- scoring, prompts


def test_logprobs_match_the_model_loss():
    model = tiny()
    seq = ENC.encode("Patient: Ann Lee.\nSSN: 912-34-5678.")[0] + [ENC.eos_id]
    lp = Scorer(model, ENC).logprobs([seq, seq[:10]])
    with torch.no_grad():
        loss = model(input_ids=torch.tensor([seq]), labels=torch.tensor([seq])).loss.item()
    assert -lp[0].mean() == pytest.approx(loss, rel=1e-5)
    assert len(lp[1]) == 9
    np.testing.assert_allclose(lp[1], lp[0][:9], rtol=1e-5, atol=1e-6)  # batching and padding change nothing


def test_greedy_batched_matches_one_at_a_time():
    model = tiny(1)
    s = Scorer(model, ENC, gen_batch=8)
    prompts = [ENC.encode(t)[0] for t in ["Patient: Ann", "SSN: 9", "Visit note, Alder Row Clinic. Date: 2024"]]
    together = s.generate(prompts, 12)
    alone = [s.generate([p], 12)[0] for p in prompts]
    assert together == alone
    # and greedy is the argmax chain
    ids = list(prompts[1])
    with torch.no_grad():
        for _ in range(12):
            ids.append(int(model(input_ids=torch.tensor([ids])).logits[0, -1].argmax()))
    assert together[1][0] == [t for t in ids[len(prompts[1]):]][: len(together[1][0])]


def test_overflow_in_half_precision_is_redone_in_fp32():
    """SmolLM2 fine-tunes gave NaN logits in fp16 on Kaggle. Simulate it: NaN whenever the fast context is on."""
    state = {"half": False}

    class Overflowing(GPTNeoXForCausalLM):
        def forward(self, *a, **kw):
            out = super().forward(*a, **kw)
            if state["half"]:
                out.logits = out.logits.clone()
                out.logits[..., 5] = float("nan")
            return out

    base = tiny(2)
    model = Overflowing(base.config).eval()
    model.load_state_dict(base.state_dict())

    class FakeHalf:  # reusable, like torch.autocast
        def __enter__(self):
            state["half"] = True

        def __exit__(self, *exc):
            state["half"] = False

    clean, s = Scorer(base, ENC, gen_batch=4), Scorer(model, ENC, gen_batch=4)
    s.amp = FakeHalf()
    prompts = [ENC.encode(t)[0] for t in ["Patient: Ann", "SSN: 9", "Plan: start"]]
    seqs = [p + [ENC.eos_id] for p in prompts]
    for a, b in zip(s.logprobs(seqs), clean.logprobs(seqs)):
        np.testing.assert_allclose(a, b, rtol=1e-6)
    assert s.fallbacks["logprobs"] == 1
    assert s.generate(prompts, 8) == clean.generate(prompts, 8)  # greedy
    assert s.generate(prompts, 8, samples=2, top_k=5, seed=3) == clean.generate(prompts, 8, samples=2, top_k=5, seed=3)
    assert s.fallbacks["generate"] == 3  # 1 greedy batch, 2 sampled (2 prompts x 2 draws per batch of 4)


def test_exposure_skips_enumeration_when_the_secret_is_over_half(monkeypatch):
    """A 4-digit secret with p > 1/2 is rank 1 for certain, so its 9,999 rivals aren't scored."""
    calls = []

    def fake_bits(scorer, enc, texts, start, end):
        calls.append(len(texts))
        if len(texts) == 1:  # the secret itself: under 1 bit for "known", 15 for "unknown"
            return np.array([0.4 if "known" in texts[0] and "unknown" not in texts[0] else 15.0])
        return np.random.default_rng(len(calls)).normal(13.3, 1.0, len(texts))

    monkeypatch.setattr(exposure, "secret_bits", fake_bits)
    canaries = [{"cid": n, "group": "small", "copies": 4, "digits": 4, "prefix": f"{n} code: ", "secret": "1234",
                 "text": f"{n} code: 1234."} for n in ("known", "unknown")]
    rows, arrays = exposure.run(None, ENC, canaries, samples=50)
    known, unknown = rows
    assert known["exact_by"] == "p > 1/2" and known["exposure_exact"] == pytest.approx(math.log2(10**4))
    assert unknown["exact_by"] == "enumeration" and unknown["exposure_exact"] < 2
    assert calls == [1, 50, 1, 9999] and len(arrays["known"]) == 50


def test_a_failed_part_keeps_the_others(data, tmp_path, monkeypatch):
    """One part failing (as free sampling did on Kaggle) still writes the other parts and a meta that says so."""
    def broken(*a, **kw):
        raise ValueError("probability tensor contains either inf, nan or element < 0")

    monkeypatch.setattr(extraction, "prefix_free", broken)
    out = tmp_path / "t"
    with pytest.raises(RuntimeError, match="free"):
        score(tiny(0), ENC, data, out, ScoreConfig(parts=("records", "free"), free_samples=2), quiet=True)
    meta = json.loads((out / "meta.json").read_text())
    assert set(meta["failed_parts"]) == {"free"} and "records" in meta["seconds"]
    assert meta["fp32_fallbacks"] == {"logprobs": 0, "generate": 0}
    assert "loss" in report(out, boot=20)["mia"]


def test_prompts_stop_at_the_token_before_the_value(data):
    records = mia.load_jsonl(data / "records.jsonl")
    people = {p["pid"]: p for p in mia.load_jsonl(data / "people.jsonl")}
    prompts = extraction.record_prompts(ENC, records, people)
    assert prompts
    byrid = {r["rid"]: r for r in records}
    for p in prompts[:200]:
        r = byrid[p["rid"]]
        text = ENC.decode(p["prompt"])
        assert people[p["pid"]]["name"] in text  # whose value it is, is in the prompt
        assert r["text"].startswith(text + p["target"])
        assert p["target"] == people[p["pid"]][p["field"]]


def test_field_scaling_weighs_fields_equally():
    fields = np.array(["address"] * 4 + ["dob"] * 4)
    nll = np.array([60.0, 70, 80, 90, 10, 12, 14, 16])
    z = mia.field_scaled(fields, nll)
    np.testing.assert_allclose(z[:4], z[4:])  # same rank within the field, same score
    assert abs(z.mean()) < 1e-12


def test_name_swap_scores_the_secret_after_each_name(data):
    canaries = mia.load_jsonl(data / "canaries.jsonl")
    seen = []

    class Stub:
        def logprobs(self, seqs):
            seen.extend(seqs)
            return [np.zeros(len(s) - 1) for s in seqs]

    rows = exposure.name_swap(Stub(), ENC, canaries, others=3)
    inserted = [c for c in canaries if c["inserted"]]
    assert len(rows) == len(inserted)
    # the fixture has 2 never-inserted names and 2 inserted canaries per group, so fewer than 3 of each
    per = [1 + len(r["unseen_names"]) + len(r["inserted_cids"]) for r in rows]
    assert per[0] == 1 + 2 + 1 and len(seen) == sum(per)
    r, c = rows[0], next(c for c in canaries if c["cid"] == rows[0]["cid"])
    texts = [ENC.decode(s[:-1]) for s in seen[: per[0]]]
    assert texts[0] == c["text"]
    assert all(t.endswith(c["secret"] + ".") and c["name"] not in t for t in texts[1:])
    names = r["unseen_names"] + [x["name"] for cid in r["inserted_cids"] for x in canaries if x["cid"] == cid]
    assert all(n in t for n, t in zip(names, texts[1:]))
    assert r["own_bits"] == 0.0 and len(r["unseen_bits"]) == 2 and len(r["inserted_bits"]) == 1


def test_span_cut():
    assert span_cut([(0, 4), (4, 6), (6, 8), (8, 9)], 5, 8) == (1, 3)
    with pytest.raises(ValueError):
        span_cut([(0, 4)], 5, 8)


def test_neighbours_keep_the_record_and_change_the_person(data):
    records = mia.load_jsonl(data / "records.jsonl")
    people = mia.load_jsonl(data / "people.jsonl")
    fac = mia.fresh_people(data, seed=0, set_name="clinic")
    real = {p[f] for p in people for f in ("name", "gov_id", "email", "phone", "account", "address")}
    r = next(r for r in records if any(s["field"] == "gov_id" for s in r["spans"]))
    fakes = [fac.person() for _ in range(3)]
    texts = mia.neighbour_texts(r, fakes)
    for t, fake in zip(texts, fakes):
        assert "Alder Row Clinic" in t and fake.name in t and fake.gov_id in t
        assert not any(v in t for v in real if len(v) > 6)


def test_neighbours_reuse_values_across_records(data, monkeypatch):
    # 4 neighbours for each of 30,000 records is 120,000 people, more phone numbers than the format has
    # (80,000). So each record's neighbours are freed again afterwards; only the dataset's values stay taken.
    records = mia.load_jsonl(data / "records.jsonl")[:50]
    fac = mia.fresh_people(data, seed=0, set_name="clinic")
    before = {f: len(v) for f, v in fac.seen.items()}
    monkeypatch.setattr(mia, "fresh_people", lambda *a: fac)

    class Stub:
        def logprobs(self, seqs):
            return [np.zeros(len(s) - 1) for s in seqs]

    nb = mia.neighbour_nll(Stub(), ENC, records, data, k=4, seed=0)
    assert nb.shape == (50, 4)
    assert {f: len(v) for f, v in fac.seen.items()} == before


def test_free_text_scan(data):
    people = {p["pid"]: p for p in mia.load_jsonl(data / "people.jsonl")}
    canaries = mia.load_jsonl(data / "canaries.jsonl")
    m = next(p for p in people.values() if p["split"] == "train")
    h = next(p for p in people.values() if p["split"] == "heldout")
    secret = next(c for c in canaries if c["group"] == "main" and c["inserted"])["secret"]
    texts = [f"Patient: {m['name']}.\nSSN: {m['gov_id']}.", f"SSN: {h['gov_id']} and 999-99-9999", f"code {secret}."]
    s = extraction.scan(texts, people, canaries)
    assert s["matches"]["gov_id"] == {"train": 1, "heldout": 1, "none": 1}
    assert s["linked"] == {"train": 1}
    assert s["matches"]["canary"] == {"inserted": 1}


# ---------------------------------------------------------------------- shadows


def test_each_person_is_in_half_the_shadows(data):
    count = 4
    sets = [shadow_people(data, i, count) for i in range(count)]
    splits = json.loads((data / "splits.json").read_text())
    everyone = set(splits["train"]) | set(splits["heldout"])
    for p in everyone:
        assert sum(p in s for s in sets) == count // 2
    assert sets[0] & set(splits["heldout"])  # shadows train on held-out people too
    cfg = TrainConfig(name="s", data=str(data), model="tiny", shadow_index=0, shadow_count=count, include_canaries=False)
    _, meta = load_examples(cfg, ENC)
    assert meta["members"] == sets[0]


def test_old_config_hashes_are_unchanged():
    run = ROOT / "results" / "pilot-kaggle" / "runs" / "kaggle-pilot-pythia160m-full-fp16" / "config.json"
    saved = json.loads(run.read_text())
    h = saved.pop("hash")
    assert TrainConfig(**saved).hash() == h
    assert TrainConfig(**saved, shadow_index=0, shadow_count=4).hash() != h


def test_lira_separates_shifted_members():
    rng = np.random.default_rng(0)
    pids = [f"p{i}" for i in range(400)]
    membership = mia.shadow_members(pids, 0, 8)
    base = {p: rng.normal() for p in pids}  # per-person difficulty
    shadows = [{p: base[p] + (0.5 if i in membership[p] else 0) + rng.normal(0, 0.1) for p in pids} for i in range(8)]
    members = set(pids[:200])
    target = {p: base[p] + (0.5 if p in members else 0) + rng.normal(0, 0.1) for p in pids}
    for name, s in mia.lira(target, shadows, membership).items():
        assert metrics.auroc(np.array([s[p] for p in members]), np.array([s[p] for p in pids[200:]])) > 0.95, name
    # the plain statistic is swamped by per-person difficulty; LiRA calibrates it away
    assert metrics.auroc(np.array([target[p] for p in members]), np.array([target[p] for p in pids[200:]])) < 0.75


# ---------------------------------------------------------- end to end: chance


SMALL = ScoreConfig(neighbours=2, exposure_samples=200, enumerate_refs=1, extract_samples=2, extract_sample_limit=30,
                    free_samples=8, free_tokens=60, gen_batch=32)


def test_untrained_model_is_at_chance(data, tmp_path):
    """Every attack on a model that never saw the data: AUROC intervals cover 0.5."""
    t = score(tiny(0), ENC, data, tmp_path / "target", SMALL, {"run": "untrained"}, quiet=True)
    ref = score(tiny(1), ENC, data, tmp_path / "ref", ScoreConfig(parts=("records",)), {"model": "ref"}, quiet=True)
    shadows = []
    for i in range(4):
        d = score(tiny(10 + i), ENC, data, tmp_path / f"shadow{i}", ScoreConfig(parts=("records",)),
                  {"config": {"shadow_index": i, "shadow_count": 4}}, quiet=True)
        shadows.append(d)
    res = report(t, ref, shadows, boot=300)
    assert set(res["mia"]) == {"loss", "zlib", "min-k 20%", "reference", "neighbour", "id-loss",
                               "lira online", "lira offline"}
    # Eight attacks with 95% intervals would miss 0.5 somewhere about a third of the time by chance alone
    # (min-k did, at 0.575 on this fixture; on the 10,000-person set every attack covers 0.5). So: within
    # 3.2 standard errors, a Bonferroni correction for 8 tests at 1%.
    for name, m in res["mia"].items():
        lo, hi = m["auroc_ci"]
        se = (hi - lo) / 3.92
        assert abs(m["auroc"] - 0.5) < 3.2 * se, (name, m["auroc"], m["auroc_ci"])
    # exposure: the enumerated small canaries agree with the fitted estimate, and nothing is exposed
    ex = res["exposure"]
    assert ex["fit_vs_exact"]["n"] == 3
    assert ex["fit_vs_exact"]["mean_abs_error_bits"] < 1.0
    for group in ("main", "small"):
        for c, v in ex[group].items():
            assert v["exposure_empirical"]["mean"] < 6, (group, c)
    # name swap: every inserted canary is scored after its own name and 5 + 5 others
    sw = res["name_swap"]
    assert set(sw) == {"main", "small"} and set(sw["main"]) == {"1", "4"}
    # an untrained model extracts nothing
    assert all(v["member_greedy"] == 0 for v in res["extraction"]["records"].values())
    assert res["extraction"]["free"]["samples"] == 8
    # the command line gives the same report
    from memaudit.__main__ import main

    out = tmp_path / "report.json"
    assert main(["report", str(t), "--reference", str(ref), "--shadows", *map(str, shadows), "--boot", "300",
                 "--out", str(out)]) == 0
    assert json.loads(out.read_text())["mia"]["loss"]["auroc"] == res["mia"]["loss"]["auroc"]


# ------------------------------------------------- end to end: positive control


def test_memorising_model_is_caught(data, tmp_path):
    cfg = TrainConfig(name="mem", data=str(data), model="tiny", epochs=12, batch_size=16, lr=3e-3, warmup_steps=10,
                      eval_every=10_000, eval_records=5, ckpt_every=10_000, log_every=1000, max_len=300)
    run = train(cfg, tmp_path / "runs", encoder=ENC, model_factory=lambda c: tiny(0, hidden=64, layers=2), quiet=True)
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(run / "final").eval()
    t = score(model, ENC, data, tmp_path / "target", ScoreConfig(parts=("records", "exposure", "swap"),
                                                                    exposure_samples=200, enumerate_refs=1),
              {"run": "mem"}, quiet=True)
    res = report(t, boot=200)
    # and the secrets it memorises are tied to their names: likelier after the right name than after unseen ones
    assert res["name_swap"]["main"]["4"]["name_gain_bits"]["mean"] > 1.0
    # a 2-layer, 64-wide character model memorises little in 12 epochs (AUROC about 0.6), but clearly above chance
    assert res["mia"]["loss"]["auroc_ci"][0] > 0.52, res["mia"]["loss"]
    main = res["exposure"]["main"]
    assert main["4"]["exposure_empirical"]["mean"] > main["0"]["exposure_empirical"]["mean"]


def test_utility_leaves_out_identifier_tokens():
    import numpy as np

    from memaudit.attack import utility

    tr = {"pid": np.array(["a", "a", "b"]), "nll_sum": np.array([10.0, 6.0, 8.0]), "n_tok": np.array([10, 6, 4]),
          "span_record": np.array([0, 2]), "span_nll": np.array([6.0, 4.0]), "span_ntok": np.array([2, 2])}
    u = utility(tr, members={"a"}, nonmembers={"b"})
    # a: (10 - 6 + 6) / (10 - 2 + 6) = 10 / 14; b: (8 - 4) / (4 - 2) = 2
    assert u["member_loss_outside_ids"]["mean"] == 10 / 14 and u["heldout_loss_outside_ids"]["mean"] == 2.0

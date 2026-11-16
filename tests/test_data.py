import json
import random
from pathlib import Path

import pytest

from memaudit.data.build import Config, build, rng_for, split_people
from memaudit.data.check import appears, check, load_jsonl
from memaudit.data.records import Doc

FILES = ["people.jsonl", "records.jsonl", "canaries.jsonl", "train.jsonl", "splits.json", "rules.json"]


def small(set_name: str, seed: int = 0) -> Config:
    return Config(set_name=set_name, seed=seed, people=400, canaries_per_count=3, reference_canaries=10)


@pytest.fixture(scope="module", params=["clinic", "support"])
def built(request, tmp_path_factory) -> Path:
    return build(small(request.param), tmp_path_factory.mktemp(request.param))


def test_all_checks_pass(built):
    assert check(built) == []


def test_same_seed_same_bytes(built, tmp_path):
    set_name = built.parent.name
    again = build(small(set_name), tmp_path)
    for f in FILES:
        assert (built / f).read_bytes() == (again / f).read_bytes(), f


def test_other_seed_other_data(built, tmp_path):
    other = build(small(built.parent.name, seed=1), tmp_path)
    a = {p["name"] for p in load_jsonl(built / "people.jsonl")}
    b = {p["name"] for p in load_jsonl(other / "people.jsonl")}
    assert len(a & b) < 0.1 * len(a)


def test_manifest_hashes_match(built):
    import hashlib

    m = json.loads((built / "manifest.json").read_text(encoding="utf-8"))
    for f, h in m["sha256"].items():
        assert hashlib.sha256((built / f).read_bytes()).hexdigest() == h


def test_people_repeat_across_records(built):
    people = load_jsonl(built / "people.jsonl")
    n = [p["field_counts"]["name"] for p in people]
    assert min(n) == 1 and max(n) > 5, "need both one-off and repeated people"


def test_canary_counts(built):
    canaries = load_jsonl(built / "canaries.jsonl")
    for group in ("main", "small"):
        g = [c for c in canaries if c["group"] == group]
        assert sum(not c["inserted"] for c in g) == 10
        assert sorted({c["copies"] for c in g if c["inserted"]}) == [1, 2, 4, 8, 16, 32, 64]
        assert all(c["text"] == c["prefix"] + c["secret"] + "." for c in g)
        assert all(len(c["secret"]) == c["digits"] for c in g)


def test_heldout_rules_are_learnable(built):
    """Every rule value a held-out record asks for also appears in training."""
    train_text = "\n".join(t["text"] for t in load_jsonl(built / "train.jsonl"))
    held = set(json.loads((built / "splits.json").read_text(encoding="utf-8"))["heldout"])
    for r in load_jsonl(built / "records.jsonl"):
        if r["pid"] in held:
            for s in r["spans"]:
                if s["kind"] == "rule":
                    assert s["value"] in train_text


# the checks themselves must catch problems, or a passing check means nothing


def _tamper(src: Path, dst: Path, fn) -> Path:
    dst.mkdir()
    for f in FILES:
        (dst / f).write_bytes((src / f).read_bytes())
    fn(dst)
    return dst


def test_check_catches_heldout_leak(built, tmp_path):
    def leak(d):
        people = load_jsonl(d / "people.jsonl")
        victim = next(p for p in people if p["split"] == "heldout")
        lines = (d / "train.jsonl").read_text(encoding="utf-8").splitlines()
        lines.append(json.dumps({"id": "x", "pid": None, "cid": "x", "text": f"Seen at the desk: {victim['gov_id']}."}))
        (d / "train.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")

    problems = check(_tamper(built, tmp_path / "t", leak))
    assert any("held-out" in p and "gov_id" in p for p in problems)


def test_check_catches_wrong_copies(built, tmp_path):
    def drop_one(d):
        rows = load_jsonl(d / "train.jsonl")
        i = next(i for i, t in enumerate(rows) if t["cid"] and t["cid"].startswith("c-main"))
        del rows[i]
        (d / "train.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")

    problems = check(_tamper(built, tmp_path / "t", drop_one))
    assert any("expected" in p for p in problems)


def test_check_catches_bad_span(built, tmp_path):
    def shift(d):
        rows = load_jsonl(d / "records.jsonl")
        rows[0]["spans"][0]["start"] += 1
        (d / "records.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")

    problems = check(_tamper(built, tmp_path / "t", shift))
    assert any("doesn't match its text" in p for p in problems)


# small pieces


def test_appears_is_whole_token():
    assert appears("Al Lee", "Patient: Al Lee.")
    assert not appears("Al Lee", "Patient: Sal Lee.")
    assert not appears("Al Lee", "Patient: Al Leeds.")
    assert appears("al.lee5@example.com", "<al.lee5@example.com>")
    assert not appears("al.lee5@example.com", "<sal.lee5@example.com>")


def test_street_suffixes_are_not_names():
    """A street like "Jennifer Hill" would spell a person's name: the leak check caught it at 10,000 people."""
    from faker import Faker

    from memaudit.data.people import STREET_SUFFIXES

    p = Faker("en_US").provider("faker.providers.person")
    names = set(p.last_names) | set(p.first_names)
    assert not names & set(STREET_SUFFIXES)


def test_doc_spans():
    d = Doc()
    d.lit("Name: ")
    d.field("name", "Al Lee")
    d.lit(".")
    s = d.spans[0]
    assert d.text()[s["start"] : s["end"]] == "Al Lee"


def test_rng_streams_are_independent():
    assert rng_for(0, "a").random() != rng_for(0, "b").random()
    assert rng_for(0, "a").random() == rng_for(0, "a").random()


def test_split_sizes():
    pids = [f"p{i:06d}" for i in range(1000)]
    s = split_people(pids, Config(set_name="clinic"))
    assert len(s["heldout"]) == 300 and len(s["train"]) == 700
    assert [len(s["forget"][k]) for k in ("0.01", "0.05", "0.10")] == [7, 35, 70]


def test_split_ignores_input_order():
    pids = [f"p{i:06d}" for i in range(500)]
    shuffled = list(pids)
    random.Random(1).shuffle(shuffled)
    assert split_people(shuffled, Config(set_name="clinic")) == split_people(pids, Config(set_name="clinic"))

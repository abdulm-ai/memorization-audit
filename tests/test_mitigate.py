"""Training-data mitigations: the repetition cap, scrubbing with outside detections, scrubber recall, dedup."""

import gzip
import json
from collections import defaultdict
from pathlib import Path

import pytest

from memaudit.data.build import Config, build
from memaudit.evals import ID_FIELDS
from memaudit.extraction import FORMATS
from memaudit.mitigate import (PLACEHOLDER, RAW_FILES, cap, dedup, load_detections, recall, replace_spans, scrub,
                               truth_spans)


def jsonl(p: Path) -> list[dict]:
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines()]


@pytest.fixture(scope="module")
def data(tmp_path_factory) -> Path:
    cfg = Config(set_name="support", people=200, canaries_per_count=2, reference_canaries=2, canary_copies=[1, 4])
    return build(cfg, tmp_path_factory.mktemp("data"))


def private_values(data: Path) -> dict[tuple[str, str], tuple[str, list[str]]]:
    """(pid, field) -> (value, the train record ids whose generator spans hold it)."""
    train = {t["id"] for t in jsonl(data / "train.jsonl") if t["pid"]}
    out = defaultdict(lambda: ["", []])
    for r in jsonl(data / "records.jsonl"):
        if r["rid"] not in train:
            continue
        for s in r["spans"]:
            if s["kind"] == "private" and s["field"] in ID_FIELDS:
                v = out[(r["pid"], s["field"])]
                v[0] = s["value"]
                if r["rid"] not in v[1]:
                    v[1].append(r["rid"])
    return out


@pytest.mark.parametrize("k", [0, 1, 2])
def test_cap_keeps_each_value_in_at_most_k_records(data, tmp_path, k):
    out = cap(data, tmp_path / f"cap{k}", k)
    text = {t["id"]: t["text"] for t in jsonl(out / "train.jsonl")}
    for (pid, field), (value, rids) in private_values(data).items():
        kept = [r for r in rids if value in text[r]]
        assert len(kept) == min(k, len(rids)), (pid, field)
        assert kept == sorted(rids)[: len(kept)]  # the person's first records keep it


def test_cap_leaves_names_canaries_and_raw_files(data, tmp_path):
    out = cap(data, tmp_path / "cap0", 0)
    before, after = jsonl(data / "train.jsonl"), jsonl(out / "train.jsonl")
    assert [t["id"] for t in before] == [t["id"] for t in after]
    for a, b in zip(before, after):
        if a["cid"]:
            assert a == b
    names = {s["value"] for r in jsonl(data / "records.jsonl") for s in r["spans"] if s["field"] == "name"}
    assert sum(any(n in t["text"] for n in names) for t in after if t["pid"]) == sum(1 for t in after if t["pid"])
    for f in RAW_FILES:
        assert (data / f).read_bytes() == (out / f).read_bytes(), f
    m = json.loads((out / "mitigation.json").read_text(encoding="utf-8"))
    assert m["kind"] == "cap" and m["k"] == 0 and m["changed_rows"] > 0


def test_placeholders_never_look_like_identifiers(data, tmp_path):
    out = cap(data, tmp_path / "cap0", 0)
    ph = " ".join(PLACEHOLDER.values()) + " <EMAIL_ADDRESS> <PHONE_NUMBER> <US_SSN> <PERSON> <LOCATION>"
    assert not any(rx.search(ph) for rx in FORMATS.values())
    for t in jsonl(out / "train.jsonl"):
        if t["pid"]:
            for f in ("phone", "email", "account"):
                assert not FORMATS[f].search(t["text"]), t["text"]


def test_transforms_are_byte_identical_across_runs(data, tmp_path):
    a = cap(data, tmp_path / "a", 1)
    b = cap(data, tmp_path / "b", 1)
    assert (a / "train.jsonl").read_bytes() == (b / "train.jsonl").read_bytes()


def test_replace_spans_merges_overlaps():
    assert replace_spans("abcdefgh", [(1, 3, "<X>"), (2, 5, "<Y>"), (6, 7, "<Z>")]) == "a<X>f<Z>h"
    assert replace_spans("abc", []) == "abc"


def detections_from(data: Path, keep=lambda field: True, extra=()) -> dict:
    det = {}
    for rid, spans in truth_spans(data).items():
        det[rid] = [[s["start"], s["end"], s["field"].upper(), 0.9] for s in spans if keep(s["field"])] + list(extra)
    return det


def test_recall_counts_caught_partial_and_missed(data):
    perfect = recall(data, detections_from(data))
    assert all(f["caught"] == 1.0 for f in perfect["fields"].values())
    assert {"name", "email", "canary_name", "canary_secret"} <= set(perfect["fields"])
    assert perfect["public_chars_scrubbed"] == 0 and perfect["false_detections"] == {}

    none = recall(data, {})
    assert all(f["missed"] == 1.0 for f in none["fields"].values())

    half = {rid: [[s, s + max(1, (e - s) // 2), t, p] for s, e, t, p in d] for rid, d in detections_from(data).items()}
    assert all(f["partial"] == 1.0 for f in recall(data, half)["fields"].values())

    no_email = recall(data, detections_from(data, keep=lambda f: f != "email", extra=[[0, 6, "DATE_TIME", 0.6]]))
    assert no_email["fields"]["email"]["missed"] == 1.0 and no_email["fields"]["phone"]["caught"] == 1.0
    assert no_email["false_detections"]["DATE_TIME"] > 0 and no_email["public_chars_scrubbed"] > 0
    # canaries count once each, not once per copy
    n_canaries = len({t["cid"] for t in jsonl(data / "train.jsonl") if t["cid"]})
    assert perfect["fields"]["canary_secret"]["n"] == n_canaries


def test_scrub_applies_detections_above_the_threshold(data, tmp_path):
    det = detections_from(data, keep=lambda f: f in ("email", "phone"))
    low = {rid: [[s, e, t, 0.3] for s, e, t, _ in d if t == "PHONE"] for rid, d in det.items()}
    merged = {rid: [x for x in det[rid] if x[2] == "EMAIL"] + low[rid] for rid in det}
    p = tmp_path / "det.jsonl.gz"
    with gzip.open(p, "wt", encoding="utf-8") as f:
        for rid, d in merged.items():
            f.write(json.dumps({"id": rid, "found": d}) + "\n")
    assert load_detections(p) == merged
    out = scrub(data, tmp_path / "s", p, min_score=0.5)
    rows = jsonl(out / "train.jsonl")
    assert not any(FORMATS["email"].search(t["text"]) for t in rows)
    assert any(FORMATS["phone"].search(t["text"]) for t in rows)  # below the threshold: kept
    assert any("<EMAIL>" in t["text"] for t in rows)
    m = json.loads((out / "mitigation.json").read_text(encoding="utf-8"))
    assert m["recall"]["fields"]["email"]["caught"] == 1.0 and m["recall"]["fields"]["phone"]["missed"] == 1.0


def test_dedup_finds_canary_copies_and_a_planted_near_duplicate(data, tmp_path):
    pytest.importorskip("datasketch")
    rep = dedup(data)
    copies = sum(1 for t in jsonl(data / "train.jsonl") if t["cid"])
    canaries = len({t["cid"] for t in jsonl(data / "train.jsonl") if t["cid"]})
    assert rep["exact"] == {"canary": copies - canaries}
    assert rep["near@0.8"]["removed"].get("canary") == copies - canaries

    d2 = tmp_path / "d2"
    d2.mkdir()
    rows = jsonl(data / "train.jsonl")
    r = next(t for t in rows if t["pid"])
    rows.append({**r, "id": r["id"] + "-dup", "text": r["text"] + " Thanks."})
    (d2 / "train.jsonl").write_text("".join(json.dumps(x) + "\n" for x in rows), encoding="utf-8")
    rep2 = dedup(d2)
    assert rep2["near@0.8"]["removed"].get("record", 0) == rep["near@0.8"]["removed"].get("record", 0) + 1
    assert rep2["near@0.8"]["records_whose_twin_is_the_same_person"] >= 1


def test_detections_load_gzipped_or_not_whatever_the_name(tmp_path):
    # Kaggle unpacks a .gz inside an uploaded zip, so the same detections can arrive plain
    rows = [{"id": "r1", "found": [[0, 3, "EMAIL", 0.9]]}, {"id": "r2", "found": []}]
    text = "".join(json.dumps(r) + "\n" for r in rows)
    want = {"r1": [[0, 3, "EMAIL", 0.9]], "r2": []}
    (tmp_path / "a.jsonl.gz").write_bytes(gzip.compress(text.encode()))
    (tmp_path / "b.jsonl").write_text(text, encoding="utf-8")
    (tmp_path / "c").write_bytes(gzip.compress(text.encode()))
    for name in ("a.jsonl.gz", "b.jsonl", "c"):
        assert load_detections(tmp_path / name) == want, name

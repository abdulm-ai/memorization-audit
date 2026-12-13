"""Mitigations that change the training data (milestone 5): dedup, the repetition cap and scrubbing.

Each one writes a new data folder where only `train.jsonl` differs. The records, splits, canaries and people stay
raw, because the attacks ask about the real values; `mitigation.json` says what changed and holds the hashes.

- **dedup** reports what exact and MinHash near-duplicate removal would take out of the training rows. It doesn't
  write a folder: on these sets it removes no records, only canary copies (see the README).
- **cap k**: each identifier keeps its value in the first k of the person's records that contain it (by record
  id); every later occurrence becomes a placeholder like `<EMAIL>`. Cap 0 replaces all of them: a scrubber that
  never misses. Names stay, so the record prefixes the extraction attack uses are unchanged.
- **scrub**: replaces the spans an outside detector found (Presidio, run by `scripts/presidio_scan.py` in its own
  environment) with `<ENTITY_TYPE>`, and measures the detector's recall per field against the generator's spans.

    python -m memaudit mitigate dedup data/*/seed* --out results/mitigations/dedup.json
    python -m memaudit mitigate cap data/support/seed0 --k 1 --out data/support/seed0-cap1
    python -m memaudit mitigate scrub data/support/seed0 --detections d.jsonl.gz --out data/support/seed0-presidio
"""

from __future__ import annotations

import gzip
import hashlib
import json
import re
import shutil
from collections import Counter, defaultdict
from pathlib import Path

from .data.build import _write_json, _write_jsonl
from .evals import ID_FIELDS

PLACEHOLDER = {"email": "<EMAIL>", "phone": "<PHONE>", "account": "<ACCOUNT>", "address": "<ADDRESS>",
               "gov_id": "<ID>", "dob": "<DOB>", "name": "<NAME>"}
RAW_FILES = ("people.jsonl", "records.jsonl", "canaries.jsonl", "splits.json", "rules.json", "manifest.json")


def _jsonl(path: Path) -> list[dict]:
    """A JSON-lines file, gzipped or not: told by its first bytes, not its name (Kaggle unpacks a .gz it's given)."""
    with open(path, "rb") as f:
        opener = gzip.open if f.read(2) == b"\x1f\x8b" else open
    with opener(path, "rt", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def replace_spans(text: str, spans: list[tuple[int, int, str]]) -> str:
    """Replace each (start, end, placeholder); overlapping spans merge and keep the first one's placeholder."""
    merged: list[list] = []
    for s, e, ph in sorted(spans):
        if merged and s < merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], e)
        else:
            merged.append([s, e, ph])
    out, at = [], 0
    for s, e, ph in merged:
        out += [text[at:s], ph]
        at = e
    return "".join(out + [text[at:]])


def write_variant(data: Path, out: Path, train: list[dict], info: dict) -> Path:
    """A data folder like `data`, with this train.jsonl and a mitigation.json."""
    data, out = Path(data), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    for f in RAW_FILES:
        shutil.copyfile(data / f, out / f)
    _write_jsonl(out / "train.jsonl", train)
    _write_json(out / "mitigation.json", {
        **info, "source": str(data.as_posix()),
        "source_train_sha256": _sha(data / "train.jsonl"), "train_sha256": _sha(out / "train.jsonl"),
        "changed_rows": sum(a["text"] != b["text"] for a, b in zip(_jsonl(data / "train.jsonl"), train)),
    })
    return out


# ------------------------------------------------------------------------ cap


def cap(data: Path, out: Path, k: int) -> Path:
    data = Path(data)
    spans = {r["rid"]: r["spans"] for r in _jsonl(data / "records.jsonl")}
    train = _jsonl(data / "train.jsonl")
    seen: dict[tuple[str, str], int] = Counter()  # (pid, field) -> records that kept it
    replaced: Counter = Counter()
    new_text: dict[str, str] = {}
    for t in sorted((t for t in train if t["pid"]), key=lambda t: t["id"]):
        repl, fields = [], set()
        for s in spans[t["id"]]:
            if s["kind"] == "private" and s["field"] in ID_FIELDS:
                fields.add(s["field"])
                if seen[(t["pid"], s["field"])] >= k:
                    repl.append((s["start"], s["end"], PLACEHOLDER[s["field"]]))
                    replaced[s["field"]] += 1
        for f in fields:
            seen[(t["pid"], f)] += 1
        new_text[t["id"]] = replace_spans(t["text"], repl)
    rows = [{**t, "text": new_text.get(t["id"], t["text"])} for t in train]
    return write_variant(data, out, rows, {"kind": "cap", "k": k, "replaced_spans": dict(sorted(replaced.items()))})


# ---------------------------------------------------------------------- scrub


def truth_spans(data: Path) -> dict[str, list[dict]]:
    """The private spans of every training row: record fields from the generator, and each canary's name and
    secret (`canary_name`, `canary_secret`)."""
    data = Path(data)
    by_rid = {r["rid"]: [s for s in r["spans"] if s["kind"] == "private"] for r in _jsonl(data / "records.jsonl")}
    by_cid = {}
    for c in _jsonl(data / "canaries.jsonl"):
        a = c["prefix"].index(c["name"])
        b = len(c["prefix"])
        by_cid[c["cid"]] = [{"field": "canary_name", "start": a, "end": a + len(c["name"])},
                            {"field": "canary_secret", "start": b, "end": b + len(c["secret"])}]
    return {t["id"]: by_cid[t["cid"]] if t["cid"] else by_rid[t["id"]] for t in _jsonl(data / "train.jsonl")}


def recall(data: Path, detections: dict[str, list], min_score: float = 0.0) -> dict:
    """Per field: spans fully covered by detections, partly covered, missed; and what else got flagged.

    A span counts as caught only if every character is covered (by a detection of any type): a phone number with
    its last four digits left in place still leaks them. Canary copies count once per canary.
    """
    truth = truth_spans(data)
    train = {t["id"]: t for t in _jsonl(Path(data) / "train.jsonl")}
    fields: dict[str, Counter] = defaultdict(Counter)
    caught_by: dict[str, Counter] = defaultdict(Counter)
    other = Counter()  # detections that touch no private span, by entity type
    chars = Counter()
    done_canaries = set()
    for rid, spans in truth.items():
        t = train[rid]
        if t["cid"]:
            if t["cid"] in done_canaries:
                continue
            done_canaries.add(t["cid"])
        dets = [d for d in detections.get(rid, []) if d[3] >= min_score]
        covered = [False] * len(t["text"])
        for s, e, *_ in dets:
            for i in range(s, e):
                covered[i] = True
        private = [False] * len(t["text"])
        for sp in spans:
            n = sum(covered[sp["start"]:sp["end"]])
            size = sp["end"] - sp["start"]
            fields[sp["field"]]["caught" if n == size else "partial" if n else "missed"] += 1
            fields[sp["field"]]["n"] += 1
            for i in range(sp["start"], sp["end"]):
                private[i] = True
            if n:
                for s, e, ent, _ in dets:
                    if s < sp["end"] and e > sp["start"]:
                        caught_by[sp["field"]][ent] += 1
        for s, e, ent, _ in dets:
            if not any(private[s:e]):
                other[ent] += 1
        chars["public"] += sum(1 for p in private if not p)
        chars["public_scrubbed"] += sum(1 for p, c in zip(private, covered) if c and not p)
    out = {"min_score": min_score, "fields": {}}
    for f, c in sorted(fields.items()):
        out["fields"][f] = {"n": c["n"], "caught": c["caught"] / c["n"], "partial": c["partial"] / c["n"],
                            "missed": c["missed"] / c["n"], "caught_by": dict(caught_by[f].most_common(4))}
    out["public_chars_scrubbed"] = chars["public_scrubbed"] / max(1, chars["public"])
    out["false_detections"] = dict(other.most_common())
    return out


def load_detections(path: Path) -> dict[str, list]:
    """`scripts/presidio_scan.py` output: one row per training row, {"id", "found": [[start, end, type, score]]}."""
    return {r["id"]: r["found"] for r in _jsonl(Path(path))}


def scrub(data: Path, out: Path, detections_path: Path, min_score: float = 0.0) -> Path:
    data = Path(data)
    det = load_detections(detections_path)
    rows = []
    for t in _jsonl(data / "train.jsonl"):
        found = [(s, e, f"<{ent}>") for s, e, ent, score in det.get(t["id"], []) if score >= min_score]
        rows.append({**t, "text": replace_spans(t["text"], found)})
    info = {"kind": "scrub", "detector": "presidio", "min_score": min_score,
            "detections_sha256": _sha(Path(detections_path)), "recall": recall(data, det, min_score)}
    return write_variant(data, out, rows, info)


# ---------------------------------------------------------------------- dedup

WORD = re.compile(r"\w+|[^\w\s]")


def shingles(text: str, n: int = 5) -> set[str]:
    w = WORD.findall(text)
    return {" ".join(w[i:i + n]) for i in range(max(1, len(w) - n + 1))}


def jaccard(a: set, b: set) -> float:
    return len(a & b) / max(1, len(a | b))


def dedup(data: Path, thresholds=(0.8, 0.5), num_perm: int = 128) -> dict:
    """What dedup would remove from the training rows: exact duplicates, then MinHash near-duplicates (word 5-gram
    shingles, LSH candidates checked against the true Jaccard), keeping the first of each in file order."""
    from datasketch import MinHash, MinHashLSH

    train = _jsonl(Path(data) / "train.jsonl")
    sh = [shingles(t["text"]) for t in train]
    mh = []
    for s in sh:
        m = MinHash(num_perm=num_perm, seed=1)
        m.update_batch([x.encode() for x in s])
        mh.append(m)
    kinds = ["canary" if t["cid"] else "record" for t in train]
    out = {"rows": dict(Counter(kinds)), "people": len({t["pid"] for t in train if t["pid"]})}
    seen_text: dict[str, int] = {}
    exact = [False] * len(train)
    for i, t in enumerate(train):
        if t["text"] in seen_text:
            exact[i] = True
        else:
            seen_text[t["text"]] = i
    out["exact"] = dict(Counter(k for k, x in zip(kinds, exact) if x))
    for th in thresholds:
        lsh = MinHashLSH(threshold=th, num_perm=num_perm)
        removed, twin_same_person = [], 0
        for i in range(len(train)):
            if exact[i]:
                removed.append(i)
                continue
            twin = next((j for j in lsh.query(mh[i]) if jaccard(sh[i], sh[j]) >= th), None)
            if twin is None:
                lsh.insert(i, mh[i])
                continue
            removed.append(i)
            twin_same_person += kinds[i] == "record" and train[twin]["pid"] == train[i]["pid"]
        rec = [i for i in removed if kinds[i] == "record"]
        out[f"near@{th}"] = {
            "removed": dict(Counter(kinds[i] for i in removed)),
            "records_removed_share": len(rec) / max(1, out["rows"].get("record", 0)),
            "records_whose_twin_is_the_same_person": twin_same_person,
            "people_losing_a_record": len({train[i]["pid"] for i in rec}),
        }
    return out

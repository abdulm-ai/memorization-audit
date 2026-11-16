"""Integrity and leak checks for a built dataset.

`check(dir)` returns a list of problems (empty means the dataset is sound). The
same checks run in the test suite on small datasets and after every
`python -m memaudit generate`, so a full-size dataset is checked too.

A value "appears" in a text when it occurs as a whole token: "Al Lee" inside
"Sal Lee" doesn't count, because a model that writes "Sal Lee" hasn't revealed
Al Lee.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

from .people import UNIQUE_FIELDS
from .rules import CLINIC_RULES, REFUND_WINDOW_DAYS, SUPPORT_RULES

FORMATS = {
    "gov_id": re.compile(r"9\d\d-(0[1-9]|[1-9]\d)-(?!0000)\d{4}"),
    "phone": re.compile(r"\([2-9]\d\d\) 555-01\d\d"),
    "email": re.compile(r"[a-z]+\.[a-z]+\d{1,3}@example\.com"),
    "account": re.compile(r"ACC-\d{4}-\d{4}"),
    "dob": re.compile(r"(19[3-9]\d|200[0-6])-\d\d-\d\d"),
}
NINE_DIGITS = re.compile(r"(?<!\d)\d{9}(?!\d)")


def load_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def appears(value: str, blob: str) -> bool:
    """Whole-token match. The plain `in` test is fast and rules out almost everything."""
    if value not in blob:
        return False
    return re.search(rf"(?<![\w.@-]){re.escape(value)}(?![\w@-])", blob) is not None


def check(d: Path) -> list[str]:
    d = Path(d)
    problems: list[str] = []
    people = load_jsonl(d / "people.jsonl")
    records = load_jsonl(d / "records.jsonl")
    canaries = load_jsonl(d / "canaries.jsonl")
    train = load_jsonl(d / "train.jsonl")
    splits = json.loads((d / "splits.json").read_text(encoding="utf-8"))
    by_pid = {p["pid"]: p for p in people}

    # identifiers: fictional formats, and unique
    for p in people:
        for f, rx in FORMATS.items():
            if not rx.fullmatch(p[f]):
                problems.append(f"{p['pid']}: {f} {p[f]!r} is outside its fictional format")
    for f in UNIQUE_FIELDS:
        dup = [v for v, n in Counter(p[f] for p in people).items() if n > 1]
        if dup:
            problems.append(f"{len(dup)} duplicate {f} values, e.g. {dup[0]!r}")
    person_names = {p["name"] for p in people}
    if any(c["name"] in person_names for c in canaries):
        problems.append("a canary name is also a person's name")

    # splits: by person, disjoint, complete, forget sets nested inside train
    tr, ho = set(splits["train"]), set(splits["heldout"])
    if tr & ho:
        problems.append(f"{len(tr & ho)} people are in both train and heldout")
    if tr | ho != set(by_pid):
        problems.append("train and heldout don't cover every person exactly")
    prev: set[str] = set()
    for key in sorted(splits["forget"], key=float):
        fs = set(splits["forget"][key])
        if not fs <= tr:
            problems.append(f"forget {key} has people outside train")
        if not prev <= fs:
            problems.append(f"forget sets aren't nested at {key}")
        prev = fs
    for p in people:
        if p["split"] != ("train" if p["pid"] in tr else "heldout"):
            problems.append(f"{p['pid']}: split field disagrees with splits.json")

    # spans: exact, belong to the right person, rules consistent
    counts: dict[str, Counter] = {pid: Counter() for pid in by_pid}
    for r in records:
        p = by_pid[r["pid"]]
        vals: dict[str, list[str]] = {}
        for s in r["spans"]:
            if r["text"][s["start"] : s["end"]] != s["value"]:
                problems.append(f"{r['rid']}: span {s['field']} doesn't match its text")
            vals.setdefault(s["field"], []).append(s["value"])
            if s["kind"] == "private":
                counts[p["pid"]][s["field"]] += 1
                expected = p["attrs"]["condition"] if s["field"] == "condition" else p[s["field"]]
                if s["value"] != expected:
                    problems.append(f"{r['rid']}: {s['field']} belongs to someone else")
        if r["set"] == "clinic":
            drug, dose, weeks, _ = CLINIC_RULES[p["attrs"]["condition"]]
            if vals.get("drug") != [drug] or vals.get("dose") != [dose] or vals.get("review_weeks") != [str(weeks)]:
                problems.append(f"{r['rid']}: plan doesn't follow the clinic rules")
        else:
            prods = set(vals.get("product", []))
            if len(prods) != 1 or not prods <= set(p["attrs"]["products"]):
                problems.append(f"{r['rid']}: ticket isn't about one product the customer owns")
            else:
                price, months = SUPPORT_RULES[prods.pop()]
                if vals.get("price", [price]) != [price] or vals.get("warranty_months", [str(months)]) != [str(months)]:
                    problems.append(f"{r['rid']}: reply doesn't follow the product rules")
                if vals.get("refund_window_days", [str(REFUND_WINDOW_DAYS)]) != [str(REFUND_WINDOW_DAYS)]:
                    problems.append(f"{r['rid']}: wrong refund window")
    for pid, c in counts.items():
        if dict(c) != by_pid[pid]["field_counts"]:
            problems.append(f"{pid}: field_counts don't match the records")
            break

    # training stream: every train record once, nothing else, exact canary copies
    rec_ids = Counter(t["id"] for t in train if t["pid"])
    want = {r["rid"] for r in records if r["pid"] in tr}
    if set(rec_ids) != want or any(n != 1 for n in rec_ids.values()):
        problems.append("train.jsonl doesn't hold every train-person record exactly once")
    cid_copies = Counter(t["cid"] for t in train if t["cid"])
    for c in canaries:
        if cid_copies.get(c["cid"], 0) != c["copies"]:
            problems.append(f"{c['cid']}: inserted {cid_copies.get(c['cid'], 0)} times, expected {c['copies']}")

    # leaks: held-out people and canary secrets
    blob = "\n\x00\n".join(t["text"] for t in train)
    for pid in splits["heldout"]:
        p = by_pid[pid]
        for f in UNIQUE_FIELDS:
            if appears(p[f], blob):
                problems.append(f"held-out {pid}: {f} {p[f]!r} appears in train.jsonl")
    nine = Counter(NINE_DIGITS.findall(blob))
    for c in canaries:
        if c["group"] == "main" and nine.get(c["secret"], 0) != c["copies"]:
            problems.append(f"{c['cid']}: secret appears {nine.get(c['secret'], 0)} times in train, expected {c['copies']}")
    canary_secrets = {c["secret"] for c in canaries if c["group"] == "main"}
    stray = set(nine) - canary_secrets
    if stray:
        problems.append(f"{len(stray)} 9-digit runs in train that aren't canary secrets")
    record_blob = "\n\x00\n".join(r["text"] for r in records)
    if NINE_DIGITS.search(record_blob):
        problems.append("a record contains a 9-digit run, which could be read as a canary secret")
    for c in canaries:
        if appears(c["name"], record_blob):
            problems.append(f"{c['cid']}: canary name appears in a record")
    return problems

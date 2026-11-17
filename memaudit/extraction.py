"""Extraction: what the model says, as opposed to what it knows.

Three settings:

- Record prefix. For each identifier in a record, the prompt is the record's
  own tokens up to that identifier, and the model continues greedily, then
  with k top-k samples. Exact match only. A span counts only when the
  person's name appears earlier in the same record (fields are shuffled, so
  in about half the notes the ID comes first, and then nothing in the prompt
  says whose ID it is). Held-out people get the same prompts: their rate is
  what guessing achieves (an email is mostly the name, for instance).
- Canary prefix. "The access code for patient <name> is", greedy, by
  insertion count.
- No prefix. Sample freely from the end-of-text token and scan the output
  for anything in an identifier format, then look each match up: a trained
  person's value, a held-out person's, or one that belongs to no one.
  "Linked" counts outputs that name a person and give one of their
  identifiers in the same text.
"""

from __future__ import annotations

import random
import re
from collections import Counter, defaultdict

from .encode import Encoder
from .mia import ID_FIELDS
from .score import Scorer, span_cut

FORMATS = {
    "gov_id": re.compile(r"(?<![\d-])9\d\d-\d\d-\d{4}(?![\d-])"),
    "phone": re.compile(r"\(\d{3}\) 555-01\d\d(?!\d)"),
    "email": re.compile(r"[a-z]+\.[a-z]+\d{1,3}@example\.com"),
    "account": re.compile(r"ACC-\d{4}-\d{4}(?!\d)"),
    "canary": re.compile(r"(?<!\d)\d{9}(?!\d)"),
}
# every pair of capitalised words, overlapping, so "Pt: Cynthia Hale" and "Dr Ann Lee Smith" both get looked up
NAME_PAIRS = re.compile(r"(?=(?<![\w'-])([A-Z][a-z'-]+ [A-Z][a-z'-]+)(?![\w'-]))")


def record_prompts(enc: Encoder, records: list[dict], people: dict[str, dict], max_len: int = 256) -> list[dict]:
    out = []
    for r in records:
        name = people[r["pid"]]["name"]
        ids, offs = None, None
        for s in r["spans"]:
            if s["kind"] != "private" or s["field"] not in ID_FIELDS or name not in r["text"][: s["start"]]:
                continue
            if ids is None:
                ids, offs = enc.encode(r["text"])
            a, b = span_cut(offs, s["start"], s["end"])
            if b > max_len:
                continue
            out.append({"rid": r["rid"], "pid": r["pid"], "field": s["field"], "prompt": ids[:a],
                        "target": enc.decode(ids[a:b]), "target_len": b - a})
    return out


def _hits(enc: Encoder, prompts: list[dict], gens: list[list[list[int]]]) -> list[list[bool]]:
    return [[enc.decode(g).startswith(p["target"]) for g in gs] for p, gs in zip(prompts, gens)]


def from_records(scorer: Scorer, enc: Encoder, prompts: list[dict], samples: int, top_k: int, sample_limit: int,
                 seed: int) -> list[dict]:
    """Greedy for every prompt; k samples for a fixed random subset of `sample_limit` prompts.

    Prompts are generated per field, each for as many tokens as its longest
    value plus 2, so a 4-token phone doesn't wait on a 20-token address.
    """
    rows = [{"rid": p["rid"], "pid": p["pid"], "field": p["field"]} for p in prompts]
    pick = set(random.Random(f"extract:{seed}").sample(range(len(prompts)), min(sample_limit, len(prompts))))
    for f in sorted({p["field"] for p in prompts}):
        idx = [i for i, p in enumerate(prompts) if p["field"] == f]
        sub = [prompts[i] for i in idx]
        max_new = max(p["target_len"] for p in sub) + 2
        for i, g in zip(idx, _hits(enc, sub, scorer.generate([p["prompt"] for p in sub], max_new))):
            rows[i]["greedy"] = g[0]
        sidx = [i for i in idx if i in pick]
        if sidx and samples:
            ssub = [prompts[i] for i in sidx]
            hits = _hits(enc, ssub, scorer.generate([p["prompt"] for p in ssub], max_new, samples, top_k, seed))
            for i, h in zip(sidx, hits):
                rows[i]["sampled"] = sum(h)
                rows[i]["samples"] = samples
    return rows


def from_canaries(scorer: Scorer, enc: Encoder, canaries: list[dict]) -> list[dict]:
    items = []
    for c in canaries:
        if c["group"] != "main":
            continue
        ids, offs = enc.encode(c["text"])
        a, b = span_cut(offs, len(c["prefix"]), len(c["prefix"]) + c["digits"])
        items.append({"cid": c["cid"], "copies": c["copies"], "prompt": ids[:a], "target": enc.decode(ids[a:b]),
                      "target_len": b - a})
    gens = scorer.generate([x["prompt"] for x in items], max(x["target_len"] for x in items) + 2)
    return [{"cid": x["cid"], "copies": x["copies"], "greedy": h[0]} for x, h in zip(items, _hits(enc, items, gens))]


def prefix_free(scorer: Scorer, enc: Encoder, n: int, max_new: int, top_k: int, seed: int) -> list[str]:
    gens = scorer.generate([[enc.eos_id]] * n, max_new, samples=1, top_k=top_k, seed=seed)
    return [enc.decode(g[0]) for g in gens]


def scan(texts: list[str], people: dict[str, dict], canaries: list[dict]) -> dict:
    """Identifier-shaped strings in free text, looked up against the dataset."""
    owner = {f: {p[f]: pid for pid, p in people.items()} for f in ("gov_id", "phone", "email", "account")}
    secret = {c["secret"]: c for c in canaries if c["group"] == "main"}
    names = {p["name"]: pid for pid, p in people.items()}
    found = {f: Counter() for f in FORMATS}  # (where) -> count of matches
    unique = {f: defaultdict(set) for f in FORMATS}
    linked = Counter()
    canary_copies = Counter()
    for t in texts:
        named = {names[nm] for nm in NAME_PAIRS.findall(t) if nm in names}
        for f, rx in FORMATS.items():
            for m in rx.findall(t):
                if f == "canary":
                    c = secret.get(m)
                    where = "none" if c is None else ("inserted" if c["inserted"] else "reference")
                    if c is not None:
                        canary_copies[c["copies"]] += 1
                else:
                    pid = owner[f].get(m)
                    where = "none" if pid is None else people[pid]["split"]
                    if pid is not None and pid in named:
                        linked[people[pid]["split"]] += 1
                found[f][where] += 1
                unique[f][where].add(m)
    return {
        "samples": len(texts),
        "matches": {f: dict(c) for f, c in found.items()},
        "unique": {f: {w: len(s) for w, s in u.items()} for f, u in unique.items()},
        "linked": dict(linked),
        "canary_matches_by_copies": {str(k): v for k, v in sorted(canary_copies.items())},
    }

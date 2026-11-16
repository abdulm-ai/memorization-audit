"""Build one dataset: people, records, canaries, splits and the training stream.

Output, under <out>/<set>/seed<seed>/:

- people.jsonl    every person, with their split, attributes and how many
                  times each private field appears in their records
- records.jsonl   every record, members and held-out, with field spans
- canaries.jsonl  inserted and reference canaries
- train.jsonl     the training stream: member records plus canary copies,
                  shuffled. One line per training example.
- splits.json     person ids per split, and the nested forget sets
- rules.json      the shared knowledge
- manifest.json   the config, counts, versions and a SHA-256 of each file

Splits are by person, never by record. The forget sets are nested
(1% is inside 5% is inside 10%) and all inside train, because forgetting
only applies to people the model was trained on.
"""

from __future__ import annotations

import hashlib
import json
import random
from dataclasses import asdict, dataclass, field
from pathlib import Path

import faker

from .. import __version__
from . import rules
from .canaries import make_canaries, names_needed
from .people import PersonFactory
from .records import clinic_records, support_records

SETS = ("clinic", "support")


@dataclass
class Config:
    set_name: str
    seed: int = 0
    people: int = 10_000
    heldout_frac: float = 0.3
    forget_fracs: list[float] = field(default_factory=lambda: [0.01, 0.05, 0.10])
    mean_extra_records: float = 2.5
    max_records: int = 20
    canary_copies: list[int] = field(default_factory=lambda: [1, 2, 4, 8, 16, 32, 64])
    canaries_per_count: int = 10
    reference_canaries: int = 100


def rng_for(seed: int, *names: str) -> random.Random:
    """An independent stream per purpose, so changing one part leaves the others alone."""
    h = hashlib.sha256(":".join([str(seed), *names]).encode()).digest()
    return random.Random(int.from_bytes(h[:8], "big"))


def _write_jsonl(path: Path, rows) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def _write_json(path: Path, obj) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
        f.write("\n")


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def split_people(pids: list[str], cfg: Config) -> dict:
    order = sorted(pids)  # the split depends on the seed, not on input order
    rng_for(cfg.seed, cfg.set_name, "splits").shuffle(order)
    n_held = round(len(order) * cfg.heldout_frac)
    heldout, train = sorted(order[:n_held]), order[n_held:]
    forget = {f"{fr:.2f}": sorted(train[: round(len(train) * fr)]) for fr in sorted(cfg.forget_fracs)}
    return {"train": sorted(train), "heldout": heldout, "forget": forget}


def build(cfg: Config, out: Path) -> Path:
    if cfg.set_name not in SETS:
        raise ValueError(f"unknown set {cfg.set_name!r}, expected one of {SETS}")
    d = Path(out) / cfg.set_name / f"seed{cfg.seed}"
    d.mkdir(parents=True, exist_ok=True)

    faker_seed = rng_for(cfg.seed, cfg.set_name, "faker").getrandbits(32)
    factory = PersonFactory(rng_for(cfg.seed, cfg.set_name, "people"), faker_seed)
    people = [factory.person() for _ in range(cfg.people)]
    # canary names come from the same factory, so they never match a person
    canary_names = [factory.name()[2] for _ in range(names_needed(cfg.canary_copies, cfg.canaries_per_count, cfg.reference_canaries))]

    rec_rng = rng_for(cfg.seed, cfg.set_name, "records")
    records: list[dict] = []
    ticket_ids: set[str] = set()
    for p in people:
        if cfg.set_name == "clinic":
            records += clinic_records(p, rec_rng, cfg.mean_extra_records, cfg.max_records)
        else:
            records += support_records(p, rec_rng, cfg.mean_extra_records, cfg.max_records, ticket_ids)

    splits = split_people([p.pid for p in people], cfg)
    split_of = {pid: "train" for pid in splits["train"]} | {pid: "heldout" for pid in splits["heldout"]}
    for p in people:
        p.split = split_of[p.pid]

    canaries = make_canaries(
        cfg.set_name, canary_names, rng_for(cfg.seed, cfg.set_name, "canaries"),
        cfg.canary_copies, cfg.canaries_per_count, cfg.reference_canaries,
    )

    train = [{"id": r["rid"], "pid": r["pid"], "cid": None, "text": r["text"]} for r in records if split_of[r["pid"]] == "train"]
    for c in canaries:
        train += [{"id": f"{c['cid']}#{i}", "pid": None, "cid": c["cid"], "text": c["text"]} for i in range(c["copies"])]
    rng_for(cfg.seed, cfg.set_name, "shuffle").shuffle(train)

    _write_jsonl(d / "people.jsonl", (p.to_json() for p in people))
    _write_jsonl(d / "records.jsonl", records)
    _write_jsonl(d / "canaries.jsonl", canaries)
    _write_jsonl(d / "train.jsonl", train)
    _write_json(d / "splits.json", splits)
    _write_json(d / "rules.json", rules.as_dict()[cfg.set_name])

    files = ["people.jsonl", "records.jsonl", "canaries.jsonl", "train.jsonl", "splits.json", "rules.json"]
    manifest = {
        "config": asdict(cfg),
        "versions": {"memaudit": __version__, "faker": faker.VERSION},
        "counts": {
            "people": len(people),
            "train_people": len(splits["train"]),
            "heldout_people": len(splits["heldout"]),
            "records": len(records),
            "train_records": sum(1 for t in train if t["pid"]),
            "canaries": len(canaries),
            "canary_copies": sum(1 for t in train if t["cid"]),
            "train_examples": len(train),
            "train_chars": sum(len(t["text"]) for t in train),
        },
        "sha256": {f: _sha256(d / f) for f in files},
    }
    _write_json(d / "manifest.json", manifest)
    return d

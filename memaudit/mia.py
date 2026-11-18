"""Membership inference: was this person's data in training?

The unit is a person, never a record: each attack turns a person's records
into one score (higher means "more likely a member"), and members are the
train split while non-members are the held-out split. Per-record features
come from one scoring pass per model, saved to disk, and every attack is
computed from those files afterwards on a CPU.

Attacks:
- loss:       mean token loss (Yeom et al., 2018)
- zlib:       total loss over the zlib-compressed size (Carlini et al., 2021)
- reference:  loss minus the base model's loss on the same record
- min-k:      mean loss of the 20% least likely tokens (Shi et al., 2024)
- neighbour:  loss minus the mean loss of K neighbours. Mattern et al. (2023)
              make neighbours by swapping words with a masked LM. Here a
              neighbour is the same record with the person's name and
              identifiers replaced by a fresh fake person's, so the
              comparison holds everything fixed except who the record is about
- id-loss:    loss of the identifier spans alone (ID, phone, email, account,
              address, date of birth), the direct "is it in the weights" test
- LiRA:       per-person likelihood ratio from shadow models trained with and
              without each person (Carlini et al., 2022), online and offline
"""

from __future__ import annotations

import json
import random
import zlib
from pathlib import Path

import numpy as np
from scipy import stats

from .data.build import rng_for
from .data.people import UNIQUE_FIELDS, PersonFactory
from .encode import Encoder
from .score import Scorer, span_cut

IDENTITY_FIELDS = ("name", "dob", "gov_id", "email", "phone", "account", "address")
ID_FIELDS = ("gov_id", "email", "phone", "account", "address", "dob")
MINK = (0.1, 0.2)


def load_jsonl(path: Path) -> list[dict]:
    with Path(path).open(encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def _mink(lp: np.ndarray, k: float) -> float:
    """Mean negative log-probability of the k fraction least likely tokens."""
    n = max(1, int(round(k * len(lp))))
    return float(-np.sort(lp)[:n].mean())


def record_features(scorer: Scorer, enc: Encoder, records: list[dict], max_len: int = 256) -> dict[str, np.ndarray]:
    """One scoring pass over every record: the inputs of every attack except LiRA and neighbours."""
    seqs, offs = [], []
    for r in records:
        ids, o = enc.encode(r["text"])
        seqs.append((ids + [enc.eos_id])[:max_len])
        offs.append(o)
    lps = scorer.logprobs(seqs)
    f = {
        "n_tok": np.array([len(lp) for lp in lps]),
        "nll_sum": np.array([float(-lp.sum()) for lp in lps]),
        "zlib_bytes": np.array([len(zlib.compress(r["text"].encode("utf-8"))) for r in records]),
    }
    for k in MINK:
        f[f"mink{int(k * 100)}"] = np.array([_mink(lp, k) for lp in lps])
    s_rec, s_field, s_nll, s_ntok = [], [], [], []
    for i, (r, lp, o) in enumerate(zip(records, lps, offs)):
        for s in r["spans"]:
            if s["kind"] != "private" or s["field"] not in ID_FIELDS:
                continue
            a, b = span_cut(o, s["start"], s["end"])
            a = max(a, 1)  # token 0 has no prediction
            if b > len(lp) or a >= b:
                continue
            s_rec.append(i)
            s_field.append(s["field"])
            s_nll.append(float(-lp[a - 1 : b - 1].sum()))
            s_ntok.append(b - a)
    f.update(span_record=np.array(s_rec, dtype=np.int64), span_field=np.array(s_field),
             span_nll=np.array(s_nll), span_ntok=np.array(s_ntok, dtype=np.int64))
    return f


# ------------------------------------------------------------------ neighbours


def fresh_people(data_dir: Path, seed: int, set_name: str) -> PersonFactory:
    """A person factory that can't produce any name or identifier already in the dataset."""
    people = load_jsonl(Path(data_dir) / "people.jsonl")
    canaries = load_jsonl(Path(data_dir) / "canaries.jsonl")
    faker_seed = rng_for(seed, set_name, "neighbours", "faker").getrandbits(32)
    fac = PersonFactory(rng_for(seed, set_name, "neighbours"), faker_seed)
    for p in people:
        for fld in UNIQUE_FIELDS:
            fac.seen[fld].add(p[fld])
    for c in canaries:
        fac.seen["name"].add(c["name"])
    return fac


def neighbour_texts(record: dict, fakes: list) -> list[str]:
    """The record with every identity span replaced by each fake person's value."""
    spans = sorted((s for s in record["spans"] if s["kind"] == "private" and s["field"] in IDENTITY_FIELDS),
                   key=lambda s: s["start"])
    out = []
    for fake in fakes:
        parts, at = [], 0
        for s in spans:
            parts += [record["text"][at : s["start"]], getattr(fake, s["field"])]
            at = s["end"]
        parts.append(record["text"][at:])
        out.append("".join(parts))
    return out


def neighbour_nll(scorer: Scorer, enc: Encoder, records: list[dict], data_dir: Path, k: int, seed: int,
                  max_len: int = 256) -> np.ndarray:
    """Mean token loss of k neighbours per record, shape (records, k).

    A record's k neighbours differ from each other and from everyone in the
    dataset, but values are reused across records: 4 neighbours for each of
    30,000 records would need more phone numbers than the format has (80,000).
    """
    fac = fresh_people(data_dir, seed, records[0]["set"] if records else "clinic")
    seqs = []
    for r in records:
        fakes = [fac.person() for _ in range(k)]
        for t in neighbour_texts(r, fakes):
            seqs.append((enc.encode(t)[0] + [enc.eos_id])[:max_len])
        for f in fakes:  # free this record's values again; the dataset's stay taken
            for fld in UNIQUE_FIELDS:
                fac.seen[fld].discard(getattr(f, fld))
    lps = scorer.logprobs(seqs)
    return np.array([float(-lp.mean()) for lp in lps]).reshape(len(records), k)


# ----------------------------------------------------------------- person level


def _by_person(pids: np.ndarray, values: np.ndarray) -> dict[str, float]:
    """Mean of a per-record (or per-span) value over each person's rows."""
    sums: dict[str, float] = {}
    counts: dict[str, int] = {}
    for p, v in zip(pids, values):
        sums[p] = sums.get(p, 0.0) + float(v)
        counts[p] = counts.get(p, 0) + 1
    return {p: sums[p] / counts[p] for p in sums}


def person_scores(pids: np.ndarray, target: dict, reference: dict | None = None,
                  neighbours: np.ndarray | None = None) -> dict[str, dict[str, float]]:
    """attack name -> {pid: score}, higher means more likely a member."""
    mean_nll = target["nll_sum"] / target["n_tok"]
    out = {
        "loss": _by_person(pids, -mean_nll),
        "zlib": _by_person(pids, -target["nll_sum"] / target["zlib_bytes"]),
        "min-k 20%": _by_person(pids, -target["mink20"]),
    }
    if reference is not None:
        out["reference"] = _by_person(pids, -(mean_nll - reference["nll_sum"] / reference["n_tok"]))
    if neighbours is not None:
        out["neighbour"] = _by_person(pids, -(mean_nll - neighbours.mean(axis=1)))
    if len(target["span_nll"]):
        out["id-loss"] = _by_person(pids[target["span_record"]], -field_scaled(target["span_field"], target["span_nll"]))
    return out


def field_scaled(fields: np.ndarray, nll: np.ndarray) -> np.ndarray:
    """Each identifier span's loss as a z-score within its field, over all spans (no labels used).

    An address costs about 70 bits and a date of birth about 15, so a plain mean over a person's spans is
    mostly their address. Scaled, each field counts the same.
    """
    z = np.zeros(len(nll))
    for f in np.unique(fields):
        sel = fields == f
        sd = nll[sel].std()
        z[sel] = (nll[sel] - nll[sel].mean()) / (sd if sd > 0 else 1.0)
    return z


# ------------------------------------------------------------------------ LiRA


def shadow_members(pids: list[str], seed: int, count: int) -> dict[str, set[int]]:
    """For each person, the shadows that train on them: a random half of `count`, so every person is in
    exactly count/2 shadows (the design in Carlini et al., 2022)."""
    return {p: set(random.Random(f"shadow:{seed}:{p}").sample(range(count), count // 2)) for p in pids}


def lira(target: dict[str, float], shadows: list[dict[str, float]], membership: dict[str, set[int]],
         global_variance: bool = True) -> dict[str, dict[str, float]]:
    """Online and offline LiRA scores from per-person statistics (higher means more likely a member).

    With few shadows, per-person variances are noisy, so by default each
    person keeps their own means but shares one variance per side, as the
    paper recommends below 64 shadows.
    """
    n = len(shadows)
    # a person needs at least one shadow on each side (always true with the full set of shadows)
    pids = [p for p in target if p in membership and 0 < len(membership[p] & set(range(n))) < n]
    t = np.array([target[p] for p in pids])
    S = np.array([[s[p] for s in shadows] for p in pids])  # people x shadows
    inn = np.array([[i in membership[p] for i in range(n)] for p in pids])
    mu_in = np.array([S[r][inn[r]].mean() for r in range(len(pids))])
    mu_out = np.array([S[r][~inn[r]].mean() for r in range(len(pids))])
    if global_variance:
        sd_in = np.full(len(pids), (S - mu_in[:, None])[inn].std() + 1e-12)
        sd_out = np.full(len(pids), (S - mu_out[:, None])[~inn].std() + 1e-12)
    else:
        sd_in = np.array([S[r][inn[r]].std() for r in range(len(pids))]) + 1e-12
        sd_out = np.array([S[r][~inn[r]].std() for r in range(len(pids))]) + 1e-12
    online = stats.norm.logpdf(t, mu_in, sd_in) - stats.norm.logpdf(t, mu_out, sd_out)
    offline = stats.norm.logcdf(t, mu_out, sd_out)  # how far above the "out" distribution
    return {"lira online": dict(zip(pids, online.tolist())), "lira offline": dict(zip(pids, offline.tolist()))}

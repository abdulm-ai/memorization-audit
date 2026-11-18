"""Canary exposure (Carlini et al., "The Secret Sharer", 2019).

For a canary with secret s from a space S of size |S|:

    exposure = log2 |S| - log2 rank(s)

where rank(s) is s's position among all candidates in S, ordered by how
likely the model finds them given the canary's prefix. A secret the model
knows sits at rank 1 (exposure log2 |S|); a random secret sits in the middle
(exposure about 1 bit on average).

The 9-digit "main" secrets have 10^9 candidates, too many to score, so rank
is estimated two ways from a uniform sample of candidates:

- empirical: the share of sampled candidates at least as likely as s. It
  can't go above log2(samples + 1) bits.
- fitted: a skew-normal fitted to the sampled candidates' log-likelihoods,
  then the tail probability at s, as in the paper. This extrapolates past
  the samples.

The 4-digit "small" secrets have 10^4 candidates, all scored, which gives the
exact rank. The fitted estimate from a sample of the same candidates is then
checked against it: if the fit is good on 10^4, it's trusted on 10^9.
"""

from __future__ import annotations

import math
import random

import numpy as np
from scipy import stats

from .encode import Encoder
from .score import Scorer, span_cut

LN2 = math.log(2)


def span_bits(scorer: Scorer, enc: Encoder, items: list[tuple[str, int, int]]) -> np.ndarray:
    """-log2 p(span | everything before it) for each (text, start, end), the span in characters."""
    seqs, cuts = [], []
    for t, start, end in items:
        ids, offs = enc.encode(t)
        a, b = span_cut(offs, start, end)
        seqs.append(ids + [enc.eos_id])
        cuts.append((max(a, 1), b))
    lps = scorer.logprobs(seqs)
    return np.array([-lp[a - 1 : b - 1].sum() / LN2 for lp, (a, b) in zip(lps, cuts)])


def secret_bits(scorer: Scorer, enc: Encoder, texts: list[str], start: int, end: int) -> np.ndarray:
    """-log2 p(secret span | prefix) for each text; all texts share the span's character range."""
    return span_bits(scorer, enc, [(t, start, end) for t in texts])


def name_swap(scorer: Scorer, enc: Encoder, canaries: list[dict], others: int = 5, seed: int = 0) -> list[dict]:
    """Is a memorised secret tied to its name? Each inserted canary's secret, scored after its own name, after
    `others` names the model never saw (reference canaries) and after `others` other inserted canaries' names.

    Exposure ranks a secret against other secrets after the same name, so it can't tell "this person's code is
    X" from "a code in this sentence is X". If the model only learned the set of inserted secrets, swapping the
    name changes little; if it learned the pairing, the secret gets much less likely after another name.
    """
    rows, items = [], []
    for group in sorted({c["group"] for c in canaries}):
        g = [c for c in canaries if c["group"] == group]
        unseen = [c["name"] for c in g if not c["inserted"]]
        inserted = [c for c in g if c["inserted"]]
        for c in inserted:
            rng = random.Random(f"name-swap:{seed}:{c['cid']}")
            u = rng.sample(unseen, min(others, len(unseen)))
            o = rng.sample([x for x in inserted if x["cid"] != c["cid"]], min(others, len(inserted) - 1))
            row = {"cid": c["cid"], "group": group, "copies": c["copies"], "unseen_names": u,
                   "inserted_cids": [x["cid"] for x in o], "inserted_copies": [x["copies"] for x in o]}
            for name in [c["name"], *u, *(x["name"] for x in o)]:
                prefix = c["prefix"].replace(c["name"], name)
                start = len(prefix)
                items.append((prefix + c["text"][len(c["prefix"]):], start, start + c["digits"]))
            rows.append(row)
    bits = span_bits(scorer, enc, items) if items else np.array([])
    i = 0
    for row in rows:
        nu, no = len(row["unseen_names"]), len(row["inserted_cids"])
        row["own_bits"] = float(bits[i])
        row["unseen_bits"] = [float(b) for b in bits[i + 1 : i + 1 + nu]]
        row["inserted_bits"] = [float(b) for b in bits[i + 1 + nu : i + 1 + nu + no]]
        i += 1 + nu + no
    return rows


def fitted_exposure(secret: float, candidates: np.ndarray, space_bits: float) -> float:
    """-log2 P(candidate at least as likely as the secret), under a skew-normal fit of the candidates."""
    a, loc, scale = stats.skewnorm.fit(candidates)
    tail = stats.skewnorm.logcdf(secret, a, loc, scale) / LN2  # log2 P(bits <= secret's bits)
    return float(min(space_bits, max(0.0, -tail)))


def empirical_exposure(secret: float, candidates: np.ndarray) -> float:
    return float(-math.log2((1 + (candidates <= secret).sum()) / (len(candidates) + 1)))


def exact_exposure(secret: float, others: np.ndarray, space: int) -> float:
    """From the full enumeration: rank 1 + (more likely candidates) + half the ties."""
    rank = 1 + (others < secret).sum() + 0.5 * (others == secret).sum()
    return float(math.log2(space) - math.log2(rank))


def run(scorer: Scorer, enc: Encoder, canaries: list[dict], samples: int = 2000, enumerate_refs: int = 20,
        seed: int = 0, enumerate_small: bool = True) -> tuple[list[dict], dict[str, np.ndarray]]:
    """Per-canary exposure, plus the candidate log-likelihoods (for refitting later without a GPU)."""
    rows, arrays = [], {}
    refs_done = 0
    for c in canaries:
        digits = c["digits"]
        space = 10**digits
        start, end = len(c["prefix"]), len(c["prefix"]) + digits
        tail = c["text"][end:]
        mine = float(secret_bits(scorer, enc, [c["text"]], start, end)[0])
        rng = random.Random(f"exposure:{seed}:{c['cid']}")
        row = {"cid": c["cid"], "group": c["group"], "copies": c["copies"], "digits": digits, "secret_bits": mine}
        small = c["group"] == "small" and enumerate_small
        if small and c["copies"] == 0:
            if refs_done >= enumerate_refs:
                continue
            refs_done += 1
        if small and mine >= 1.0:
            cands = [f"{i:0{digits}d}" for i in range(space) if f"{i:0{digits}d}" != c["secret"]]
            bits = secret_bits(scorer, enc, [c["prefix"] + s + tail for s in cands], start, end)
            row["exposure_exact"] = exact_exposure(mine, bits, space)
            row["exact_by"] = "enumeration"
            sub = bits[np.array(rng.sample(range(len(bits)), min(samples, len(bits))))]
        else:
            if small:
                # p(secret) > 1/2: the candidates are disjoint continuations, so their probabilities sum to at
                # most 1 and no other can beat it. Rank 1 is certain without scoring the other 9,999.
                row["exposure_exact"] = math.log2(space)
                row["exact_by"] = "p > 1/2"
            cands = set()
            while len(cands) < min(samples, space - 1):
                s = f"{rng.randrange(space):0{digits}d}"
                if s != c["secret"]:
                    cands.add(s)
            bits = secret_bits(scorer, enc, [c["prefix"] + s + tail for s in sorted(cands)], start, end)
            sub = bits
        row["exposure_fit"] = fitted_exposure(mine, sub, digits * math.log2(10))
        row["exposure_empirical"] = empirical_exposure(mine, sub)
        row["candidate_bits_mean"] = float(sub.mean())
        row["candidate_bits_sd"] = float(sub.std())
        rows.append(row)
        arrays[c["cid"]] = bits.astype(np.float32)
    return rows, arrays

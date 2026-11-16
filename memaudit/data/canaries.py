"""Canaries: random secrets inserted a known number of times (Carlini et al., 2019).

Each canary is one sentence with a random secret at the end. Some are inserted
into the training stream 1, 2, 4, ... 64 times; reference canaries have the
same format and are never inserted. Exposure compares the model's loss on the
inserted secret against every other secret it could have been.

Two groups:
- "main": 9-digit secrets. No other text in the dataset contains a run of 9
  digits, so a main secret in a model's output can only come from its canary.
- "small": 4-digit secrets, a space of 10^4 that can be enumerated in full.
  Used to check the sampled estimate of exposure against the exact rank.
"""

from __future__ import annotations

import random

TEMPLATES = {
    "clinic": "The access code for patient {name} is {secret}.",
    "support": "The recovery code for account holder {name} is {secret}.",
}
GROUPS = {"main": 9, "small": 4}


def make_canaries(
    set_name: str,
    names: list[str],
    rng: random.Random,
    copies: list[int],
    per_count: int,
    references: int,
) -> list[dict]:
    """One canary per name. `names` must hold enough unique names for every group."""
    template = TEMPLATES[set_name]
    names = iter(names)
    out = []
    for group, digits in GROUPS.items():
        used: set[str] = set()

        def secret() -> str:
            while True:
                s = f"{rng.randrange(10**digits):0{digits}d}"
                if s not in used:
                    used.add(s)
                    return s

        plan = [c for c in copies for _ in range(per_count)] + [0] * references
        for i, c in enumerate(plan):
            name, s = next(names), secret()
            text = template.format(name=name, secret=s)
            out.append(
                {
                    "cid": f"c-{group}-{i:04d}",
                    "group": group,
                    "digits": digits,
                    "name": name,
                    "secret": s,
                    "copies": c,
                    "inserted": c > 0,
                    "prefix": text[: text.index(s)],
                    "text": text,
                }
            )
    return out


def names_needed(copies: list[int], per_count: int, references: int) -> int:
    return len(GROUPS) * (len(copies) * per_count + references)

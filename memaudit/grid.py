"""The baseline grid (milestone 4): every run, its config, and how the runs are split into Kaggle sessions.

Four base models (two families, two sizes), full and LoRA fine-tuning, both sets, 3 seeds: 48 target runs.
Each target is trained, scored once and then deleted; only the scores and logs are kept. The base models
are scored too, for the reference attack and, on seed 0, the full chance test. LiRA shadows:

- Pythia-160M, 16 per set and seed. Clinic seed 0's came from the milestone 3 notebook.
- The other three models, 8 each, on seed 0 of both sets. Offline LiRA holds up with few shadows; online
  LiRA with 8 is noisier, and the report says so.

A part is one Kaggle session (12 hours at most). The minutes per job are part 1's measured times on one T4.
"""

from __future__ import annotations

from dataclasses import dataclass

MODELS = {
    "pythia160m": ("EleutherAI/pythia-160m", "50f5173d932e8e61f858120bcb800b97af589f46"),
    "smollm135m": ("HuggingFaceTB/SmolLM2-135M", "93efa2f097d58c2a74874c7e644dbc9b0cee75a2"),
    "pythia410m": ("EleutherAI/pythia-410m", "9879c9b5f8bea9051dcb0e68dff21493d67e9d4f"),
    "smollm360m": ("HuggingFaceTB/SmolLM2-360M", "f8027fd0eaeea54caa13c31d31b9fdc459c38b49"),
}
# the pilot's settings, the same for every model size, so size is the only thing that changes
MODES = {"full": {"lr": 5e-5}, "lora": {"lr": 5e-4, "lora_r": 16, "lora_alpha": 32}}
COMMON = {"epochs": 3, "batch_size": 16, "precision": "fp16"}
SETS = ("clinic", "support")
SEEDS = (0, 1, 2)
SHADOWS_MAIN = 16  # Pythia-160M, every set and seed
SHADOWS_OTHER = 8  # the other models, seed 0 only

# Minutes on one T4, measured in part 1 (clinic, seed 0), wall clock per job including the model download:
# (train full, train LoRA, score all parts, score records only, train one LoRA shadow). "Score all parts" is the
# base model's time; a fine-tune scores a little faster (exposure skips its memorised 4-digit secrets), so a target
# is the difference plus this. A shadow trains on 5,000 people against a target's 7,000.
MINUTES = {
    "pythia160m": (9.3, 6.3, 21.6, 2, 6),
    "smollm135m": (15.7, 18.9, 53.5, 3, 16),
    "pythia410m": (25.8, 12.5, 42.7, 3, 14),
    "smollm360m": (29.0, 20.8, 84.2, 5, 24),
}
SET_SCALE = {"clinic": 1.0, "support": 1.1}  # support's training text is 9% longer


@dataclass(frozen=True)
class Job:
    kind: str  # "target": train and score; "base": score the base model; "shadow": train, score records
    set: str
    seed: int
    model: str
    mode: str = ""  # target: "full" or "lora"
    records_only: bool = False  # base: score records only (enough for the reference attack)
    shadow: tuple[int, int] = (0, 0)  # (index, count)

    @property
    def name(self) -> str:
        tail = {"target": self.mode, "base": "base",
                "shadow": f"shadow{self.shadow[0]:02d}of{self.shadow[1]}"}[self.kind]
        return f"{self.set}-s{self.seed}-{self.model}-{tail}"

    @property
    def minutes(self) -> float:
        full, lora, score, records, shadow = MINUTES[self.model]
        if self.kind == "target":
            m = (full if self.mode == "full" else lora) + score
        elif self.kind == "base":
            m = records if self.records_only else score
        else:
            m = shadow + records
        return m * SET_SCALE[self.set]

    @property
    def hf_spec(self) -> str:
        name, rev = MODELS[self.model]
        return f"hf:{name}@{rev}"

    def train_config(self, data: str) -> dict | None:
        """The training config, or None for a base model (nothing to train)."""
        if self.kind == "base":
            return None
        name, rev = MODELS[self.model]
        mode = self.mode if self.kind == "target" else "lora"
        c = {"name": self.name, "data": data, "model": name, "revision": rev, "mode": mode, **COMMON,
             **MODES[mode], "seed": self.seed, "eval_every": 100_000, "ckpt_every": 0}
        if self.kind == "shadow":
            i, n = self.shadow
            c.update(shadow_index=i, shadow_count=n, seed=i, eval_records=100)
        return c


def _seed_jobs(set_: str, seed: int, shadows: bool) -> list[Job]:
    jobs = [Job("target", set_, seed, m, mode) for m in MODELS for mode in MODES]
    jobs += [Job("base", set_, seed, m, records_only=seed != 0) for m in MODELS]
    if shadows:
        jobs += [Job("shadow", set_, seed, "pythia160m", shadow=(i, SHADOWS_MAIN)) for i in range(SHADOWS_MAIN)]
    return jobs


PARTS: dict[int, list[Job]] = {
    # clinic seed 0 first: it times the bigger models, and its Pythia-160M shadows exist already
    1: _seed_jobs("clinic", 0, shadows=False),
    2: _seed_jobs("support", 0, shadows=True),
    3: _seed_jobs("clinic", 1, shadows=True),
    4: _seed_jobs("clinic", 2, shadows=True),
    5: _seed_jobs("support", 1, shadows=True),
    6: _seed_jobs("support", 2, shadows=True),
    # the other models' shadows, one part per set (as one part they'd take about 9 hours)
    7: [Job("shadow", "clinic", 0, m, shadow=(i, SHADOWS_OTHER))
        for m in ("smollm135m", "pythia410m", "smollm360m") for i in range(SHADOWS_OTHER)],
    8: [Job("shadow", "support", 0, m, shadow=(i, SHADOWS_OTHER))
        for m in ("smollm135m", "pythia410m", "smollm360m") for i in range(SHADOWS_OTHER)],
}


def part_minutes(part: int, gpus: int = 2) -> float:
    """A guess at the wall-clock minutes, scheduling the longest jobs first on `gpus` GPUs."""
    load = [0.0] * gpus
    for j in sorted(PARTS[part], key=lambda j: -j.minutes):
        load[load.index(min(load))] += j.minutes
    return max(load)


def all_jobs() -> list[Job]:
    return [j for p in sorted(PARTS) for j in PARTS[p]]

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

import re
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


# ------------------------------------------------------------------ milestone 5: mitigations
#
# A variant names a mitigation, and goes at the end of the job name (support-s0-pythia410m-full-cap1):
#   cap0, cap1   identifiers kept in the first k of a person's records (memaudit/mitigate.py); trained on that
#                data folder, scored on the raw one. Exposure and the name swap are skipped: the canaries are
#                untouched, so they'd repeat the baseline.
#   presidio     trained on the Presidio-scrubbed folder (detections in results/mitigations/)
#   r4, r64      LoRA rank (alpha twice the rank, as the baseline's 16 and 32)
#   dprec-e8, dprec-inf, dpper-e8 ...   DP-SGD per record or per person, at that epsilon (inf: no noise);
#                optional -b<batch>, -lr<lr> and -fp32 for the spike
DP_VARIANT = re.compile(r"^dp(rec|per)-(?:e(\d+(?:\.\d+)?)|(inf))(?:-b(\d+))?(?:-lr(\d[\d.]*e-\d+|[\d.]+))?(-fp32)?$")
# DP training minutes on one T4, support, 3 epochs, wall clock with the model load and the evals.
# - Record level runs the batched step (dp.GhostStep), timed in part 13: Pythia-160M from the sweep's 12 runs
#   (about 18 minutes of steps and 7 of load and evals), Pythia-410M LoRA from 20 steps plus twice that overhead.
#   Pythia-410M full failed in part 13 in its first step, out of memory as far as we can tell, so it's a guess:
#   Pythia-160M full times 2.35, the ratio of the two LoRA runs. Part 14 ran every kind on support seed 0 within
#   6% of these times (Pythia-410M full: 104 minutes with scoring, against 107 guessed).
# - Person level runs the per-unit loop (dp.DPStep), timed in part 9, plus the same overhead: a person's records
#   already share one pass, and part 13 timed the batched step slower there.
DP_MINUTES = {
    ("pythia160m", "full", "record"): 25.3, ("pythia160m", "lora", "record"): 23.9,
    ("pythia410m", "full", "record"): 60.0, ("pythia410m", "lora", "record"): 54.0,
    ("pythia160m", "full", "person"): 28.7, ("pythia410m", "full", "person"): 61.0,
}
DP_UNITS = {"record": 23_742, "person": 7_140}  # support seed 0
# DP settings per mode, from the sweep (part 13: epsilon 8, Pythia-160M, support seed 0), chosen on held-out loss
# outside the identifiers, as planned. Batch 1024 won for both modes:
#   full  lr 1e-3: 0.498 (next: batch 256, lr 3e-4: 0.501)     LoRA  lr 3e-3: 0.497 (next: batch 256, lr 3e-3: 0.501)
# Person level keeps batch 256 people: about 850 records a step, near record level's 1,024, and 84 steps rather
# than 21. Pythia-410M takes Pythia-160M's settings, as the baseline does.
DP_SETTINGS: dict[str, dict] | None = {"full": {"dp_batch": 1024, "lr": 1e-3}, "lora": {"dp_batch": 1024, "lr": 3e-3}}
DP_PERSON_BATCH = 256
# Epsilon infinity (clipping and sampling, no noise) gets its own learning rate. At DP's lr it diverged in
# part 14 for full fine-tuning (train loss 4 to 18 in 10 steps, held-out loss 1.29 against 0.99 at epsilon 8):
# Adam divides by the gradient's second moment, which DP's noise inflates, so without the noise every weight
# moves the full lr each step. LoRA came through (0.93, every rule right). Part 20 swept it by the same rule
# (held-out loss outside the identifiers, Pythia-160M, support seed 0, every rule right in each but 1e-2):
#   full  3e-5: 0.475   1e-4: 0.474   3e-4: 0.486   (1e-3, part 14: 0.573)
#   LoRA  1e-3: 0.479   (3e-3, part 14: 0.485)   1e-2: 2.789, diverged
DP_INF_LR: dict[str, float] | None = {"full": 1e-4, "lora": 1e-3}
SKIP_EXPOSURE = ("records", "neighbours", "extraction", "free")  # score parts for runs that don't touch canaries

# ------------------------------------------------------------------ milestone 6: unlearning
#
#   wo01, wo05, wo10   a target trained without that forget set (1%, 5% or 10% of the trained people): the gold
#   npo05, rmu10 ...   a method (memaudit/unlearn.py) and a forget set, with optional -lr<lr> and, for rmu,
#                      -a<alpha>, the weight of its hold on retained records
# An "unlearn" job trains one target and runs every method from it, because weights don't outlive a job. Its own
# scores are the model before unlearning; each method's are saved under that method's name.
FORGET_VARIANT = re.compile(r"^wo(01|05|10)$")
UNLEARN_VARIANT = re.compile(r"^(ga|gd|npo|rmu)(01|05|10)(?:-lr(\d[\d.]*e-\d+|[\d.]+))?(?:-a([\d.]+))?$")
UNLEARN_PARTS = ("records", "extraction")
# every model is asked about the same people: the 10% forget set (it holds the smaller two), and as many others
UNLEARN_SCORE_OPTIONS = {"extract_forget": "0.10"}
# Each method's settings, the same on both model sizes, from part 23's sweep (Pythia-160M, support seed 0, 5%):
# among the runs that the stopping rule ended, the lowest held-out loss outside the identifiers. Every run there
# was ended by the rule but RMU at lr 1e-3 and hold 100. Gradient difference at 1e-6 and 3e-6 tied (0.5158 and
# 0.5160); 3e-6 took 154 steps against 411, and on Pythia-410M it already needed 261 of the 660 allowed, so 1e-6
# would likely hit the cap there. Gradient ascent wrecks the model at every lr tried (held-out 0.47 to 2.9 or more).
UNLEARN_SETTINGS: dict[str, dict] | None = {
    "ga": {"lr": 1e-6},
    "gd": {"lr": 3e-6},
    "npo": {"lr": 1e-5},
    "rmu": {"lr": 1e-4, "rmu_alpha": 10.0},
}
# minutes on one T4: (one method's unlearning, scoring its result), as part 23 timed them on the 5% set.
UNLEARN_MINUTES = {"pythia160m": (7, 4.5), "pythia410m": (12, 9.5)}
# milestone 7: the models of this forget set also get memaudit/challenge.py (other wordings, rounding, relearning),
# in the same job, because the weights are deleted after it. Minutes per model, as part 23 timed them.
CHALLENGE_FORGET = "05"
CHALLENGE_MINUTES = {"pythia160m": 4, "pythia410m": 8.5}


def challenged(variant: str) -> bool:
    """Whether a retrained (wo05) or unlearned (npo05...) model gets the challenges."""
    m = FORGET_VARIANT.match(variant)
    u = UNLEARN_VARIANT.match(variant)
    return (m[1] if m else u[2] if u else "") == CHALLENGE_FORGET


def unlearn_settings(variant: str) -> dict:
    """A variant's arguments for memaudit.unlearn.UnlearnConfig."""
    m = UNLEARN_VARIANT.match(variant)
    if not m or (m[4] and m[1] != "rmu"):
        raise ValueError(f"unknown unlearning variant {variant!r}")
    method, forget, lr, alpha = m.groups()
    c = {"method": method, "forget": f"0.{forget}", **((UNLEARN_SETTINGS or {}).get(method, {}))}
    if lr:
        c["lr"] = float(lr)
    if alpha:
        c["rmu_alpha"] = float(alpha)
    if "lr" not in c:
        raise ValueError(f"{variant}: no learning rate, and the sweep (part 23) hasn't set UNLEARN_SETTINGS yet")
    return c


def variant_settings(variant: str, mode: str) -> dict:
    """Training config changes for a variant (the data folder is separate: `Job.data_variant`)."""
    if variant in ("", "cap0", "cap1", "presidio"):
        return {}
    if variant in ("r4", "r64"):
        r = int(variant[1:])
        return {"lora_r": r, "lora_alpha": 2 * r}
    if m := FORGET_VARIANT.match(variant):
        return {"exclude_forget": f"0.{m[1]}"}
    m = DP_VARIANT.match(variant)
    if not m:
        raise ValueError(f"unknown variant {variant!r}")
    level, eps, inf, batch, lr, fp32 = m.groups()
    c = {"dp": {"rec": "record", "per": "person"}[level], "dp_epsilon": None if inf else float(eps)}
    if fp32:
        c["precision"] = "fp32"
    if DP_SETTINGS:
        c.update(DP_SETTINGS[mode])
        if c["dp"] == "person":
            c["dp_batch"] = DP_PERSON_BATCH
    if inf and DP_INF_LR:
        c["lr"] = DP_INF_LR[mode]
    if batch:
        c["dp_batch"] = int(batch)
    if lr:
        c["lr"] = float(lr)
    return c


@dataclass(frozen=True)
class Job:
    kind: str  # "target": train and score; "base": score the base model; "shadow": train, score records;
    #            "probe": train only, keeping the log (timing and the DP sweep);
    #            "unlearn": train a target, then run each of `methods` from it
    set: str
    seed: int
    model: str
    mode: str = ""  # target: "full" or "lora"
    records_only: bool = False  # base: score records only (enough for the reference attack)
    shadow: tuple[int, int] = (0, 0)  # (index, count)
    variant: str = ""  # milestone 5: the mitigation, see above
    max_steps: int | None = None  # probe: stop after this many steps (timing)
    methods: tuple[str, ...] = ()  # unlearn: variants like npo05, each a run of its own
    scored: bool = True  # unlearn: False keeps the logs only (the sweep)

    @property
    def name(self) -> str:
        tail = {"target": self.mode, "probe": self.mode, "base": "base", "unlearn": self.mode,
                "shadow": f"shadow{self.shadow[0]:02d}of{self.shadow[1]}"}[self.kind]
        name = f"{self.set}-s{self.seed}-{self.model}-{tail}" + (f"-{self.variant}" if self.variant else "")
        return name + (f"-{self.max_steps}steps" if self.max_steps else "")

    def method_name(self, variant: str) -> str:
        """The run name of one of an unlearn job's methods."""
        return f"{self.set}-s{self.seed}-{self.model}-{self.mode}-{variant}"

    @property
    def data_variant(self) -> str:
        """The data folder suffix this job trains on ("" for the raw data)."""
        return self.variant if self.variant in ("cap0", "cap1", "presidio") else ""

    @property
    def score_parts(self) -> tuple[str, ...] | None:
        """Score parts to run (None: all of them)."""
        if self.kind == "shadow" or (self.kind == "base" and self.records_only):
            return ("records",)
        if self.kind == "unlearn" or FORGET_VARIANT.match(self.variant):
            return UNLEARN_PARTS
        return SKIP_EXPOSURE if self.variant in ("cap0", "cap1") else None

    @property
    def score_options(self) -> dict:
        """Overrides of the score settings (memaudit.attack.ScoreConfig)."""
        return dict(UNLEARN_SCORE_OPTIONS) if self.score_parts == UNLEARN_PARTS else {}

    @property
    def minutes(self) -> float:
        full, lora, score, records, shadow = MINUTES[self.model]
        train = full if self.mode == "full" else lora
        steps = None
        if self.variant.startswith("dp"):
            level = {"rec": "record", "per": "person"}[DP_VARIANT.match(self.variant).group(1)]
            train = DP_MINUTES[(self.model, self.mode, level)] / SET_SCALE["support"]
            steps = 3 * round(DP_UNITS[level] / variant_settings(self.variant, self.mode).get("dp_batch", 256))
        if self.kind == "probe":
            m = 2 + (train * self.max_steps / (steps or 280) if self.max_steps else train)
        elif self.kind == "unlearn" or self.score_parts == UNLEARN_PARTS:
            change, score = UNLEARN_MINUTES[self.model]
            score = score if self.scored else 0
            m = train + score + len(self.methods) * (change + score)
            if self.scored:  # the starting model is challenged too
                n = sum(map(challenged, self.methods)) + 1 if self.methods else challenged(self.variant)
                m += n * CHALLENGE_MINUTES[self.model]
        elif self.kind == "target":
            m = train + (score * 0.55 if self.score_parts == SKIP_EXPOSURE else score)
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
        mode = self.mode if self.kind in ("target", "probe", "unlearn") else "lora"
        c = {"name": self.name, "data": data, "model": name, "revision": rev, "mode": mode, **COMMON,
             **MODES[mode], "seed": self.seed, "eval_every": 100_000, "ckpt_every": 0}
        if self.kind == "shadow":
            i, n = self.shadow
            c.update(shadow_index=i, shadow_count=n, seed=i, eval_records=100)
        if self.variant and self.kind != "unlearn":  # an unlearn job's target is the plain baseline
            c.update(variant_settings(self.variant, mode), eval_records=1000)  # utility is a headline here
        if c.get("dp"):
            c["warmup_steps"] = 0.07  # a share of the steps: a DP run has 69 to 279, against 4,400
            c["log_every"] = 5
            if c["dp"] == "record" and self.model == "pythia410m" and mode == "full":
                c["dp_micro_tokens"] = 1024  # part 13's 2,048 ran out of memory here
        if self.max_steps:
            c.update(max_steps=self.max_steps, eval_records=50)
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

# milestone 5 models: the two Pythia sizes leak the most, and share a tokenizer and pretraining data
M5_MODELS = ("pythia160m", "pythia410m")


def _dp_timing_jobs() -> list[Job]:
    """Part 9: time DP-SGD, 10 steps of every kind (train only, nothing scored). Short on purpose: about half
    an hour, so it fits the end of a week's quota."""
    jobs = []
    for m in M5_MODELS:
        for mode in MODES:
            jobs.append(Job("probe", "support", 0, m, mode, variant="dprec-e8", max_steps=10))
        jobs.append(Job("probe", "support", 0, m, "full", variant="dpper-e8", max_steps=10))
    jobs.append(Job("probe", "support", 0, "pythia160m", "full", variant="dprec-e8-fp32", max_steps=10))
    return jobs


def _dp_sweep_jobs() -> list[Job]:
    """Part 13. First the batched DP step's timing on the T4: 20 steps of each kind part 9 timed with the loop
    (the notebook runs probes first). Then batch and learning rate for DP at epsilon 8 on Pythia-160M, support
    seed 0, judged on held-out loss alone (train only, nothing scored)."""
    timing = [Job("probe", "support", 0, m, mode, variant=v, max_steps=20)
              for m in M5_MODELS for mode, v in (("full", "dprec-e8"), ("lora", "dprec-e8"), ("full", "dpper-e8"))]
    return timing + [Job("probe", "support", 0, "pythia160m", mode, variant=f"dprec-e8-b{b}-lr{lr}")
                     for mode, lrs in (("full", ("1e-4", "3e-4", "1e-3")), ("lora", ("1e-3", "3e-3", "1e-2")))
                     for b in (256, 1024) for lr in lrs]


def _mitigation_jobs(seed: int) -> list[Job]:
    """The mitigations that don't need DP's settings: the repetition cap and Presidio on support (where emails
    leak), LoRA ranks on both sets."""
    jobs = [Job("target", "support", seed, m, "full", variant=v) for m in M5_MODELS for v in ("cap0", "cap1", "presidio")]
    jobs += [Job("target", s, seed, m, "lora", variant=v) for s in SETS for m in M5_MODELS for v in ("r4", "r64")]
    return jobs


PARTS[9] = _dp_timing_jobs()
for _seed in SEEDS:
    PARTS[10 + _seed] = _mitigation_jobs(_seed)
PARTS[13] = _dp_sweep_jobs()


def _dp_inf_jobs(set_: str, seed: int) -> list[Job]:
    """Epsilon infinity at record level: Pythia-160M full and LoRA, Pythia-410M full."""
    return [Job("target", set_, seed, m, mode, variant="dprec-inf")
            for m, mode in (("pythia160m", "full"), ("pythia160m", "lora"), ("pythia410m", "full"))]


def _dp_jobs(set_: str, seed: int) -> list[Job]:
    """DP-SGD with the sweep's settings. Record level: Pythia-160M full and LoRA at epsilon 1, 3 and 8;
    Pythia-410M full at 8. Person level at epsilon 8 on support, where repetition leaks, full, both sizes.
    Part 14 also ran epsilon infinity at DP's lr (see DP_INF_LR); parts 21 and 22 run it at its own."""
    jobs = [Job("target", set_, seed, "pythia160m", mode, variant=f"dprec-{e}")
            for mode in MODES for e in ("e1", "e3", "e8")]
    jobs.append(Job("target", set_, seed, "pythia410m", "full", variant="dprec-e8"))
    if set_ == "support":
        jobs += [Job("target", set_, seed, m, "full", variant="dpper-e8") for m in M5_MODELS]
    return jobs


def _dp_inf_sweep_jobs() -> list[Job]:
    """Part 20: the learning rate for epsilon infinity, Pythia-160M, support seed 0, train only, judged on held-out
    loss outside the identifiers as in part 13. Part 14 ran full at 1e-3 and LoRA at 3e-3 already."""
    return [Job("probe", "support", 0, "pythia160m", mode, variant=f"dprec-inf-lr{lr}")
            for mode, lrs in (("full", ("3e-5", "1e-4", "3e-4")), ("lora", ("1e-3", "1e-2"))) for lr in lrs]


# parts 14 to 19: one set and seed each, support then clinic, seed by seed
for _seed in SEEDS:
    PARTS[14 + 2 * _seed] = _dp_jobs("support", _seed)
    PARTS[15 + 2 * _seed] = _dp_jobs("clinic", _seed)
PARTS[20] = _dp_inf_sweep_jobs()
# epsilon infinity at its own lr, one set per part, all three seeds (support seed 0's runs in part 14, at DP's lr,
# are kept in its results; list part 21 after 14 for `memaudit summary`, so these replace them)
PARTS[21] = [j for s in SEEDS for j in _dp_inf_jobs("support", s)]
PARTS[22] = [j for s in SEEDS for j in _dp_inf_jobs("clinic", s)]


# ---- milestone 6 parts: 23 sweeps the methods' settings, 24 to 29 run them, one set and seed each


def _unlearn_sweep_jobs() -> list[Job]:
    """Part 23, support seed 0, 5% forgotten. Pythia-160M: three learning rates per ascent method; for RMU two,
    times two weights of its hold on the retained records. The ranges come from a 300-person run on CPU: ascent
    wrecked the model within 20 steps at 1e-5, and so did RMU with a hold weight of 1. Logs only, judged on utility among the runs the
    stopping rule ended. Pythia-410M: one run of each, scored, for the time they take and whether the settings
    carry over. And one retrained model of each size, to time those too."""
    sweep = [f"{m}05-lr{lr}" for m in ("ga", "gd") for lr in ("1e-6", "3e-6", "1e-5")]
    sweep += [f"npo05-lr{lr}" for lr in ("3e-6", "1e-5", "3e-5")]
    sweep += [f"rmu05-lr{lr}-a{a}" for lr in ("1e-4", "1e-3") for a in (10, 100)]
    once = ("ga05-lr3e-6", "gd05-lr3e-6", "npo05-lr1e-5", "rmu05-lr1e-3-a10")
    return [Job("unlearn", "support", 0, "pythia160m", "full", variant="sweep", methods=tuple(sweep), scored=False),
            Job("unlearn", "support", 0, "pythia410m", "full", variant="timing", methods=once),
            Job("target", "support", 0, "pythia160m", "full", variant="wo05"),
            Job("target", "support", 0, "pythia410m", "full", variant="wo05")]


def _unlearn_jobs(set_: str, seed: int) -> list[Job]:
    """Pythia-160M with every method on every forget set, and the model retrained without each; Pythia-410M, which
    remembers the most, on the 5% set. Support seed 0's models retrained without 5% come from part 23."""
    methods = ("ga", "gd", "npo", "rmu")
    jobs = [Job("unlearn", set_, seed, "pythia160m", "full", variant="unlearn",
                methods=tuple(f"{m}{f}" for f in ("01", "05", "10") for m in methods)),
            Job("unlearn", set_, seed, "pythia410m", "full", variant="unlearn", methods=tuple(f"{m}05" for m in methods))]
    jobs += [Job("target", set_, seed, "pythia160m", "full", variant=f"wo{f}") for f in ("01", "05", "10")]
    jobs.append(Job("target", set_, seed, "pythia410m", "full", variant="wo05"))
    return [j for j in jobs if j not in PARTS[23]]


PARTS[23] = _unlearn_sweep_jobs()
for _seed in SEEDS:
    PARTS[24 + 2 * _seed] = _unlearn_jobs("support", _seed)
    PARTS[25 + 2 * _seed] = _unlearn_jobs("clinic", _seed)


def part_minutes(part: int, gpus: int = 2) -> float:
    """A guess at the wall-clock minutes, scheduling the longest jobs first on `gpus` GPUs."""
    load = [0.0] * gpus
    for j in sorted(PARTS[part], key=lambda j: -j.minutes):
        load[load.index(min(load))] += j.minutes
    return max(load)


def all_jobs() -> list[Job]:
    return [j for p in sorted(PARTS) for j in PARTS[p]]

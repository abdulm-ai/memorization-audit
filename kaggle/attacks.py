# %% [markdown]
# # memorization-audit: attacks on the pilot models
#
# Milestone 3 on a Kaggle GPU (T4 x2, both GPUs used):
#
# 1. installs the code and regenerates the clinic data (seed 0), checking it's byte-identical to the local build;
# 2. finds the two pilot models (Pythia-160M, full and LoRA, 3 epochs) in the attached output of the pilot notebook;
# 3. trains 16 LiRA shadow models (LoRA, each on a random half of all 10,000 people);
# 4. scores the base model, both pilots and the shadows: per-record losses, neighbours, canary exposure
#    (with full enumeration of the 4-digit canaries), extraction and free sampling;
# 5. computes every attack (`python -m memaudit report`) and writes `results.zip` after each step.
#
# The base model never saw the data, so it's also the chance test: every attack on it must be at chance.
#
# Needs: GPU T4 x2, internet on, and two inputs: the code dataset and the pilot notebook's output.

# %% Settings
REQUIRED = "memaudit/attack.py"  # the code dataset must have this file

# %% include: setup.py
exec((__import__("pathlib").Path(__file__).parent / "setup.py").read_text(encoding="utf-8"))

# %% Attack settings
BASE = "hf:EleutherAI/pythia-160m@50f5173d932e8e61f858120bcb800b97af589f46"
SHADOWS = 2 if TEST else 16
# small numbers for the off-Kaggle test; the defaults (memaudit/attack.py ScoreConfig) on Kaggle
OPTIONS = {"neighbours": 2, "exposure_samples": 100, "enumerate": False, "canaries_per_count": 1,
           "extract_limit": 100, "extract_samples": 2, "extract_sample_limit": 20, "free_samples": 8,
           "free_tokens": 40} if TEST else {}
SCORES = WORKING / "scores"
SHADOW_RUNS = WORKING / "runs-shadows"
REPORTS = RESULTS / "reports"
REPORTS.mkdir(parents=True, exist_ok=True)
timings = {}


def timed(name: str, fn) -> None:
    t = time.time()
    fn()
    timings[name] = round((time.time() - t) / 60, 1)
    (RESULTS / "timings_minutes.json").write_text(json.dumps(timings, indent=2), encoding="utf-8")
    print(f"{name}: {timings[name]} min", flush=True)


def package() -> None:
    """Small outputs into results/: shadow logs, all scores, reports. Called after every step."""
    for run in sorted(SHADOW_RUNS.glob("*")):
        dst = RESULTS / "runs-shadows" / run.name
        dst.mkdir(parents=True, exist_ok=True)
        for f in ("config.json", "log.jsonl", "done.json"):
            if (run / f).exists():
                shutil.copy(run / f, dst / f)
    if SCORES.exists():
        shutil.copytree(SCORES, RESULTS / "scores", dirs_exist_ok=True)
    zip_results()


# %% Pilot models: from the pilot notebook's output (or trained small here in the off-Kaggle test)
def find_pilots() -> list[pathlib.Path]:
    return sorted({p.parent for p in INPUT.rglob("final") if (p.parent / "done.json").exists()
                   and p.parent.name.startswith("kaggle-pilot-")})


def small_config(name: str, mode: str, **kw) -> pathlib.Path:
    c = json.loads((CODE / "configs" / f"pilot-pythia160m-{mode}.json").read_text(encoding="utf-8"))
    c.update(name=name, data=str(DATA), precision="fp32" if TEST else "fp16", **kw)
    if TEST:
        c.update(epochs=1, eval_records=10, warmup_steps=5)
    path = WORKING / "configs" / f"{name}.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(c, indent=2), encoding="utf-8")
    return path


pilots = find_pilots()
if TEST and not pilots:
    for mode in ("lora", "full"):
        name = f"kaggle-pilot-pythia160m-{mode}-test"
        sh(sys.executable, "-m", "memaudit", "train", str(small_config(name, mode)), "--runs", str(WORKING / "runs"))
    pilots = sorted((WORKING / "runs").glob("kaggle-pilot-*"))
assert len(pilots) == 2, f"expected the 2 pilot runs (with final/) in the inputs, found {pilots}. Add the pilot notebook's output as an input."
print("pilots:", [str(p) for p in pilots])
notes.append(f"pilots: {[p.name for p in pilots]}")

# %% Phase 1: score the base model and both pilots, and train the shadows, two jobs at a time
jobs = []
for spec, out in [(BASE, "base"), *[(str(p), p.name) for p in pilots]]:
    jobs.append((f"score {out}", [sys.executable, "-m", "memaudit", "score", spec, "--data", str(DATA),
                                  "--out", str(SCORES / out), "--options", json.dumps(OPTIONS)]))
for i in range(SHADOWS):
    name = f"shadow-pythia160m-lora-{i:02d}of{SHADOWS}"
    cfg = small_config(name, "lora", shadow_index=i, shadow_count=SHADOWS, seed=i, eval_every=100_000,
                       eval_records=100)
    jobs.append((name, [sys.executable, "-m", "memaudit", "train", str(cfg), "--runs", str(SHADOW_RUNS)]))
timed("phase 1: score targets, train shadows", lambda: run_parallel(jobs))
for run in SHADOW_RUNS.glob("*"):
    (run / "ckpt" / "last.pt").unlink(missing_ok=True)  # only needed to resume; the adapter is in final/
package()

# %% Phase 2: score the shadows (per-record losses only, for LiRA)
jobs = [(f"score {r.name}", [sys.executable, "-m", "memaudit", "score", str(r), "--data", str(DATA),
                             "--out", str(SCORES / r.name), "--parts", "records"])
        for r in sorted(SHADOW_RUNS.glob("shadow-*"))]
timed("phase 2: score shadows", lambda: run_parallel(jobs))
package()

# %% Reports: every attack, from the saved scores (CPU)
shadow_scores = [str(d) for d in sorted(SCORES.glob("shadow-*"))]


def do_reports():
    for name in ["base", *[p.name for p in pilots]]:
        ref = [] if name == "base" else ["--reference", str(SCORES / "base")]
        sh(sys.executable, "-m", "memaudit", "report", str(SCORES / name), *ref, "--shadows", *shadow_scores,
           "--out", str(REPORTS / f"{name}.json"))


timed("reports", do_reports)
package()

# %% Tidy up: the data is regenerable from the seed, so it isn't kept in the output
shutil.rmtree(CODE / "data", ignore_errors=True)
package()
print("done. Download results.zip from the Output tab.")

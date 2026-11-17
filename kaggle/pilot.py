# %% [markdown]
# # memorization-audit: GPU pilot
#
# Runs the milestone 2 pilot on a Kaggle GPU:
#
# 1. installs the code from the attached dataset and regenerates the clinic data (seed 0) from its seed,
#    checking the files are byte-identical to the ones built locally;
# 2. times 100 training steps of Pythia-160M for full fine-tuning and LoRA, in fp32 and fp16;
# 3. runs the two pilots for 3 epochs each (LoRA first, then full), in the faster precision that trains cleanly;
# 4. writes `results.zip` (logs, timings, environment) after every step, so a session that ends early
#    still leaves results. The trained models stay in `runs/*/final` for the attacks later.
#
# Needs: a GPU accelerator, internet on (to download the model), and the code dataset attached as an input.

# %% Settings
REQUIRED = "memaudit/train.py"  # the code dataset must have this file

# %% include: setup.py
exec((__import__("pathlib").Path(__file__).parent / "setup.py").read_text(encoding="utf-8"))

# %% Pilot settings
TIMING_STEPS = 3 if TEST else 100
PILOT_MAX_STEPS = 3 if TEST else None  # None: the full 3 epochs
PILOTS = ["lora", "full"]
# fp16 on a CPU is about 200x slower than fp32 (it's for GPUs), so the off-Kaggle test skips it;
# the fp16 code path itself is covered by the unit tests
PRECISIONS = ("fp32",) if TEST else ("fp32", "fp16")


def package() -> None:
    """Copy logs and small files into results/ and zip them. Called after every run."""
    for run in sorted(WORKING.glob("runs*/*")):
        dst = RESULTS / run.parent.name / run.name
        dst.mkdir(parents=True, exist_ok=True)
        for f in ("config.json", "log.jsonl", "done.json"):
            if (run / f).exists():
                shutil.copy(run / f, dst / f)
    zip_results()


def config(mode: str, precision: str, name: str) -> pathlib.Path:
    c = json.loads((CODE / "configs" / f"pilot-pythia160m-{mode}.json").read_text(encoding="utf-8"))
    c.update(name=name, precision=precision, data=str(DATA))
    if TEST:
        c.update(eval_records=10)
    path = WORKING / "configs" / f"{name}.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(c, indent=2), encoding="utf-8")
    return path


def train_events(run: pathlib.Path) -> list[dict]:
    rows = [json.loads(l) for l in (run / "log.jsonl").read_text(encoding="utf-8").splitlines()]
    return [r for r in rows if r["event"] == "train"]


package()

# %% Timing: 100 steps each, full and LoRA, fp32 and fp16
timing = {}
for mode in ("lora", "full"):
    for precision in PRECISIONS:
        name = f"timing-{mode}-{precision}"
        t = time.time()
        sh(sys.executable, "-m", "memaudit", "train", str(config(mode, precision, name)),
           "--max-steps", str(TIMING_STEPS), "--runs", str(WORKING / "runs-timing"))
        ev = train_events(WORKING / "runs-timing" / name)
        steady = ev[1:] or ev  # the first window includes CUDA start-up
        timing[name] = {
            "tokens_per_s": round(sum(e["tokens_per_s"] for e in steady) / len(steady), 1),
            "final_loss": ev[-1]["loss"],
            "finite": all(e["loss"] == e["loss"] and abs(e["loss"]) < 1e9 for e in ev),
            "wall_seconds": round(time.time() - t, 1),
        }
        print(name, timing[name], flush=True)
        (RESULTS / "timing.json").write_text(json.dumps(timing, indent=2), encoding="utf-8")
        package()

# fp16 for the pilots only if it trained cleanly and is clearly faster, for both modes
use_fp16 = "fp16" in PRECISIONS and all(
    timing[f"timing-{m}-fp16"]["finite"]
    and timing[f"timing-{m}-fp16"]["tokens_per_s"] > 1.2 * timing[f"timing-{m}-fp32"]["tokens_per_s"]
    for m in ("lora", "full")
)
PRECISION = "fp16" if use_fp16 else "fp32"
notes.append(f"pilots run in {PRECISION}")
print("pilots will run in", PRECISION)

# %% Pilots: 3 epochs each
for mode in PILOTS:
    name = f"kaggle-pilot-pythia160m-{mode}-{PRECISION}"
    args = [sys.executable, "-m", "memaudit", "train", str(config(mode, PRECISION, name)), "--runs", str(WORKING / "runs")]
    if PILOT_MAX_STEPS:
        args += ["--max-steps", str(PILOT_MAX_STEPS)]
    t = time.time()
    sh(*args)
    notes.append(f"{name}: {round((time.time() - t) / 3600, 2)} wall hours")
    run = WORKING / "runs" / name
    if (run / "done.json").exists():
        (run / "ckpt" / "last.pt").unlink(missing_ok=True)  # only needed to resume; the model is in final/
    package()

# %% Tidy up: the data is regenerable from the seed, so it isn't kept in the output
shutil.rmtree(CODE / "data", ignore_errors=True)
shutil.rmtree(WORKING / "runs-timing", ignore_errors=True)
package()
print("done. Download results.zip from the Output tab.")

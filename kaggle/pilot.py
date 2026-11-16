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

# %%
import hashlib
import json
import os
import pathlib
import platform
import shutil
import subprocess
import sys
import time
import zipfile

# NOTEBOOK_TEST=1 runs everything for a few steps on CPU, to test this notebook off Kaggle
TEST = os.environ.get("NOTEBOOK_TEST") == "1"
INPUT = pathlib.Path(os.environ.get("KAGGLE_INPUT", "/kaggle/input"))
WORKING = pathlib.Path(os.environ.get("KAGGLE_WORKING", "/kaggle/working"))

TIMING_STEPS = 3 if TEST else 100
PILOT_MAX_STEPS = 3 if TEST else None  # None: the full 3 epochs
PILOTS = ["lora", "full"]
PEOPLE = 300 if TEST else 10_000
# fp16 on a CPU is about 200x slower than fp32 (it's for GPUs), so the off-Kaggle test skips it;
# the fp16 code path itself is covered by the unit tests
PRECISIONS = ("fp32",) if TEST else ("fp32", "fp16")

# files built locally with `python -m memaudit generate --set clinic --seeds 0 --people 10000`
EXPECTED_SHA256 = {
    "people.jsonl": "ad1881ef0e464d4fc892e1e7c25df82eaa93b52b18bb41a4ee54ff6df399866d",
    "records.jsonl": "bdc09e56a06f35e9e585d5101b5c86b61186628a2814da2b156d1a742201e543",
    "canaries.jsonl": "f5911ca2b66e2090596897436408ed73e8eeafdfb89508c0c0c7cd2c131fbebf",
    "train.jsonl": "37f14af176649b66839e7f50fcaa68cfab9f0abf9e7bc273dae6560854d65f3c",
    "splits.json": "d144b2d713cc5162333af247bbf9aebad1dd987411ab2f2a41332505aa9b27c3",
    "rules.json": "ad257c343e3601b80aa770fc8cc1941a45840a4cf11aa3a84dc57fd441572ada",
}

RESULTS = WORKING / "results"
RESULTS.mkdir(parents=True, exist_ok=True)
notes: list[str] = []


def sh(*cmd: str, cwd=None) -> None:
    """Run a command, streaming its output, and stop the notebook if it fails."""
    print("$", " ".join(cmd), flush=True)
    p = subprocess.Popen(cmd, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in p.stdout:
        print(line, end="", flush=True)
    if p.wait() != 0:
        raise RuntimeError(f"failed with exit code {p.returncode}: {' '.join(cmd)}")


# %% GPU
import torch

if TEST:
    print("NOTEBOOK_TEST: running on", "cuda" if torch.cuda.is_available() else "cpu")
else:
    assert torch.cuda.is_available(), "No GPU. In the notebook's right-hand panel, set Accelerator to GPU T4 x2 or P100."
    print(torch.__version__, torch.cuda.get_device_name(0))

# %% Code: find it in the inputs, copy it somewhere writable, install it
def find_code() -> pathlib.Path | None:
    for p in INPUT.rglob("pyproject.toml"):
        if 'name = "memorization-audit"' in p.read_text(encoding="utf-8"):
            return p.parent
    return None


src = find_code()
if src is None:  # a zip that Kaggle didn't unpack
    for z in INPUT.rglob("*.zip"):
        with zipfile.ZipFile(z) as f:
            f.extractall(WORKING / "code-unzipped")
    INPUT = WORKING / "code-unzipped"
    src = find_code()
assert src is not None, f"Can't find the memorization-audit code under {INPUT}. Attach the code dataset with Add Input."

CODE = WORKING / "memorization-audit"
if CODE.exists():
    shutil.rmtree(CODE)


def skip(folder: str, names: list[str]) -> set[str]:
    """Skip caches everywhere, and local data, runs and venvs only at the top (memaudit/data is code)."""
    top = pathlib.Path(folder) == src
    return {n for n in names if n == "__pycache__" or (top and (n in (".venv", "data") or n.startswith("runs")))}


shutil.copytree(src, CODE, ignore=skip)
os.chdir(CODE)
print("code from", src)
# TensorFlow and JAX aren't used; stop transformers importing them (they print CUDA warnings)
os.environ.update(USE_TF="0", USE_FLAX="0", USE_JAX="0", TF_CPP_MIN_LOG_LEVEL="3")

# Kaggle's own torch stays; only the libraries this project pins get installed.
# (The training commands run from this folder, so they import this copy of the code.)
if not TEST:
    sh(sys.executable, "-m", "pip", "install", "-q", "faker==40.0.0", "transformers==4.56.2", "peft==0.17.1")

env = json.loads(subprocess.check_output([sys.executable, "-c", """
import json, platform, sys, torch, transformers, peft, faker
import memaudit, memaudit.data.build, memaudit.train
print(json.dumps({"code": memaudit.__file__, "python": platform.python_version(), "torch": torch.__version__, "cuda": torch.version.cuda,
  "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
  "transformers": transformers.__version__, "peft": peft.__version__, "faker": faker.VERSION}))
"""], text=True))
print(env)
# the commands must run this copy of the code, not an installed one somewhere else
assert pathlib.Path(env["code"]).resolve().is_relative_to(CODE.resolve()), f"imported memaudit from {env['code']}, not {CODE}"
assert (CODE / "memaudit" / "data" / "build.py").exists(), "memaudit/data was not copied"
(RESULTS / "env.json").write_text(json.dumps(env, indent=2), encoding="utf-8")

# %% Data: regenerate from the seed and compare with the local build
sh(sys.executable, "-m", "memaudit", "generate", "--set", "clinic", "--seeds", "0", "--people", str(PEOPLE))
DATA = CODE / "data" / "clinic" / "seed0"
manifest = json.loads((DATA / "manifest.json").read_text(encoding="utf-8"))
shutil.copy(DATA / "manifest.json", RESULTS / "data-manifest.json")
if not TEST:
    diff = [f for f, h in EXPECTED_SHA256.items() if manifest["sha256"][f] != h]
    if diff:
        notes.append(f"data differs from the local build in: {diff}")
        print("WARNING: the regenerated data is not byte-identical to the local build:", diff)
    else:
        print("data is byte-identical to the local build")


def package() -> None:
    """Copy logs and small files into results/ and zip them. Called after every run."""
    for run in sorted(WORKING.glob("runs*/*")):
        dst = RESULTS / run.parent.name / run.name
        dst.mkdir(parents=True, exist_ok=True)
        for f in ("config.json", "log.jsonl", "done.json"):
            if (run / f).exists():
                shutil.copy(run / f, dst / f)
    (RESULTS / "notes.json").write_text(json.dumps(notes, indent=2), encoding="utf-8")
    with zipfile.ZipFile(WORKING / "results.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(RESULTS.rglob("*")):
            if f.is_file():
                z.write(f, f.relative_to(RESULTS))
    print("wrote", WORKING / "results.zip", flush=True)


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

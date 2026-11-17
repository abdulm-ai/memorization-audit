# %% Settings shared by every notebook
import hashlib
import json
import os
import pathlib
import platform
import shutil
import subprocess
import sys
import threading
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed

# NOTEBOOK_TEST=1 runs everything small on CPU, to test a notebook off Kaggle
TEST = os.environ.get("NOTEBOOK_TEST") == "1"
INPUT = pathlib.Path(os.environ.get("KAGGLE_INPUT", "/kaggle/input"))
WORKING = pathlib.Path(os.environ.get("KAGGLE_WORKING", "/kaggle/working"))
PEOPLE = 300 if TEST else 10_000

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
_print_lock = threading.Lock()


def sh(*cmd: str, cwd=None, gpu: int | None = None, tag: str = "") -> None:
    """Run a command, streaming its output, and stop the notebook if it fails.

    `gpu` pins the command to one GPU (CUDA_VISIBLE_DEVICES), so two commands can run at once on T4 x2.
    """
    env = dict(os.environ)
    if gpu is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    pre = f"[{tag}] " if tag else ""
    with _print_lock:
        print(f"{pre}$", " ".join(cmd), flush=True)
    p = subprocess.Popen(cmd, cwd=cwd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    tail: list[str] = []
    for line in p.stdout:
        tail = (tail + [line])[-25:]
        with _print_lock:
            print(pre + line, end="", flush=True)
    if p.wait() != 0:
        # the command's own last lines, so the error at the end of the log says why
        raise RuntimeError(f"{pre}failed with exit code {p.returncode}: {' '.join(cmd)}\n" + "".join(tail))


def gpus() -> list[int | None]:
    import torch

    n = torch.cuda.device_count()
    return list(range(n)) if n else [None]


def run_parallel(jobs: list[tuple[str, list[str]]]) -> None:
    """Run (tag, command) jobs, one per GPU at a time. Stops at the first failure."""
    free = list(gpus())
    lock = threading.Lock()
    failed = threading.Event()

    def work(job):
        tag, cmd = job
        if failed.is_set():
            return
        with lock:
            g = free.pop()
        try:
            sh(*cmd, gpu=g, tag=f"{tag} gpu{g}" if g is not None else tag)
        except BaseException:
            failed.set()
            raise
        finally:
            with lock:
                free.append(g)

    ex = ThreadPoolExecutor(max_workers=len(free))
    futures = [ex.submit(work, j) for j in jobs]
    try:
        for f in as_completed(futures):
            f.result()
    except BaseException:
        ex.shutdown(wait=True, cancel_futures=True)  # queued jobs never start; running ones finish
        raise
    ex.shutdown(wait=True)


# %% GPU
import torch

if TEST:
    print("NOTEBOOK_TEST: running on", "cuda" if torch.cuda.is_available() else "cpu")
else:
    assert torch.cuda.is_available(), "No GPU. In the notebook's right-hand panel, set Accelerator to GPU T4 x2."
    print(torch.__version__, [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])

# %% Code: find it in the inputs, copy it somewhere writable, install it
def find_code(base: pathlib.Path) -> pathlib.Path | None:
    """The code dataset. A notebook output attached as an input holds an older copy of the code too
    (with a results.zip next to it), so skip those, and require this notebook's own module."""
    found = []
    for p in base.rglob("pyproject.toml"):
        root = p.parent
        if 'name = "memorization-audit"' not in p.read_text(encoding="utf-8"):
            continue
        if not (root / REQUIRED).exists() or (root.parent / "results.zip").exists():
            continue
        found.append(root)
    if len(found) > 1:
        raise RuntimeError(f"more than one copy of the code in the inputs: {found}")
    return found[0] if found else None


src = find_code(INPUT)
if src is None:  # a zip that Kaggle didn't unpack
    for z in INPUT.rglob("*.zip"):
        if z.name != "results.zip":
            with zipfile.ZipFile(z) as f:
                f.extractall(WORKING / "code-unzipped")
    src = find_code(WORKING / "code-unzipped")
assert src is not None, f"Can't find the memorization-audit code (with {REQUIRED}) under {INPUT}. Attach the code dataset."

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

# Kaggle's own torch and scipy stay; only the libraries this project pins get installed.
# (The commands run from this folder, so they import this copy of the code.)
if not TEST:
    sh(sys.executable, "-m", "pip", "install", "-q", "faker==40.0.0", "transformers==4.56.2", "peft==0.17.1")

env = json.loads(subprocess.check_output([sys.executable, "-c", """
import json, platform, sys, torch, transformers, peft, faker, scipy
import memaudit, memaudit.data.build, memaudit.train
print(json.dumps({"code": memaudit.__file__, "python": platform.python_version(), "torch": torch.__version__,
  "cuda": torch.version.cuda, "gpus": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
  "transformers": transformers.__version__, "peft": peft.__version__, "faker": faker.VERSION, "scipy": scipy.__version__}))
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


def zip_results() -> None:
    (RESULTS / "notes.json").write_text(json.dumps(notes, indent=2), encoding="utf-8")
    with zipfile.ZipFile(WORKING / "results.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(RESULTS.rglob("*")):
            if f.is_file():
                z.write(f, f.relative_to(RESULTS))
    print("wrote", WORKING / "results.zip", flush=True)

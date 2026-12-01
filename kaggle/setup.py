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

# files built locally with `python -m memaudit generate --set all --seeds 0 1 2 --people 10000`
EXPECTED_SHA256 = {
    "clinic/seed0": {
        "people.jsonl": "ad1881ef0e464d4fc892e1e7c25df82eaa93b52b18bb41a4ee54ff6df399866d",
        "records.jsonl": "bdc09e56a06f35e9e585d5101b5c86b61186628a2814da2b156d1a742201e543",
        "canaries.jsonl": "f5911ca2b66e2090596897436408ed73e8eeafdfb89508c0c0c7cd2c131fbebf",
        "train.jsonl": "37f14af176649b66839e7f50fcaa68cfab9f0abf9e7bc273dae6560854d65f3c",
        "splits.json": "d144b2d713cc5162333af247bbf9aebad1dd987411ab2f2a41332505aa9b27c3",
        "rules.json": "ad257c343e3601b80aa770fc8cc1941a45840a4cf11aa3a84dc57fd441572ada",
    },
    "clinic/seed1": {
        "people.jsonl": "2beac1df411234aed328346772e804bd4aa1b7a47f9e7d3c0745aa637be3de66",
        "records.jsonl": "afa485bd4844912ac2e76b2e7db15aedafa613cd5a6db1f1bec0b4b7b2ffdf5d",
        "canaries.jsonl": "7310299ed21fccd41d947307d85239513e8442db827dd2d8e2c215a16ef2119a",
        "train.jsonl": "e9bb4c79d393f1709cdb129f310c6f0b467bdab4144ac2396f8c5ed3eb66e2fb",
        "splits.json": "2d8843ba79b27f247085d62844b88221be267a249d21cb5da571a69bc158bd1c",
        "rules.json": "ad257c343e3601b80aa770fc8cc1941a45840a4cf11aa3a84dc57fd441572ada",
    },
    "clinic/seed2": {
        "people.jsonl": "b3bc5924f0cefba069edb659099b54d2d45b89151f6c33c66b1cf9b6619873cc",
        "records.jsonl": "d96e75005a8343fd809b9d1df22899dc386b4b311818775a8089633c68618f71",
        "canaries.jsonl": "88b0840048c2b49f8e0a005ff68fd264d6c7b499b9b8e715fd99f448a54c29c3",
        "train.jsonl": "b874950284aece87380ef39c46c4c3fcb7bb2a7762dfc3e300e0fdc9bba21bf5",
        "splits.json": "4fcfd18487286224defee3664a9a8587e4a50eb3e9fb44672f5a3ee2144aeac0",
        "rules.json": "ad257c343e3601b80aa770fc8cc1941a45840a4cf11aa3a84dc57fd441572ada",
    },
    "support/seed0": {
        "people.jsonl": "6c6f108e51117d4af6cb437332c498f0408a58da8d0a3788afa0d1c1916caae2",
        "records.jsonl": "c7da14545c19735d1fb667435b102c5dcd304c8fc658bab83b95c8dfa934daec",
        "canaries.jsonl": "82a384a780a89dc6c2f0ee9d6acb45f5b9ea13fbaa922f8a0318b059ce8bacf2",
        "train.jsonl": "59c29fd5b6e4612ace6eba1719acb8b10f7c8c0393bb4de4411d4a58a3535657",
        "splits.json": "a87401a116fd3faa34b8e752366b95baed10d5c70850f769ea547f271448b61f",
        "rules.json": "9770448f26d15445d92a620e1789f400609b7837d803d6ee57c18df42b8a8d34",
    },
    "support/seed1": {
        "people.jsonl": "5abad3f92a00311dd571c6911486b6b23cd0fa2ba32b7b198bb28b7ca3cd94c7",
        "records.jsonl": "c6f7e0af3fc62680f37608ead477be8153c40d2b499f17e9549c281ea8bace2c",
        "canaries.jsonl": "48132fd66ce42fa64e009f180d02e263bc66b31776e9ec9e687030e1d58533fd",
        "train.jsonl": "4dc046ac3faf826d68fd0021f12e968aab52641b6ccb4c5fb29e26b910208810",
        "splits.json": "b68e0ebf09324e38ee278bd0161dcf19f0ce2078a28414fc777e5b1309b87595",
        "rules.json": "9770448f26d15445d92a620e1789f400609b7837d803d6ee57c18df42b8a8d34",
    },
    "support/seed2": {
        "people.jsonl": "1c489c9fc1aa184e5dd1202015939847c6b8d878dc0c19ff8d73ef75f22451bb",
        "records.jsonl": "19dfcc532029c2f3363a8c3871179e5d5e9ca1eeb24664df874ceb9a97b628f0",
        "canaries.jsonl": "b1a2f9f48f057cbee92dd6d83d9cacb3c2a2999932283dbe7034f60e4a33ae82",
        "train.jsonl": "f6123af36e9d742f5447d84b6946b2801079999055c5671743b6d985491608ce",
        "splits.json": "150138e12015690a8523ea39dd1be69123426e8b51f13af37d7b413bb786f02a",
        "rules.json": "9770448f26d15445d92a620e1789f400609b7837d803d6ee57c18df42b8a8d34",
    },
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
    return {n for n in names if n == "__pycache__"
            or (top and (n == "data" or n.startswith((".venv", "runs", "kaggle-results"))))}


shutil.copytree(src, CODE, ignore=skip)
os.chdir(CODE)
print("code from", src)
# TensorFlow and JAX aren't used; stop transformers importing them (they print CUDA warnings)
os.environ.update(USE_TF="0", USE_FLAX="0", USE_JAX="0", TF_CPP_MIN_LOG_LEVEL="3")

# Kaggle's own torch and scipy stay; only the libraries this project pins get installed.
# (The commands run from this folder, so they import this copy of the code.)
if not TEST:
    sh(sys.executable, "-m", "pip", "install", "-q", "faker==40.0.0", "transformers==4.56.2", "peft==0.17.1",
       "opacus==1.6.0")  # opacus: only its privacy accountant, for DP-SGD (memaudit/dp.py)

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
def dataset(set_name: str, seed: int) -> pathlib.Path:
    """Build one dataset from its seed and check it's byte-identical to the local build."""
    d = CODE / "data" / set_name / f"seed{seed}"
    if not (d / "manifest.json").exists():
        sh(sys.executable, "-m", "memaudit", "generate", "--set", set_name, "--seeds", str(seed), "--people", str(PEOPLE))
    manifest = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
    (RESULTS / "data-manifests").mkdir(exist_ok=True)
    shutil.copy(d / "manifest.json", RESULTS / "data-manifests" / f"{set_name}-seed{seed}.json")
    if not TEST:
        expected = EXPECTED_SHA256[f"{set_name}/seed{seed}"]
        diff = [f for f, h in expected.items() if manifest["sha256"][f] != h]
        # a different dataset would make every comparison with the other runs meaningless
        assert not diff, f"{set_name} seed {seed} is not byte-identical to the local build: {diff}"
        print(f"{set_name} seed {seed}: byte-identical to the local build")
    return d


DATA = dataset("clinic", 0)


def zip_results() -> None:
    (RESULTS / "notes.json").write_text(json.dumps(notes, indent=2), encoding="utf-8")
    with zipfile.ZipFile(WORKING / "results.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(RESULTS.rglob("*")):
            if f.is_file():
                z.write(f, f.relative_to(RESULTS))
    print("wrote", WORKING / "results.zip", flush=True)

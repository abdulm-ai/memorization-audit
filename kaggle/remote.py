"""Run the grid notebook on Kaggle from this machine, with Kaggle's own CLI (`pip install kaggle`, then
`kaggle auth login` once). The same steps as the web page, one command each:

    python kaggle/remote.py upload             # the committed code as a new version of the code dataset
    python kaggle/remote.py run 10             # part 10 on GPU T4 x2, internet on, the code dataset attached
    python kaggle/remote.py status             # queued, running, complete or error
    python kaggle/remote.py fetch 10 DEST      # results.zip and the log into DEST/part10/
    python kaggle/remote.py wait 10 DEST       # status every 10 minutes until it ends, then fetch

The dataset and notebook are `<owner>/memaudit-code` and `<owner>/memaudit-grid`; the owner is the signed-in
account unless --owner or KAGGLE_OWNER says otherwise. Each run is a new version of the notebook, so run one
part at a time.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATASET, NOTEBOOK = "memaudit-code", "memaudit-grid"
ACCELERATOR = "NvidiaTeslaT4"  # GPU T4 x2 (the CLI's own name for it)
KAGGLE = os.environ.get("KAGGLE_CLI") or shutil.which("kaggle") or str(ROOT / ".venv-kaggle" / "Scripts" / "kaggle.exe")


# What the CLI says when its OAuth access token has lapsed. Its own refresh counts a token as expired only
# 30 minutes after it expires (kagglesdk KaggleCredentials.access_token_has_expired), so for that half hour
# every call fails like this, and then works again once the refresh happens.
AUTH_GAP = ("Authentication required", "Permission 'kernels.get' was denied", "Unauthenticated", "401")
AUTH_WAIT_MINUTES = 45


def kaggle(*args: str, capture: bool = True) -> str:
    deadline = time.time() + AUTH_WAIT_MINUTES * 60
    while True:
        p = subprocess.run([KAGGLE, *args], capture_output=capture, text=True, encoding="utf-8", errors="replace")
        out = (p.stdout or "") + (p.stderr or "")
        if p.returncode == 0 and not any(s in out for s in AUTH_GAP[:2]):
            return out
        if any(s in out for s in AUTH_GAP) and time.time() < deadline:
            print(time.strftime("%H:%M"), "signed-in token lapsed, retrying in 5 minutes", flush=True)
            time.sleep(300)
            continue
        raise SystemExit(f"kaggle {' '.join(args)} failed ({p.returncode}):\n{out.strip()}")


def git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()


def owner(arg: str | None) -> str:
    if arg or os.environ.get("KAGGLE_OWNER"):
        return arg or os.environ["KAGGLE_OWNER"]
    m = re.search(r"^\s*-?\s*username:\s*(\S+)", kaggle("config", "view"), re.M)
    if not m or m.group(1) == "None":
        raise SystemExit("not signed in: run `kaggle auth login` (or pass --owner)")
    return m.group(1)


def upload(o: str) -> None:
    """A new version of the code dataset, from HEAD. Refuses uncommitted changes, so a version is a commit."""
    if git("status", "--porcelain", "--untracked-files=no"):
        raise SystemExit("commit first: the upload is `git archive HEAD`")
    head = git("log", "-1", "--format=%h %s")
    with tempfile.TemporaryDirectory() as t:
        subprocess.run(["git", "archive", "--format=zip", "-o", str(Path(t) / "memaudit-code.zip"), "HEAD"],
                       cwd=ROOT, check=True)
        (Path(t) / "dataset-metadata.json").write_text(json.dumps({"id": f"{o}/{DATASET}"}), encoding="utf-8")
        print(kaggle("datasets", "version", "-p", t, "-m", head[:200], "--dir-mode", "skip").strip())
    for _ in range(60):  # the new version has to be ready before a run can attach it
        s = kaggle("datasets", "status", f"{o}/{DATASET}").strip().lower()
        if "ready" in s:
            print(f"{o}/{DATASET}: ready at {head}")
            return
        if "error" in s:
            raise SystemExit(f"{o}/{DATASET}: {s}")
        time.sleep(10)
    raise SystemExit(f"{o}/{DATASET}: not ready after 10 minutes ({s})")


def notebook_for(part: int) -> str:
    """kaggle/grid.ipynb with PART set (the only change, as on the web page)."""
    nb = (ROOT / "kaggle" / "grid.ipynb").read_text(encoding="utf-8")
    new, n = re.subn(r"PART = \d+", f"PART = {part}", nb, count=1)
    if n != 1:
        raise SystemExit("kaggle/grid.ipynb has no `PART = ` line")
    return new


def run(o: str, part: int) -> None:
    sys.path.insert(0, str(ROOT))
    from memaudit import grid  # noqa: E402
    if part not in grid.PARTS:
        raise SystemExit(f"no part {part}: the grid has {min(grid.PARTS)} to {max(grid.PARTS)}")
    with tempfile.TemporaryDirectory() as t:
        kaggle("kernels", "pull", f"{o}/{NOTEBOOK}", "-p", t, "-m")  # keeps the notebook's own title and settings
        meta_path = Path(t) / "kernel-metadata.json"
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        code = meta.get("code_file") or f"{NOTEBOOK}.ipynb"
        for f in Path(t).iterdir():
            if f.name != meta_path.name:
                f.unlink()
        (Path(t) / code).write_text(notebook_for(part), encoding="utf-8")
        meta.update(code_file=code, kernel_type="notebook", language="python", enable_gpu=True,
                    enable_internet=True, dataset_sources=[f"{o}/{DATASET}"], competition_sources=[],
                    kernel_sources=[], model_sources=[])
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        out = kaggle("kernels", "push", "-p", t, "--accelerator", ACCELERATOR).strip()
        if "push error" in out.lower():  # a refused push (the weekly GPU quota, say) still exits 0
            raise SystemExit(f"part {part} not started: {out}")
        print(out)
    print(f"part {part}: started, about {grid.part_minutes(part) / 60:.1f} hours guessed")


def status(o: str) -> str:
    s = kaggle("kernels", "status", f"{o}/{NOTEBOOK}").strip()
    m = re.search(r'status "?([A-Za-z_.]+)"?', s)
    return (m.group(1) if m else s).split(".")[-1].lower()


def part_in(results: Path) -> int | None:
    """The part a results.zip says it is (the notebook writes "part N" first in notes.json)."""
    with zipfile.ZipFile(results) as z:
        notes = json.loads(z.read("notes.json")) if "notes.json" in z.namelist() else []
    m = next((m for n in notes if (m := re.fullmatch(r"part (\d+)", str(n)))), None)
    return int(m.group(1)) if m else None


def fetch(o: str, part: int, dest: Path) -> Path:
    """results.zip and the run's log into a new folder DEST/part<N>/ (left unpacked: it's downloaded data).
    Kaggle serves the last finished version's output, so the zip has to say it's this part's."""
    out = Path(dest) / f"part{part}"
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} already has files: pick another DEST")
    out.mkdir(parents=True, exist_ok=True)
    kaggle("kernels", "output", f"{o}/{NOTEBOOK}", "-p", str(out), "-o", "--file-pattern", r"^(results\.zip|.*\.log)$")
    zipped = out / "results.zip"
    if zipped.exists() and (got := part_in(zipped)) != part:
        zipped.rename(out / "results-wrong-part.zip")
        raise SystemExit(f"{out}: the results are part {got}'s, not part {part}'s (did the run start?)")
    print("\n".join(f"{p.name}  {p.stat().st_size:,} bytes" for p in sorted(out.iterdir())))
    return out


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--owner", help="Kaggle username (default: the signed-in account)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("upload")
    r = sub.add_parser("run")
    r.add_argument("part", type=int)
    sub.add_parser("status")
    for name in ("fetch", "wait"):
        f = sub.add_parser(name)
        f.add_argument("part", type=int)
        f.add_argument("dest", type=Path)
    a = ap.parse_args(argv)
    o = owner(a.owner)
    if a.cmd == "upload":
        upload(o)
    elif a.cmd == "run":
        run(o, a.part)
    elif a.cmd == "status":
        print(status(o))
    elif a.cmd == "fetch":
        fetch(o, a.part, a.dest)
    else:
        while (s := status(o)) in ("queued", "running", "new_script"):
            print(time.strftime("%H:%M"), s, flush=True)
            time.sleep(600)
        print(time.strftime("%H:%M"), s, flush=True)
        fetch(o, a.part, a.dest)
        if s != "complete":
            raise SystemExit(f"part {a.part} ended as {s}: read its log")


if __name__ == "__main__":
    main()

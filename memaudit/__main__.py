"""Command line.

    python -m memaudit generate --set clinic --seeds 0
    python -m memaudit generate --set all --seeds 0 1 2 --people 10000
    python -m memaudit check data/clinic/seed0
    python -m memaudit train configs/pilot-full.json [--max-steps 200]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from .data.build import SETS, Config, build
from .data.check import check


def _report(d: Path) -> int:
    t = time.perf_counter()
    problems = check(d)
    took = time.perf_counter() - t
    if problems:
        print(f"{d}: {len(problems)} problems (checked in {took:.1f}s)")
        for p in problems[:20]:
            print(f"  {p}")
        return 1
    print(f"{d}: all checks passed ({took:.1f}s)")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="memaudit")
    sub = ap.add_subparsers(dest="cmd", required=True)

    g = sub.add_parser("generate", help="build synthetic datasets, then check them")
    g.add_argument("--set", choices=[*SETS, "all"], default="all")
    g.add_argument("--seeds", type=int, nargs="+", default=[0])
    g.add_argument("--people", type=int, default=Config.people)
    g.add_argument("--out", type=Path, default=Path("data"))
    g.add_argument("--no-check", action="store_true")

    c = sub.add_parser("check", help="check a built dataset")
    c.add_argument("dirs", type=Path, nargs="+")

    t = sub.add_parser("train", help="fine-tune from a JSON config (resumes if the run exists)")
    t.add_argument("config", type=Path)
    t.add_argument("--max-steps", type=int, help="stop after this many steps in total; resumable")
    t.add_argument("--threads", type=int)
    t.add_argument("--runs", type=Path, default=Path("runs"))

    a = ap.parse_args(argv)
    if a.cmd == "train":
        from .train import TrainConfig, train

        cfg = TrainConfig.load(a.config)
        if a.max_steps:
            cfg.max_steps = a.max_steps
        if a.threads:
            cfg.threads = a.threads
        train(cfg, a.runs)
        return 0
    rc = 0
    if a.cmd == "generate":
        for set_name in SETS if a.set == "all" else [a.set]:
            for seed in a.seeds:
                t = time.perf_counter()
                d = build(Config(set_name=set_name, seed=seed, people=a.people), a.out)
                counts = json.loads((d / "manifest.json").read_text(encoding="utf-8"))["counts"]
                print(f"{d}: built in {time.perf_counter() - t:.1f}s  {counts}")
                if not a.no_check:
                    rc |= _report(d)
    else:
        for d in a.dirs:
            rc |= _report(d)
    return rc


if __name__ == "__main__":
    sys.exit(main())

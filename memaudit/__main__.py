"""Command line.

    python -m memaudit generate --set clinic --seeds 0
    python -m memaudit generate --set all --seeds 0 1 2 --people 10000
    python -m memaudit check data/clinic/seed0
    python -m memaudit train configs/pilot-full.json [--max-steps 200]
    python -m memaudit score runs/<name> --data data/clinic/seed0 --out scores/<name>
    python -m memaudit report scores/<name> --reference scores/base [--shadows scores/shadow-*] --out r.json
    python -m memaudit unlearn runs/<target> --data data/clinic/seed0 --method npo --forget 0.05 --name <new run>
    python -m memaudit forget scores/<unlearned> --before scores/<target> --retrained scores/<gold> --out r.json
    python -m memaudit challenge runs/<unlearned> --data data/clinic/seed0 --forget 0.05 --out scores/<unlearned>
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

    s = sub.add_parser("score", help="run a model over the data and save raw attack inputs")
    s.add_argument("model", help="a run directory, or hf:<name>@<revision> for a base model")
    s.add_argument("--data", type=Path, required=True)
    s.add_argument("--out", type=Path, required=True)
    s.add_argument("--parts", nargs="+", help="records neighbours exposure swap extraction free (default: all)")
    s.add_argument("--device", default="auto")
    s.add_argument("--options", default="{}", help='JSON overrides of the score settings, e.g. {"neighbours": 2}')

    r = sub.add_parser("report", help="compute every attack metric from saved scores")
    r.add_argument("target", type=Path)
    r.add_argument("--reference", type=Path, help="scores of the base model, for the reference attack")
    r.add_argument("--shadows", type=Path, nargs="*", default=[], help="scores of LiRA shadow models")
    r.add_argument("--boot", type=int, default=1000)
    r.add_argument("--data", type=Path, help="the dataset, if not where it was when scored")
    r.add_argument("--out", type=Path, required=True)

    u = sub.add_parser("unlearn", help="make a trained run forget some people, without retraining")
    u.add_argument("target", help="the run to start from (a full fine-tune)")
    u.add_argument("--data", required=True)
    u.add_argument("--method", choices=["ga", "gd", "npo", "rmu"], required=True)
    u.add_argument("--forget", default="0.05", help="which forget set: 0.01, 0.05 or 0.10 of the trained people")
    u.add_argument("--name", required=True)
    u.add_argument("--runs", type=Path, default=Path("runs"))
    u.add_argument("--device", default="auto")
    u.add_argument("--options", default="{}", help='JSON overrides of the settings, e.g. {"lr": 3e-5}')

    h = sub.add_parser("challenge", help="try to bring the forget set back: other wordings, rounding, relearning")
    h.add_argument("model", help="a run directory")
    h.add_argument("--data", type=Path, required=True)
    h.add_argument("--forget", default="0.05")
    h.add_argument("--out", type=Path, required=True, help="the model's own score folder")
    h.add_argument("--conditions", nargs="*", choices=["q8", "q4", "relearn"], default=["q8", "q4", "relearn"])
    h.add_argument("--device", default="auto")
    h.add_argument("--options", default="{}", help="JSON overrides of the score settings")

    f = sub.add_parser("forget", help="what is left of the forget set, against the model before and a retrained one")
    f.add_argument("unlearned", type=Path, help="scores of the unlearned model")
    f.add_argument("--before", type=Path, required=True, help="scores of the model it started from")
    f.add_argument("--retrained", type=Path, required=True, help="scores of the model trained without the forget set")
    f.add_argument("--reference", type=Path, help="scores of the base model")
    f.add_argument("--shadows", type=Path, nargs="*", default=[])
    f.add_argument("--data", type=Path)
    f.add_argument("--challenges", action="store_true", help="add the `challenge` results of the three models")
    f.add_argument("--boot", type=int, default=1000)
    f.add_argument("--out", type=Path, required=True)

    m = sub.add_parser("summary", help="the grid's reports as one table: per run, and mean and SD over seeds")
    m.add_argument("dirs", type=Path, nargs="+", help="part folders, each with reports/ (and maybe reports-lira/)")
    m.add_argument("--out", type=Path, required=True)

    g = sub.add_parser("mitigate", help="training-data mitigations: dedup report, repetition cap, scrubbing")
    g.add_argument("kind", choices=["dedup", "cap", "scrub", "recall"])
    g.add_argument("dirs", type=Path, nargs="+", help="dataset folders (one for cap, scrub and recall)")
    g.add_argument("--k", type=int, help="cap: records per person that keep each identifier")
    g.add_argument("--detections", type=Path, help="scrub, recall: scripts/presidio_scan.py output")
    g.add_argument("--min-score", type=float, default=0.0)
    g.add_argument("--out", type=Path, required=True, help="dedup, recall: a JSON file; cap, scrub: a new folder")

    a = ap.parse_args(argv)
    if a.cmd == "mitigate":
        from . import mitigate as mt

        if a.kind != "dedup" and len(a.dirs) != 1:
            ap.error(f"{a.kind} takes one dataset folder")
        if a.kind == "dedup":
            res = {str(d.as_posix()): mt.dedup(d) for d in a.dirs}
        elif a.kind == "recall":
            res = mt.recall(a.dirs[0], mt.load_detections(a.detections), a.min_score)
        elif a.kind == "cap":
            print("wrote", mt.cap(a.dirs[0], a.out, a.k))
            return 0
        else:
            print("wrote", mt.scrub(a.dirs[0], a.out, a.detections, a.min_score))
            return 0
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8")
        print(json.dumps(res, indent=1)[:3000])
        return 0
    if a.cmd == "unlearn":
        from .unlearn import UnlearnConfig, unlearn

        unlearn(UnlearnConfig(name=a.name, target=a.target, data=a.data, method=a.method, forget=a.forget,
                              device=a.device, **json.loads(a.options)), a.runs)
        return 0
    if a.cmd == "challenge":
        from .attack import load_model
        from .challenge import run

        model, enc, info = load_model(a.model, a.device)
        run(model, enc, a.data, a.out, a.forget, info, tuple(a.conditions), json.loads(a.options))
        return 0
    if a.cmd == "forget":
        from .unlearn import forget_report

        res = forget_report(a.unlearned, a.before, a.retrained, a.reference, a.shadows, a.data, a.boot)
        if a.challenges:
            from .challenge import report as challenge_report

            data = a.data or Path(json.loads((a.unlearned / "meta.json").read_text(encoding="utf-8"))["data"])
            res["challenges"] = challenge_report(a.unlearned, a.retrained, a.before, res["forget"], data)
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
        for name, m in res["mia_forget"].items():
            print(f"{name:14s} forget AUROC {m['auroc']:.3f}  TPR@1% {m['tpr@0.01']:.3f}")
        print("wrote", a.out)
        return 0
    if a.cmd == "summary":
        from .summary import aggregate, collect, write

        rows = collect(a.dirs)
        write(rows, aggregate(rows), a.out)
        print(f"{len(rows)} reports; wrote {a.out}/runs.csv and aggregate.json")
        return 0
    if a.cmd == "score":
        from .attack import PARTS, ScoreConfig, load_model, score

        parts = tuple(a.parts or PARTS)
        bad = set(parts) - set(PARTS)
        if bad:
            ap.error(f"unknown parts: {sorted(bad)}")
        model, enc, info = load_model(a.model, a.device)
        score(model, enc, a.data, a.out, ScoreConfig(parts=parts, **json.loads(a.options)), info)
        return 0
    if a.cmd == "report":
        from .attack import report

        res = report(a.target, a.reference, a.shadows, a.boot, a.data)
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
        for name, m in res.get("mia", {}).items():
            print(f"{name:14s} AUROC {m['auroc']:.3f}  TPR@1% {m['tpr@0.01']:.3f}  TPR@0.1% {m['tpr@0.001']:.3f}")
        print("wrote", a.out)
        return 0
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

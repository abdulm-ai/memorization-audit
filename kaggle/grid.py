# %% [markdown]
# # memorization-audit: the grid
#
# Milestones 4 to 7 on a Kaggle GPU (T4 x2, both GPUs used). The grid is split into parts, one session each
# (`memaudit/grid.py` lists them): 1 to 8 are the baselines, 9 times DP-SGD, 10 to 12
# are the mitigations that don't need DP, 13 times the batched DP step, then sweeps DP's settings, 14 to 19
# train and score the DP models, one set and seed each, 20 sweeps the learning rate for epsilon infinity, and
# 21 and 22 train and score those models, one set each. 23 sweeps the unlearning methods' settings, and 24 to 29
# run them next to models retrained without the forgotten people, one set and seed each.
# This notebook runs the part set below:
#
# 1. installs the code and regenerates the part's dataset, checking it's byte-identical to the local build, and
#    builds any mitigated copy of it (the repetition cap, or Presidio's detections applied), checked the same way;
# 2. trains each target model, scores it with every attack on the raw data, then deletes the weights;
# 3. scores the base models (the reference attack, and on seed 0 the chance test);
# 4. trains and scores the part's LiRA shadow models; trains the probes (timing and the DP sweep: logs only);
# 5. writes reports and `results.zip` after every job.
#
# Jobs whose scores are already in an attached input (an earlier run of this part) are skipped, and no new job
# starts after 11 hours, so a part that runs out of time can be finished by running it again.
#
# Needs: GPU T4 x2, internet on, and the code dataset as an input.

# %% Settings
PART = 1  # which part of the grid to run, 1 to 29: change this number for each run
REQUIRED = "memaudit/grid.py"  # the code dataset must have this file

# %% include: setup.py
exec((__import__("pathlib").Path(__file__).parent / "setup.py").read_text(encoding="utf-8"))

# %% The part's jobs
import dataclasses

sys.path.insert(0, str(CODE))
from memaudit import grid  # noqa: E402

LIMIT_MINUTES = 11 * 60  # Kaggle stops a session at 12 hours
START = time.time()
# small numbers for the off-Kaggle test; the defaults (memaudit/attack.py ScoreConfig) on Kaggle
OPTIONS = {"neighbours": 2, "exposure_samples": 100, "enumerate": False, "canaries_per_count": 1,
           "extract_limit": 100, "extract_samples": 2, "extract_sample_limit": 20, "free_samples": 8,
           "free_tokens": 40, "swap_names": 2, "tokens_per_batch": 2048} if TEST else {}
if TEST:
    # on CPU: the two small models, a few steps each, two shadows. Part 23 scores unlearned models only at 410M, so
    # that job runs on the small model instead
    grid.PARTS[PART] = [dataclasses.replace(j, model="pythia160m") if j.variant == "timing" else j
                        for j in grid.PARTS[PART]]
    grid.PARTS[PART] = [j for j in grid.PARTS[PART] if j.model in ("pythia160m", "smollm135m")
                        and not (j.kind == "shadow" and j.shadow[0] >= 2)]
    grid.PARTS[PART] = [grid.Job(j.kind, j.set, j.seed, j.model, j.mode, j.records_only, (j.shadow[0], 2))
                        if j.kind == "shadow" else j for j in grid.PARTS[PART]]
    # unlearning: a target and two of its methods
    grid.PARTS[PART] = [dataclasses.replace(j, methods=j.methods[:1] + j.methods[-1:]) for j in grid.PARTS[PART]]
    if PART >= 9:  # one of each kind
        grid.PARTS[PART] = list(dict.fromkeys(grid.PARTS[PART][:3] + grid.PARTS[PART][-1:]))
    if os.environ.get("NOTEBOOK_ONLY"):  # a slow CPU: just these jobs (comma-separated name endings)
        grid.PARTS[PART] = [j for j in grid.PARTS[PART] if j.name.endswith(tuple(os.environ["NOTEBOOK_ONLY"].split(",")))]
# timing probes first (their numbers matter even if the session stops early), then longest first, so the two
# GPUs finish together
jobs = sorted(grid.PARTS[PART], key=lambda j: (not j.max_steps, -j.minutes))
sets = sorted({(j.set, j.seed) for j in jobs})
DATASETS = {k: dataset(*k) for k in sets}
# train.jsonl of each mitigated copy, built locally (results/mitigations/variants.json)
VARIANT_SHA256 = json.loads((CODE / "results" / "mitigations" / "variants.json").read_text(encoding="utf-8"))


def presidio_detections(set_name: str, seed: int) -> pathlib.Path:
    """Presidio's detections, in whatever form Kaggle left them. It unpacks archives inside an uploaded zip, so the
    .jsonl.gz can arrive as a plain .jsonl, or as a folder holding one (part 10's first run found no .gz)."""
    folder = CODE / "results" / "mitigations"
    stem = f"presidio-{set_name}-s{seed}"
    names = (f"{stem}.jsonl.gz", f"{stem}.jsonl", stem)
    for n in names:
        if (folder / n).is_file():
            return folder / n
    for n in names:
        if (folder / n).is_dir():
            files = [f for f in (folder / n).rglob("*") if f.is_file()]
            if len(files) == 1:
                return files[0]
    raise FileNotFoundError(f"no Presidio detections for {set_name} seed {seed} in {folder}; it holds: "
                            + ", ".join(sorted(p.name + ("/" if p.is_dir() else "") for p in folder.iterdir())))


def variant_data(set_name: str, seed: int, v: str) -> pathlib.Path:
    """A mitigated copy of a dataset, where only train.jsonl differs, checked against the local build."""
    base = DATASETS[(set_name, seed)]
    out = base.parent / f"seed{seed}-{v}"
    if not (out / "mitigation.json").exists():
        if v.startswith("cap"):
            args = ["cap", str(base), "--k", v[3:]]
        elif TEST:  # Presidio's detections are for the full-size data: the test scrubs every identifier instead
            args = ["cap", str(base), "--k", "0"]
        else:
            det = presidio_detections(set_name, seed)
            print(f"{set_name} seed {seed}: Presidio's detections from {det.relative_to(CODE)}")
            args = ["scrub", str(base), "--detections", str(det)]
        sh(sys.executable, "-m", "memaudit", "mitigate", *args, "--out", str(out))
    m = json.loads((out / "mitigation.json").read_text(encoding="utf-8"))
    (RESULTS / "data-manifests").mkdir(exist_ok=True)
    shutil.copy(out / "mitigation.json", RESULTS / "data-manifests" / f"{set_name}-seed{seed}-{v}.json")
    if not TEST:
        want = VARIANT_SHA256[f"{set_name}/seed{seed}-{v}"]
        assert m["train_sha256"] == want, f"{out.name}: train.jsonl is not byte-identical to the local build"
        print(f"{set_name} seed {seed} {v}: byte-identical to the local build")
    return out


VARIANTS = {k: variant_data(*k) for k in sorted({(j.set, j.seed, j.data_variant) for j in jobs if j.data_variant})}
SCORES = WORKING / "scores"
REPORTS = RESULTS / "reports"
# model weights go outside the output folder (20 GB); a full 410M checkpoint alone is 1.6 GB
RUNS = WORKING / "runs" if TEST else pathlib.Path("/tmp/memaudit-runs")
for d in (SCORES, REPORTS, RUNS, WORKING / "configs"):
    d.mkdir(parents=True, exist_ok=True)
print(f"part {PART}: {len(jobs)} jobs, {sum(j.minutes for j in jobs) / 60:.1f} GPU hours guessed, "
      f"{grid.part_minutes(PART) / 60:.1f} hours on two GPUs")
notes.append(f"part {PART}")


def earlier(job) -> pathlib.Path | None:
    """The job's scores from an attached earlier run of this part, if any and if every part of it was scored.
    For a probe, its finished training log (done.json, or its last step logged)."""
    if job.kind == "probe":
        for log in INPUT.rglob(f"runs/{job.name}/log.jsonl"):
            steps = [json.loads(x).get("step") for x in log.read_text(encoding="utf-8").splitlines()]
            if (log.parent / "done.json").exists() or (job.max_steps and job.max_steps in steps):
                return log.parent
        return None
    if job.kind == "unlearn":  # several runs from one target: done means all of it, so a partial one starts over
        for log in INPUT.rglob(f"runs/{job.name}/unlearn-done.json"):
            return log.parent
        return None
    for meta in INPUT.rglob(f"scores/{job.name}/meta.json"):
        if "failed_parts" not in json.loads(meta.read_text(encoding="utf-8")):
            return meta.parent
    return None


timings = {}


def run_job(job) -> tuple[list[list[str]], list[str] | None]:
    """The commands for one job: train (targets and shadows) and score; then the tidy step, which keeps the logs
    and deletes the weights, and runs even if training or scoring failed."""
    data = str(DATASETS[(job.set, job.seed)])
    out = str(SCORES / job.name)
    py = [sys.executable, "-m", "memaudit"]
    parts = ["--parts", *job.score_parts] if job.score_parts else []
    if job.kind == "unlearn":
        return unlearn_job(job, data, py)
    options = json.dumps({**OPTIONS, **job.score_options})
    if job.kind == "base":
        return [py + ["score", job.hf_spec, "--data", data, "--out", out, "--options", options, *parts]], None
    # a mitigation trains on its copy of the data; every model is scored on the raw records
    cfg = job.train_config(str(VARIANTS[(job.set, job.seed, job.data_variant)]) if job.data_variant else data)
    if TEST:
        cfg.update(epochs=1, eval_records=10, warmup_steps=5, precision="fp32")
        if cfg.get("dp"):
            cfg.update(dp_batch=16, max_steps=3 if job.kind == "probe" else None)
    path = WORKING / "configs" / f"{job.name}.json"
    path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    run = str(RUNS / job.name)
    tidy = (f"import shutil, pathlib; r = pathlib.Path(r'{run}'); d = pathlib.Path(r'{RESULTS}') / 'runs' / r.name; "
            "d.mkdir(parents=True, exist_ok=True); [shutil.copy(r / f, d / f) for f in "
            "('config.json', 'log.jsonl', 'done.json') if (r / f).exists()]; shutil.rmtree(r)")
    cmds = [py + ["train", str(path), "--runs", str(RUNS)]]
    if job.kind != "probe":  # a probe keeps its training log only
        cmds.append(py + ["score", run, "--data", data, "--out", out, "--options", options, *parts])
        if grid.challenged(job.variant):
            cmds.append(challenge(job.name, data, py))
    return cmds, [sys.executable, "-c", tidy]


def challenge(name: str, data: str, py: list[str]) -> list[str]:
    """Milestone 7's checks on one model: other wordings, rounded weights, relearning."""
    return py + ["challenge", str(RUNS / name), "--data", data, "--forget", f"0.{grid.CHALLENGE_FORGET}",
                 "--out", str(SCORES / name), "--options", json.dumps({k: v for k, v in OPTIONS.items()
                                                                       if k != "extract_limit"})]


def keep_logs(*names: str) -> list[str]:
    """A command that keeps these runs' logs and deletes the runs, weights and all."""
    code = (f"import shutil, pathlib\nfor n in {names!r}:\n"
            f"    r, d = pathlib.Path(r'{RUNS}') / n, pathlib.Path(r'{RESULTS}') / 'runs' / n\n"
            "    if r.exists():\n"
            "        d.mkdir(parents=True, exist_ok=True)\n"
            "        [shutil.copy(r / f, d / f) for f in ('config.json', 'log.jsonl', 'done.json', 'unlearn-done.json')"
            " if (r / f).exists()]\n"
            "        shutil.rmtree(r)\n")
    return [sys.executable, "-c", code]


def unlearn_job(job, data: str, py: list[str]) -> tuple[list, list[str]]:
    """Train the target, score it (the model before unlearning), then each method from it. A method is a group of
    commands: if one fails the others still run, since they all need this target and it's gone when the job ends."""
    cfg = job.train_config(data)
    if TEST:
        cfg.update(epochs=1, eval_records=10, warmup_steps=5, precision="fp32")
    path = WORKING / "configs" / f"{job.name}.json"
    path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    start = str(RUNS / job.name)
    options = json.dumps({**OPTIONS, **job.score_options})

    def score(name: str) -> list[list[str]]:
        return [py + ["score", str(RUNS / name), "--data", data, "--out", str(SCORES / name), "--options", options,
                      "--parts", *job.score_parts]] if job.scored else []

    cmds: list = [py + ["train", str(path), "--runs", str(RUNS)], *score(job.name)]
    if job.scored:
        cmds.append(challenge(job.name, data, py))
    for v in job.methods:
        s = grid.unlearn_settings(v)
        name, method, forget = job.method_name(v), s.pop("method"), s.pop("forget")
        if TEST:
            s.update(max_passes=1, eval_records=10, check_people=20)
        cmds.append([py + ["unlearn", start, "--data", data, "--method", method, "--forget", forget, "--name", name,
                           "--runs", str(RUNS), "--options", json.dumps(s)], *score(name),
                     *([challenge(name, data, py)] if job.scored and grid.challenged(v) else []), keep_logs(name)])
    cmds.append([sys.executable, "-c", f"open(r'{start}/unlearn-done.json', 'w').write('{{}}')"])
    return cmds, keep_logs(job.name, *map(job.method_name, job.methods))


# %% Run the jobs, two at a time, packaging the results after each one
skipped = []
todo = []
for j in jobs:
    prev = earlier(j)
    if prev is not None:
        names = [j.name, *map(j.method_name, j.methods)]
        for n in names:
            for meta in list(INPUT.rglob(f"scores/{n}/meta.json"))[:1]:
                shutil.copytree(meta.parent, SCORES / n, dirs_exist_ok=True)
            for log in list(INPUT.rglob(f"runs/{n}/log.jsonl"))[:1]:
                shutil.copytree(log.parent, RESULTS / "runs" / n, dirs_exist_ok=True)
        print("already done in an earlier run:", j.name)
    else:
        todo.append(j)


def work(j):
    elapsed = (time.time() - START) / 60
    if elapsed + 1.5 * j.minutes > LIMIT_MINUTES:  # wouldn't finish in this session
        skipped.append(j.name)
        return [], None
    return run_job(j)


package_lock = threading.Lock()


def package() -> None:
    with package_lock:
        if SCORES.exists():
            shutil.copytree(SCORES, RESULTS / "scores", dirs_exist_ok=True)
        (RESULTS / "timings_minutes.json").write_text(json.dumps(timings, indent=2), encoding="utf-8")
        zip_results()


MAX_FAILURES = 3  # more than this and something is broken for every job: stop launching new ones
failures: dict[str, str] = {}
method_failures: dict[str, str] = {}  # one method of an unlearn job; the job carries on


def run_jobs(todo) -> None:
    """Like run_parallel, but each job is a list of commands, timed, and the results are packaged after each.
    A failed job is recorded and the others still run; after MAX_FAILURES no new job starts."""
    free = list(gpus())
    lock = threading.Lock()

    def one(j):
        with lock:
            if len(failures) >= MAX_FAILURES:
                skipped.append(j.name)
                return
        cmds, tidy = work(j)
        if not cmds:
            return
        with lock:
            g = free.pop()
        tag = f"{j.name} gpu{g}" if g is not None else j.name
        t = time.time()
        try:
            for cmd in cmds:
                if isinstance(cmd, list) and isinstance(cmd[0], list):  # a group: its failure isn't the job's
                    try:
                        for c in cmd:
                            sh(*c, gpu=g, tag=tag)
                    except RuntimeError as e:
                        method_failures[" ".join(cmd[0][3:])[:200]] = str(e).splitlines()[-1][:300]
                        print(f"FAILED: one method of {j.name}, carrying on with the next", flush=True)
                    package()
                else:
                    sh(*cmd, gpu=g, tag=tag)
            timings[j.name] = {"minutes": round((time.time() - t) / 60, 1), "guessed": j.minutes}
        except Exception as e:  # noqa: BLE001
            with lock:
                failures[j.name] = str(e).splitlines()[0][:300]
            timings[j.name] = {"minutes": round((time.time() - t) / 60, 1), "guessed": j.minutes, "failed": True}
            print(f"FAILED: {j.name}, carrying on with the other jobs", flush=True)
        finally:
            try:
                if tidy:
                    sh(*tidy, gpu=g, tag=tag)
            finally:
                with lock:
                    free.append(g)
                package()

    with ThreadPoolExecutor(max_workers=len(free)) as ex:
        for f in as_completed([ex.submit(one, j) for j in todo]):
            f.result()


run_jobs(todo)
if failures:
    notes.append(f"failed: {failures}")
    print("FAILED:", *failures, sep="\n  ")
if method_failures:
    notes.append(f"methods that failed: {method_failures}")
    print("METHODS THAT FAILED:", method_failures)
if skipped:
    why = "out of time" if len(failures) < MAX_FAILURES else f"stopped after {MAX_FAILURES} failures"
    notes.append(f"not run, {why}: {skipped}. Run this part again with this output attached.")
    print(f"NOT RUN, {why}:", skipped)

# %% Reports: every attack, from the saved scores (CPU)
def do_reports():
    for j in jobs:
        if j.kind != "target" or not (SCORES / j.name / "meta.json").exists():
            continue
        base = SCORES / f"{j.set}-s{j.seed}-{j.model}-base"
        shadows = sorted(SCORES.glob(f"{j.set}-s{j.seed}-{j.model}-shadow*"))
        args = ["--reference", str(base)] if (base / "records.npz").exists() else []
        if shadows:
            args += ["--shadows", *map(str, shadows)]
        # --data: scores from an earlier run of this part were made in another session's folder
        sh(sys.executable, "-m", "memaudit", "report", str(SCORES / j.name), *args,
           "--data", str(DATASETS[(j.set, j.seed)]), "--out", str(REPORTS / f"{j.name}.json"))
    for j in jobs:  # the chance test, where a base model has every part scored
        if j.kind == "base" and not j.records_only and (SCORES / j.name / "meta.json").exists():
            sh(sys.executable, "-m", "memaudit", "report", str(SCORES / j.name),
               "--data", str(DATASETS[(j.set, j.seed)]), "--out", str(REPORTS / f"{j.name}.json"))


t = time.time()
do_reports()
timings["reports"] = {"minutes": round((time.time() - t) / 60, 1)}
package()

# %% Tidy up: the data is regenerable from the seed, so it isn't kept in the output
shutil.rmtree(CODE / "data", ignore_errors=True)
package()
print("done." + (f" {len(skipped)} jobs didn't run; run this part again with this output attached." if skipped else "")
      + " Download results.zip from the Output tab.")
if failures:
    # the output is saved either way; failing the run makes it show as failed on Kaggle
    raise RuntimeError(f"{len(failures)} jobs failed: {failures}")

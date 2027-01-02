"""Six4475 D7/V2 ablations, 100 epochs with patience 30 vs matched 50-epoch controls."""

import argparse
import fcntl
import gc
from collections import Counter
from contextlib import redirect_stdout
from dataclasses import replace
from datetime import datetime
from functools import partial
from pathlib import Path

import torch

import run_six_d7_v2 as six
from d7_screen import FOUR, TOL
from nas_queue import Queue
from plan_b import arguments
from plan_data import S11
from run_backbones import check_record
from run_d6 import Job, inspect_run, write
from run_d7 import EXTRA, validation
from run_six_d6 import checkpoint
from train import fit

LIMIT = 100
PATIENCE = 30


def extend(old, dest):
    """Reuse the exact audited lists, validity flags and architecture. No warm start."""
    a, p = old.args, old.plan
    if (
        (a.epochs, a.patience, a.seed, a.split_seed) != (50, 0, 292, 1337)
        or (len(p.train), len(p.validation), len(p.test)) != S11[a.dataset]
        or a.test
        or a.resume
        or a.augment != "strong"
        or p.settings["head_weights"] != [8, 4, 2, 1]
    ):
        raise ValueError(f"Unexpected V2 control: {old.label}")
    opts = old.opts.copy()
    # six.prepare already verified the 50-epoch reference.
    opts.remove("--check-baseline")
    opts[opts.index("--out") + 1] = str(dest)
    opts[opts.index("--epochs") + 1] = str(LIMIT)
    opts.extend(["--patience", str(PATIENCE)])
    new = arguments(opts)
    if vars(new) != dict(
        vars(a), out=dest, epochs=LIMIT, patience=PATIENCE, check_baseline=False
    ):
        raise ValueError(f"Unexpected training change: {old.label}")
    directory = dest / p.directory.relative_to(a.out)
    if (
        directory.resolve() == p.directory.resolve()
        or not directory.resolve().is_relative_to(dest.resolve())
    ):
        raise ValueError("Unsafe output directory")
    plan = replace(
        p,
        directory=directory,
        settings=dict(p.settings, epochs=LIMIT, patience=PATIENCE),
    )
    return Job(old.code, opts, new, plan)


def finished(rows):
    """Mirror train.fit, including ties and the first possible stop epoch."""
    best, at = -1.0, 0
    if len(rows) > LIMIT:
        raise ValueError("Epoch limit exceeded")
    for i, r in enumerate(rows, 1):
        if r["mean_dice"] > best:
            best, at = r["mean_dice"], i
        if i - at >= PATIENCE:
            if i != len(rows):
                raise ValueError("History continued past the early stop")
            return True
    return len(rows) == LIMIT


def inspect(job):
    path = job.plan.directory
    # An OOM can happen after run.json but before the first complete epoch.
    if (
        path.exists()
        and not (path / "last.pt").exists()
        and not (path / "history.json").exists()
    ):
        check_record(job.args, job.plan)
        return "restart", []
    status, rows = inspect_run(job)
    if status != "new":
        if not (path / "last.pt").is_file():
            raise ValueError(f"Missing last.pt in {path}")
        if finished(rows):
            checkpoint(job, rows)
            return "reuse", rows
    return status, rows


def prepare(args):
    old, counts = six.prepare(args.root, args.history)
    expected = {(d, m) for d in six.DATASETS for m in six.MODELS}
    if (
        counts["reuse"] != len(expected)
        or len(old) != len(expected)
        or {(j.args.dataset, j.code) for j in old} != expected
    ):
        raise ValueError("Need all 48 completed 50-epoch controls")
    new = [extend(j, args.dest / "models") for j in old]
    paths = {j.plan.directory.resolve() for j in old + new}
    if len(paths) != 2 * len(expected):
        raise ValueError("Overlapping experiment directories")
    states = Counter()
    for j in new:
        status, rows = inspect(j)
        states[status] += 1
        print(j.label, status, len(rows), "/", LIMIT, flush=True)
    print("50-epoch read-only controls:", len(old), "ES100:", dict(states), flush=True)
    if args.report_only and states["reuse"] != len(new):
        raise ValueError("--report-only needs all 48 completed ES100 runs")
    # Probe AB (wide D7 bridge plus both skip and upsampling blocks) and run large jobs early.
    new.sort(key=lambda j: (-len(j.plan.train), j.code != "d7_v2_ab"))
    return old, new


def execute(job, *, train=False):
    """Only the 100-epoch queue can enter fit. Existing controls are never modified."""
    path = job.plan.directory
    old = job.args.epochs == 50
    if (train and old) or (
        not old and (job.args.epochs, job.args.patience) != (LIMIT, PATIENCE)
    ):
        raise ValueError("Invalid training budget")
    try:
        status, rows = inspect_run(job) if old else inspect(job)
        if status != "reuse" and train:
            if status == "restart":
                path.rename(
                    path.with_name(
                        path.name
                        + ".partial-"
                        + datetime.now().strftime("%Y%m%d%H%M%S%f")
                    )
                )
            path.parent.mkdir(parents=True, exist_ok=True)
            a = argparse.Namespace(**vars(job.args))
            a.resume = status == "resume"
            with (
                path.with_suffix(".log").open("a", buffering=1) as log,
                redirect_stdout(log),
            ):
                print(job.label, status, job.plan.settings, flush=True)
                fit(a, "cuda", plan=job.plan)
                print("Training finished. Test not run.", flush=True)
            status, rows = inspect(job)
        if status != "reuse":
            raise RuntimeError(f"Unfinished experiment at {path}")
        result = validation(job, rows, "cuda")
        print(job.label, "best", result["best_epoch"], "of", len(rows), flush=True)
        return dict(
            result,
            epochs=len(rows),
            max_epochs=job.args.epochs,
            patience=job.args.patience,
            early_stopped=len(rows) < job.args.epochs,
            directory=str(path),
        )
    except torch.cuda.OutOfMemoryError:
        return None  # Queue drains other workers, lowers concurrency and retries.
    finally:
        gc.collect()
        torch.cuda.empty_cache()


def abc_ranks(scores, protocol):
    """Compare within a budget. Rank before rounding and distinguish ties."""
    result = []
    for ds in (*six.DATASETS, "macro_six"):
        group = {r["model"]: r for r in scores if r["dataset"] == ds}
        abc = group.pop("d7_v2_abc")
        for key in FOUR:
            x = abc[key]
            others = [r[key] for r in group.values()]
            if not all(0 <= v <= 1 for v in [x, *others]):
                raise ValueError(f"Invalid {key} for {ds}")
            gap = x - max(others)
            result.append(
                {
                    "protocol": protocol,
                    "dataset": ds,
                    "metric": key,
                    "abc": x,
                    "rank": 1 + sum(y - x > TOL for y in others),
                    "status": "first"
                    if gap > TOL
                    else "behind"
                    if gap < -TOL
                    else "tie",
                    "vs_best_other_pp": 100 * gap,
                }
            )
    return result


def reports(dest, old, new):
    before, _, _ = six.tables(old)
    after, changes, marginal = six.tables(new)
    ref = {(r["dataset"], r["model"]): r for r in before}
    pairs = []
    for row in after:
        ds, code = row["dataset"], row["model"]
        if ds not in (*six.DATASETS, "macro_six"):
            continue
        pair = {"dataset": ds, "model": code}
        for k in six.METRICS:
            x, y = ref[ds, code][k], row[k]
            pair[k + "_50"], pair[k + "_es100"] = x, y
            suffix, scale = ("", 1) if k in EXTRA else ("_pp", 100)
            pair["delta_" + k + suffix] = None if None in (x, y) else (y - x) * scale
        pairs.append(pair)
    for name, rows in (
        ("runs_50", old),
        ("runs", new),
        ("ablation", after),
        ("comparison", changes),
        ("marginal", marginal),
        ("vs50", pairs),
        ("abc_ranks", abc_ranks(before, "50") + abc_ranks(after, "es100")),
    ):
        write(dest / (name + ".csv"), rows)


def run(args):
    old, new = prepare(args)
    if args.dry_run:
        return
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required for this queue")
    dest = args.dest / "reports" / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    dest.mkdir(parents=True)
    print("Report directory:", dest, flush=True)
    queue = Queue(
        argparse.Namespace(
            parallel="1" if args.report_only else "auto",
            max_parallel=args.max_parallel,
            dest=dest,
        )
    )
    results = queue.run(new, worker=partial(execute, train=not args.report_only))
    write(dest / "runs.csv", results)
    controls = queue.run(old, worker=execute)
    reports(dest, controls, results)
    print("48 validation pairs verified. Test not run.", dest, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("datasets/Six4475"))
    p.add_argument("--history", type=Path, default=Path("runs/plan_b"))
    p.add_argument(
        "--dest", type=Path, default=Path("runs/plan_b/six4475/d7_v2_es100_p30")
    )
    p.add_argument("--max-parallel", type=int, choices=range(1, 5), default=4)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--report-only", action="store_true")
    args = p.parse_args()
    if args.dry_run:
        return run(args)
    args.dest.mkdir(parents=True, exist_ok=True)
    with (args.dest / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args)


if __name__ == "__main__":
    main()

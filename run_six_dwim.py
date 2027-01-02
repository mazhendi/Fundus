"""Replace only V2 A with DWIM. Train 24 jobs and compare to 48 archived controls."""

import argparse
import fcntl
import gc
from collections import Counter
from datetime import datetime
from functools import partial
from pathlib import Path

import torch

import run_six_d7_v2 as six
from d7_dwim import adaptation
from d7_screen import FOUR
from nas_queue import Queue
from run_abc_nas import freeze
from run_abc_nas import prepare as read_controls
from run_abc_search import execute, four
from run_d6 import inspect_run, job_for, write
from run_d7 import EXTRA, validation
from run_d7_abc import variant_job
from run_mihi import status
from run_six_d6 import checkpoint
from run_v2_es100 import abc_ranks

VARIANTS = ("a", "ab", "ac", "abc")
BACKBONE = "d7_dwim"
make_job = partial(variant_job, backbone=BACKBONE, describe=adaptation, prefix="dwim_")
REPLACE = {"d7_v2_" + v: "d7_dwim_" + v for v in VARIANTS}


def prepare(args):
    # Only read historical manifests, histories and archived validation scores.
    templates, old, fingerprint = read_controls(args)
    six.tables(old)  # Reject incomplete archived metric columns before scheduling.
    jobs = []
    for ds in six.DATASETS:
        control = job_for(args.root, args.dest / "models", ds, 292, "d7")
        original = templates[ds]
        a = control.args
        if (
            control.plan.manifest(a.root) != original.plan.manifest(a.root)
            or control.plan.validity != original.plan.validity
            or control.plan.settings["audit_sha256"]
            != original.plan.settings["audit_sha256"]
            or (
                a.epochs,
                a.patience,
                a.batch,
                a.size,
                a.lr,
                a.augment,
                a.weights,
                a.seed,
                a.split_seed,
            )
            != (50, 0, 8, 256, 2e-4, "strong", "imagenet", 292, 1337)
            or a.test
            or not (a.amp and a.cache and a.tta)
        ):
            raise ValueError(f"Unmatched V2 experiment for {ds}")
        for v in VARIANTS:
            jobs.append(make_job(control, v))
    if len({j.plan.directory.resolve() for j in jobs}) != 24:
        raise ValueError("Duplicate DWIM paths")
    states = Counter()
    for j in jobs:
        state = status(j)
        if state == "reuse":
            checkpoint(j, inspect_run(j)[1])
            if not (j.plan.directory / "last.pt").is_file():
                raise ValueError(f"Missing last.pt at {j.plan.directory}")
        states[state] += 1
        print(j.label, state, flush=True)
    print(
        "48 archived controls (24 unchanged arms + 24 ASIM comparisons). DWIM:",
        dict(states),
        flush=True,
    )
    if args.report_only and states["reuse"] != 24:
        raise ValueError("Report-only requires all 24 DWIM runs")
    # AB has both skip and attention costs and retains the full D7 bottleneck.
    jobs.sort(key=lambda j: (-len(j.plan.train), j.args.modules != "ab"))
    return jobs, old, fingerprint


def worker(job, *, report_only):
    if (
        job.code not in REPLACE.values()
        or job.args.backbone != BACKBONE
        or job.args.test
    ):
        raise ValueError("The DWIM worker may not train controls or evaluate test data")
    try:
        if report_only:
            state, rows = inspect_run(job)
            if state != "reuse":
                raise ValueError(f"Incomplete run: {job.label}")
            return dict(
                validation(job, rows, "cuda"),
                epochs=50,
                directory=str(job.plan.directory),
            )
        job.plan.directory.parent.mkdir(parents=True, exist_ok=True)
        return execute(job, 50)
    except torch.cuda.OutOfMemoryError:
        return None
    finally:
        gc.collect()
        torch.cuda.empty_cache()


def index(rows, models):
    out = {(r["dataset"], r["model"]): r for r in rows}
    if len(out) != len(rows) or set(out) != {
        (ds, m) for ds in six.DATASETS for m in models
    }:
        raise ValueError("Missing or duplicate dataset/model results")
    for r in rows:
        four(r)
    return out


def report(dest, old, new):
    archive = index(old, six.MODELS)
    fresh = index(new, REPLACE.values())
    # Use the existing factorial table logic on logical slots. Restore the
    # precise implementation names for every published score and reference.
    matched = []
    for (ds, m), r in archive.items():
        if m in REPLACE:
            other = fresh[ds, REPLACE[m]]
            if other["epochs"] != 50 or any(
                other[k] != r[k] for k in ("seed", "n", "oc_valid", "od_valid")
            ):
                raise ValueError(f"Unpaired DWIM result: {ds}/{m}")
            matched.append(dict(other, model=m))
        else:
            matched.append(r)
    before, _, _ = six.tables(old)
    after, changes, marginal = six.tables(matched)
    ranks = abc_ranks(before, "V2") + abc_ranks(after, "DWIM")
    lookup = {(r["dataset"], r["model"]): r for r in before}
    pairs = []
    for row in after:
        ds, m = row["dataset"], row["model"]
        if m in REPLACE and ds in (*six.DATASETS, "macro_six"):
            pair = {"dataset": ds, "reference": m, "model": REPLACE[m]}
            for key in six.METRICS:
                x, y = lookup[ds, m][key], row[key]
                suffix, scale = ("", 1) if key in EXTRA else ("_pp", 100)
                pair["v2_" + key] = x
                pair["dwim_" + key] = y
                pair["delta_" + key + suffix] = (
                    None if None in (x, y) else scale * (y - x)
                )
            pairs.append(pair)
    for row in after + changes:
        row["model"] = REPLACE.get(row["model"], row["model"])
    for row in marginal:
        row["reference"] = REPLACE.get(row["reference"], row["reference"])
    for name, rows in (
        ("runs", new),
        ("v2_controls", before),
        ("ablation", after),
        ("comparison", changes),
        ("marginal", marginal),
        ("vs_v2", pairs),
        ("abc_ranks", ranks),
    ):
        write(dest / (name + ".csv"), rows)
    for row in pairs:
        if row["dataset"] == "macro_six":
            print(
                row["model"],
                "vs ASIM (pp)",
                {k: round(row["delta_" + k + "_pp"], 4) for k in FOUR},
            )


def run(args):
    jobs, old, signature = prepare(args)
    if args.dry_run:
        return
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    freeze(
        args.dest / "protocol.json",
        {"controls": signature, "plans": [j.plan.settings for j in jobs]},
    )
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
    rows = queue.run(jobs, worker=partial(worker, report_only=args.report_only))
    report(dest, old, rows)
    print("24 DWIM validations verified. Test not run.", dest, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("datasets/Six4475"))
    p.add_argument(
        "--out",
        type=Path,
        default=Path("runs/plan_b"),
        help="Historical Plan B root (read only)",
    )
    p.add_argument("--controls", type=Path, help="Archived 48-row V2 controls.json")
    p.add_argument("--dest", type=Path, default=Path("runs/plan_b/six4475/d7_dwim_50"))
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

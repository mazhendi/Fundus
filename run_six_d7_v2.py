"""D7 V2 full factorial ablation on Six4475. Validation only, no test scoring."""

import argparse
from collections import Counter
from datetime import datetime
from pathlib import Path
from statistics import mean

import torch

from plan_b import check_baseline
from run_d6 import inspect_run, job_for, launch, write
from run_d7 import EXTRA, validation
from run_d7_abc import comparison
from run_d7_abc_v2 import variant_job
from run_six_d6 import checkpoint

# The earlier two-dataset screen is read-only. Finish one cohort at a time.
SCREEN = ("g1020", "origa")
ADDITIONAL = ("rim", "drishti", "refuge", "chaksu")
DATASETS = SCREEN + ADDITIONAL
VARIANTS = ("a", "b", "c", "ab", "ac", "bc", "abc")
LABELS = tuple("v2_" + v for v in VARIANTS)
MODELS = ("d7", *("d7_" + v for v in LABELS))
METRICS = ("oc_dice", "oc_iou", "od_dice", "od_iou", "mean_dice", *EXTRA)


def inspect(job):
    status, history = inspect_run(job)
    if status != "reuse" and job.args.dataset in SCREEN:
        raise ValueError(f"Missing completed historical run: {job.plan.directory}")
    return status, history


def prepare(root, out):
    jobs, counts = [], Counter()
    for ds in DATASETS:
        control = job_for(root, out, ds, 292, "d7")
        if control.plan.settings["protocol"] != "B1-full4475":
            raise ValueError("Expected Six4475")
        check_baseline(control.args, control.plan)
        cohort = [control, *(variant_job(control, v) for v in VARIANTS)]
        for job in cohort:
            p = job.plan
            if job.args.test or p.settings["head_weights"] != [8, 4, 2, 1]:
                raise ValueError(f"Expected validation only and DS4 for {job.label}")
            status, history = inspect(job)
            if status == "reuse":
                checkpoint(job, history)
            counts[status] += 1
            jobs.append(job)
            print(
                job.label,
                status,
                len(p.train),
                len(p.validation),
                len(p.test),
                flush=True,
            )
    if len({j.plan.directory for j in jobs}) != len(jobs):
        raise ValueError("Run directories overlap")
    print("Queue:", dict(counts), flush=True)
    return jobs, counts


def tables(rows):
    # comparison() rejects missing or duplicate model/dataset pairs.
    changes = comparison(rows, DATASETS, LABELS, include_iou=True)
    by_key = {(r["dataset"], r["model"]): r for r in rows}
    scores = []
    cohorts = [(d, (d,)) for d in DATASETS] + [
        ("macro_screen2", SCREEN),
        ("macro_additional4", ADDITIONAL),
        ("macro_six", DATASETS),
    ]
    for name, cohort in cohorts:
        for code in MODELS:
            score = {"dataset": name, "model": code}
            for metric in METRICS:
                values = [by_key[d, code][metric] for d in cohort]
                score[metric] = mean(values) if None not in values else None
            scores.append(score)

    marginal = []
    for removed, pair in (("A", "bc"), ("B", "ac"), ("C", "ab")):
        ref = "d7_v2_" + pair
        subset = [r for r in rows if r["model"] in (ref, "d7_v2_abc")]
        for row in comparison(
            subset, DATASETS, ["v2_abc"], reference=ref, include_iou=True
        ):
            marginal.append(
                {
                    "dataset": row["dataset"],
                    "module": removed,
                    "reference": ref,
                    **{k: v for k, v in row.items() if k.startswith("delta_")},
                }
            )
    return scores, changes, marginal


def run(args):
    jobs, counts = prepare(args.root, args.out)
    if args.dry_run:
        return
    pending = counts["reuse"] != len(jobs)
    if args.report_only and pending:
        raise ValueError("--report-only requires all 48 completed runs")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if pending and device != "cuda":
        raise RuntimeError("New training requires CUDA")
    dest = (
        args.out
        / "six4475"
        / "d7_abc_v2_six"
        / "split1337-seed292"
        / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    )
    dest.mkdir(parents=True)
    print("Summary directory:", dest, flush=True)
    rows = []
    for i, job in enumerate(jobs, 1):
        status, history = inspect(job)
        print(f"[{i}/{len(jobs)}] {job.label} {status}", flush=True)
        if status != "reuse":
            if args.report_only or status not in ("new", "resume"):
                raise RuntimeError(f"Unexpected status for {job.label}: {status}")
            launch(job, status, dest)
            status, history = inspect(job)
            if status != "reuse":
                raise RuntimeError(f"Unfinished run: {job.label}")
        rows.append(validation(job, history, device))
        write(dest / "runs.csv", rows)
    scores, changes, marginal = tables(rows)
    write(dest / "ablation.csv", scores)
    write(dest / "comparison.csv", changes)
    write(dest / "marginal.csv", marginal)
    print("All 48 validation results verified. Test not run.", dest, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("datasets/Six4475"))
    parser.add_argument("--out", type=Path, default=Path("runs/plan_b"))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--report-only", action="store_true")
    run(parser.parse_args())


if __name__ == "__main__":
    main()

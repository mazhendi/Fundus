"""Matched D7 ablations on G1020 and ORIGA, validation only."""

import argparse
from collections import Counter
from datetime import datetime
from pathlib import Path
from statistics import mean

import torch

from anatodino import VARIANTS
from d7_abc import adaptation
from model import initialize, model_from_plan
from plan_b import arguments, check_baseline
from plan_data import build_plan
from run_anatodino import METRICS
from run_d6 import Job, inspect_run, job_for, launch, write
from run_d7 import DATASETS, EXTRA, validation
from run_six_d6 import checkpoint

DEFAULT = ("a", "b", "c", "abc")


def variant_job(control, variant, *, backbone="d7_abc", describe=adaptation, prefix=""):
    ref = control.plan
    if (
        ref.settings["backbone"] != "d7"
        or ref.settings["modules"] != "none"
        or ref.settings["head_weights"] != [8, 4, 2, 1]
    ):
        raise ValueError("Expected original D7 DS4 control")
    if variant not in VARIANTS[1:] or control.code != "d7":
        raise ValueError("Expected D7 control and nonempty variant")
    opts = control.opts.copy()
    opts[opts.index("--backbone") + 1] = backbone
    opts[opts.index("--modules") + 1] = variant
    a = arguments(opts)
    p = build_plan(a)
    expected = dict(
        ref.settings,
        backbone=backbone,
        modules=variant,
        adaptation={**ref.settings["adaptation"], **describe(variant)},
    )
    if (
        p.settings != expected
        or p.manifest(a.root) != ref.manifest(a.root)
        or p.validity != ref.validity
        or p.directory == ref.directory
        or a.test
        or vars(a) != dict(vars(control.args), backbone=backbone, modules=variant)
    ):
        raise ValueError(f"Unmatched D7 protocol for {a.dataset}/{variant}")
    return Job("d7_" + prefix + variant, opts, a, p)


def prepare(root, out, datasets=DATASETS, variants=DEFAULT):
    return prepare_matched(root, out, datasets, variants, variant_job)


def prepare_matched(root, out, datasets, variants, make_variant, *, reuse_only=()):
    """Require original D7 controls and verify each variant before launching."""
    controls = []
    for ds in datasets:
        control = job_for(root, out, ds, 292, "d7")
        if control.plan.settings["protocol"] != "B1-full4475":
            raise ValueError("Expected Six4475")
        check_baseline(control.args, control.plan)
        controls.append(control)
    jobs = controls + [make_variant(j, v) for v in variants for j in controls]
    counts = Counter()
    for job in jobs:
        status, rows = inspect_run(job)
        if status == "reuse":
            checkpoint(job, rows)
        elif job.code == "d7" or job.code in reuse_only:
            raise ValueError(
                f"Missing completed {job.code.upper()} control: {job.plan.directory}"
            )
        counts[status] += 1
        p = job.plan
        print(
            job.label, status, len(p.train), len(p.validation), len(p.test), flush=True
        )
    print("Queue:", dict(counts), flush=True)
    return jobs


def comparison(rows, datasets, variants, *, reference="d7", include_iou=False):
    models = [reference, *("d7_" + v for v in variants)]
    percentages = (*METRICS, "oc_iou", "od_iou") if include_iou else METRICS
    index = {(r["dataset"], r["model"]): r for r in rows}
    if len(rows) != len(index) or set(index) != {
        (d, m) for d in datasets for m in models
    }:
        raise ValueError("Incomplete or duplicate paired results")
    output = []
    for ds in (*datasets, "macro"):
        cohort = datasets if ds == "macro" else [ds]

        def average(model, metric, cohort=cohort):
            values = [index[d, model][metric] for d in cohort]
            return mean(values) if None not in values else None

        for model in models[1:]:
            row = {"dataset": ds, "model": model}
            for metric in (*percentages, *EXTRA):
                val, base = average(model, metric), average(reference, metric)
                row[reference + "_" + metric] = base
                row[metric] = val
                percentage = metric in percentages
                key = "delta_" + metric + ("_pp" if percentage else "")
                row[key] = (
                    None
                    if None in (val, base)
                    else (val - base) * (100 if percentage else 1)
                )
            output.append(row)
    return output


def main():
    run_cli(__doc__, "d7_abc", prepare)


def run_cli(description, experiment, prepare_jobs, prefix=""):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--root", type=Path, default=Path("datasets/Six4475"))
    parser.add_argument("--out", type=Path, default=Path("runs/plan_b"))
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=DATASETS)
    parser.add_argument(
        "--variants", nargs="+", choices=VARIANTS[1:], type=str.lower, default=DEFAULT
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--report-only", action="store_true")
    a = parser.parse_args()
    if any(len(set(x)) != len(x) for x in (a.datasets, a.variants)):
        parser.error("Repeated datasets or variants")
    jobs = prepare_jobs(a.root, a.out, a.datasets, a.variants)
    # Report labels include the architecture family, CLI switches do not.
    a.variants = [prefix + v for v in a.variants]
    run_matched(a, jobs, experiment)


def run_matched(a, jobs, experiment, *, reuse_only=(), include_iou=False):
    """Run paired D7 jobs, then reproduce validation metrics from best.pt."""
    if a.dry_run:
        return
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if any(inspect_run(j)[0] != "reuse" for j in jobs):
        if a.report_only:
            raise ValueError("Missing completed variants, --report-only cannot train")
        if device != "cuda":
            raise RuntimeError("Training requires CUDA")
        net = model_from_plan(jobs[-1].plan.settings)
        initialize(net, "imagenet")
        del net
    dest = (
        a.out
        / "six4475"
        / experiment
        / "split1337-seed292"
        / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    )
    dest.mkdir(parents=True)
    print("Validation summary:", dest, flush=True)
    rows = []
    for job in jobs:
        status, history = inspect_run(job)
        if status != "reuse":
            if job.code == "d7" or job.code in reuse_only or a.report_only:
                raise RuntimeError(f"Missing record: {job.label}")
            launch(job, status, dest)
            status, history = inspect_run(job)
            if status != "reuse":
                raise RuntimeError(f"Incomplete training: {job.label}")
        rows.append(validation(job, history, device))
        print("Verified validation:", rows[-1], flush=True)
        write(dest / "runs.csv", rows)
    if not a.variants:
        print("Control only. Test not run.", dest / "runs.csv", flush=True)
        return
    write(
        dest / "comparison.csv",
        comparison(rows, a.datasets, a.variants, include_iou=include_iou),
    )
    print("Validation only. Test not run.", dest / "comparison.csv", flush=True)
    return dest, rows


if __name__ == "__main__":
    main()

"""Matched D6 ablations on G1020 and ORIGA. Validation only, no test scoring."""

import argparse
from collections import Counter
from datetime import datetime
from pathlib import Path

import torch

from anatodino import VARIANTS
from model import initialize, model_from_plan
from plan_b import arguments, check_baseline
from plan_data import build_plan
from run_anatodino import METRICS
from run_d6 import Job, inspect_run, job_for, launch, result, write
from run_six_d6 import checkpoint

DATASETS = ("g1020", "origa")
DEFAULT = ("b", "c", "a", "abc")


def variant_job(control, variant):
    """Inherit every flag from the existing D6 runner except the module switch."""
    if variant not in VARIANTS or variant == "none":
        raise ValueError(f"Invalid D6 variant: {variant}")
    opts = control.opts.copy()
    opts[opts.index("--modules") + 1] = variant
    a = arguments(opts)
    plan = build_plan(a)
    ref = control.plan
    expected = dict(
        ref.settings,
        modules=variant,
        adaptation=dict(ref.settings["adaptation"], blocks="mdc_rca_nssm_v1"),
    )
    if (
        plan.settings != expected
        or plan.manifest(a.root) != ref.manifest(a.root)
        or plan.validity != ref.validity
        or plan.directory == ref.directory
    ):
        raise ValueError(f"Unmatched D6 protocol or split for {a.dataset}/{variant}")
    return Job(variant, opts, a, plan)


def verified(job):
    status, rows = inspect_run(job)
    if status == "reuse":
        checkpoint(job, rows)
    return status, rows


def prepare(root, out, datasets, variants):
    controls = {}
    for ds in datasets:
        job = job_for(root, out, ds, 292, "d6")
        if job.plan.settings["protocol"] != "B1-full4475":
            raise ValueError("Expected Six4475")
        check_baseline(job.args, job.plan)
        if verified(job)[0] != "reuse":
            raise ValueError(f"Missing completed D6 control: {job.plan.directory}")
        controls[ds] = job
    jobs = list(controls.values()) + [
        variant_job(controls[ds], variant) for variant in variants for ds in datasets
    ]
    counts = Counter()
    for job in jobs:
        status, _ = verified(job)
        counts[status] += 1
        p = job.plan
        print(
            job.label, status, len(p.train), len(p.validation), len(p.test), flush=True
        )
    print("Queue:", dict(counts), flush=True)
    return jobs


def comparison(rows):
    refs = {r["dataset"]: r for r in rows if r["model"] == "d6"}
    return [
        {
            **r,
            **{f"delta_{k}_pp": 100 * (r[k] - refs[r["dataset"]][k]) for k in METRICS},
        }
        for r in rows
    ]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("datasets/Six4475"))
    p.add_argument("--out", type=Path, default=Path("runs/plan_b"))
    p.add_argument("--datasets", nargs="+", choices=DATASETS, default=DATASETS)
    p.add_argument(
        "--variants", nargs="+", choices=VARIANTS[1:], default=DEFAULT, type=str.lower
    )
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args()
    if any(len(set(items)) != len(items) for items in (a.datasets, a.variants)):
        p.error("Repeated datasets or variants")
    jobs = prepare(a.root, a.out, a.datasets, a.variants)
    if a.dry_run:
        return
    if any(inspect_run(job)[0] != "reuse" for job in jobs):
        if not torch.cuda.is_available():
            raise RuntimeError("The training queue requires CUDA")
        net = model_from_plan(jobs[-1].plan.settings)
        initialize(net, "imagenet")
        del net
    folder = (
        a.out
        / "six4475"
        / "d6_abc"
        / "split1337-seed292"
        / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    )
    folder.mkdir(parents=True)
    print("Validation summary:", folder, flush=True)
    rows = []
    for job in jobs:
        status, history = verified(job)
        if status != "reuse":
            if job.code == "d6":
                raise RuntimeError("D6 control is no longer complete")
            launch(job, status, folder)
            status, history = verified(job)
            if status != "reuse":
                raise RuntimeError(f"Incomplete training: {job.label}")
        rows.append(result(job, history))
        write(folder / "comparison.csv", comparison(rows))
    print("Validation only. Test not run.", folder / "comparison.csv", flush=True)


if __name__ == "__main__":
    main()

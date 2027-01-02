"""Paired MiHi-Unet split study. Fixed D7 and V2 ABC, validation only."""

import argparse
import fcntl
from collections import Counter
from pathlib import Path
from statistics import mean

import torch

from d7_screen import FOUR
from mihi_data import KEYS, SIZES, SPLIT_SEED, inventory, pairs, partitions
from nas_queue import Queue
from plan_b import arguments
from plan_data import Plan, model_directory
from run_abc_nas import freeze
from run_abc_search import digest
from run_d6 import Job, inspect_run, write
from run_d7 import EXTRA

EXPERIMENTS = {
    "e1": ("adam", 1e-4),
    "e2": ("adam", 2e-4),
    "e3": ("adamw", 1e-4),
    "e4": ("adamw", 2e-4),
}
MODELS = ("d7_abc_v2", "d7")
METRICS = (*FOUR, "mean_dice", "final_mean_dice", *EXTRA)


def training_options(root, dest, ds, model, lr):
    return [
        str(root),
        "--out",
        str(dest),
        "--dataset",
        ds,
        "--model",
        "anatodino_b",
        "--backbone",
        model,
        "--modules",
        "abc" if model == "d7_abc_v2" else "none",
        "--epochs",
        "50",
        "--batch",
        "8",
        "--size",
        "256",
        "--seed",
        "292",
        "--split-seed",
        str(SPLIT_SEED),
        "--lr",
        str(lr),
        "--workers",
        "0",
    ]


def make_job(root, dest, info, split, parts, experiment, model):
    optimizer, lr = EXPERIMENTS[experiment]
    ds = split.dataset
    opts = training_options(root, dest, ds, model, lr)
    a = arguments(opts, datasets=tuple(SIZES))
    settings = {
        "protocol": "mihi-v1",
        "mode": a.mode,
        "sources": [ds],
        "dataset": ds,
        "split_seed": a.split_seed,
        "split_unit": "image+duplicate",
        "augment": a.augment,
        "tta": a.tta,
        "epochs": a.epochs,
        "eta_min": 1e-6,
        "clip_norm": 1.0,
        "patience": a.patience,
        "audit_sha256": info["audit_sha256"],
        "crop": info["crop"],
        "optimizer": optimizer,
        "lr": lr,
        "weight_decay": 1e-4,
        "experiment": experiment,
        "repeat": split.repeat,
        "split_sha256": digest(split.manifest()),
        "supervision": {
            key: dict.fromkeys(("images", "oc", "od", "paired"), len(part))
            for key, part in zip(KEYS, parts, strict=True)
        },
    }
    directory = model_directory(
        a, settings, dest / "models" / experiment / f"repeat{split.repeat}"
    )
    validity = {p: (True, True) for part in parts for p, _ in part}
    plan = Plan(*parts, settings, directory, validity)
    if (
        plan.manifest(root) != split.manifest()
        or a.test
        or settings["head_weights"] != [8, 4, 2, 1]
    ):
        raise ValueError("MiHi plan mismatch")
    return Job(model, opts, a, plan)


def mihi_jobs(args, models, *, refuge_repeats=5):
    """Share exact manifests and job directories across matched studies."""
    cohorts = {}
    folder = args.dest / "splits"
    folder.mkdir(parents=True, exist_ok=True)
    for ds in args.datasets:
        gamma = ds == "gamma"
        root = args.gamma_root if gamma else args.root
        if gamma not in cohorts:
            cohorts[gamma] = inventory(root, gamma)
        rows, info, groups = cohorts[gamma]
        for split in partitions(rows, groups, ds, refuge_repeats=refuge_repeats):
            parts = pairs(root, split)
            freeze(
                folder / f"{ds}-{split.repeat}.json",
                {
                    "audit_sha256": info["audit_sha256"],
                    "split_seed": SPLIT_SEED,
                    "manifest": split.manifest(),
                    "test_overlap_old_s11": split.overlap,
                },
            )
            print(
                ds,
                split.repeat,
                "train/validation/test",
                *map(len, parts),
                "new test vs S11",
                split.overlap,
                flush=True,
            )
            for e in args.experiments:
                for model in models:
                    yield make_job(root, args.dest, info, split, parts, e, model)


def status(job):
    path = job.plan.directory
    if path.is_dir() and not any(
        (path / name).exists() for name in ("last.pt", "history.json")
    ):
        return "restart"
    return inspect_run(job)[0]


def prepare(args):
    jobs = list(mihi_jobs(args, MODELS))
    states = Counter(status(job) for job in jobs)
    jobs.sort(key=lambda j: j.plan.settings["experiment"])
    if len({j.plan.directory for j in jobs}) != len(jobs):
        raise ValueError("Repeated job path")
    print(
        "Validation only",
        len(jobs),
        dict(states),
        {e: EXPERIMENTS[e] for e in args.experiments},
        flush=True,
    )
    return jobs


def aggregate(rows, datasets, experiments):
    def average(group, ds, e, model):
        opt, lr = EXPERIMENTS[e]
        return dict(
            dataset=ds,
            experiment=e,
            optimizer=opt,
            lr=lr,
            model=model,
            **{k: mean(r[k] for r in group) for k in METRICS},
        )

    table = {}
    for e in experiments:
        for m in MODELS:
            for ds in datasets:
                group = [
                    r
                    for r in rows
                    if (r["dataset"], r["experiment"], r["model"]) == (ds, e, m)
                ]
                if sorted(r["repeat"] for r in group) != list(
                    range(1, 6 if ds == "refuge" else 2)
                ):
                    raise ValueError("Incomplete matched study")
                table[ds, e, m] = average(group, ds, e, m)
            table["macro", e, m] = average(
                [table[ds, e, m] for ds in datasets], "macro", e, m
            )
    contrasts = []

    def delta(ds, name, left, right):
        contrasts.append(
            dict(
                dataset=ds, comparison=name, **{k: left[k] - right[k] for k in METRICS}
            )
        )

    for ds in (*datasets, "macro"):
        for e in experiments:
            delta(
                ds,
                e + "_abc_minus_d7",
                table[ds, e, MODELS[0]],
                table[ds, e, MODELS[1]],
            )
        for m in MODELS:
            for l, r in (("e2", "e1"), ("e4", "e3"), ("e1", "e3"), ("e2", "e4")):
                if l in experiments and r in experiments:
                    delta(
                        ds,
                        m + "_" + l + "_minus_" + r,
                        table[ds, l, m],
                        table[ds, r, m],
                    )
    return list(table.values()), contrasts


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("datasets/Six4475"))
    p.add_argument("--gamma-root", type=Path, default=Path("datasets/MiHiGamma"))
    p.add_argument("--dest", type=Path, default=Path("runs/plan_b/mihi_optimizer"))
    p.add_argument(
        "--datasets", nargs="+", choices=SIZES, default=["drishti", "rim", "refuge"]
    )
    p.add_argument(
        "--experiments", nargs="+", choices=EXPERIMENTS, default=list(EXPERIMENTS)
    )
    p.add_argument("--parallel", choices=["auto", "1", "2", "3", "4"], default="auto")
    p.add_argument("--max-parallel", type=int, choices=range(1, 5), default=4)
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()
    if any(len(x) != len(set(x)) for x in (args.datasets, args.experiments)):
        p.error("Duplicate selection")
    args.dest.mkdir(parents=True, exist_ok=True)
    with (args.dest / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        jobs = prepare(args)
        if args.dry_run:
            return
        if not torch.cuda.is_available():
            p.error("Training requires CUDA")
        folder = (
            args.dest
            / "reports"
            / ("_".join(args.datasets) + "-" + "_".join(args.experiments))
        )
        folder.mkdir(exist_ok=True, parents=True)
        rows = []
        queue = Queue(args)
        for e in sorted(args.experiments):
            batch = [j for j in jobs if j.plan.settings["experiment"] == e]
            for j, r in zip(batch, queue.run(batch), strict=True):
                s = j.plan.settings
                rows.append(
                    dict(
                        r,
                        **{
                            k: s[k]
                            for k in (
                                "optimizer",
                                "experiment",
                                "lr",
                                "repeat",
                                "split_sha256",
                            )
                        },
                    )
                )
            write(folder / (e + ".csv"), [r for r in rows if r["experiment"] == e])
        summary, contrasts = aggregate(rows, args.datasets, args.experiments)
        write(folder / "runs.csv", rows)
        write(folder / "summary.csv", summary)
        write(folder / "contrasts.csv", contrasts)
        print("Validation results", folder, "Test not run", flush=True)


if __name__ == "__main__":
    main()

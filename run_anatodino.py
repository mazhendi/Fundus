"""Run paired single-split AnatoDINO ablations. No held-out evaluation."""

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

import torch

from anatodino import VARIANTS
from dino_b14 import verified_path
from plan_b import arguments, check_baseline
from plan_data import DATASETS, build_plan

METRICS = ("oc_dice", "od_dice", "mean_dice")


def best(directory, epochs):
    rows = json.loads((directory / "history.json").read_text())
    if [r["epoch"] for r in rows] != list(range(1, epochs + 1)):
        raise ValueError(f"Incomplete validation history in {directory}")
    return max(rows, key=lambda r: r["mean_dice"])


def options(args, dataset, variant):
    return [
        str(args.root),
        "--out",
        str(args.out),
        "--dataset",
        dataset,
        "--model",
        "anatodino_b",
        "--modules",
        variant,
        "--weights",
        args.weights,
        "--seed",
        "292",
        "--split-seed",
        "1337",
        "--check-baseline",
        "--size",
        "256",
        "--batch",
        "8",
        "--epochs",
        "50",
    ]


def row(directory, variant, epochs, baseline):
    run = json.loads((directory / "run.json").read_text())
    history = json.loads((directory / "history.json").read_text())
    val = best(directory, epochs)
    return dict(
        modules=variant,
        **run["config"]["parameters"],
        best_epoch=val["epoch"],
        **{m: val[m] for m in METRICS},
        **{"delta_vs_mit_" + m + "_pp": 100 * (val[m] - baseline[m]) for m in METRICS},
        train_val_seconds=sum(r["train_val_seconds"] for r in history),
        cuda_peak_allocated_mib=max(r["cuda_peak_allocated_mib"] for r in history),
    )


def write_summary(folder, dataset, rows):
    folder.mkdir(parents=True, exist_ok=True)
    control = next((r for r in rows if r["modules"] == "none"), None)
    for r in rows:
        for metric in METRICS:
            r[f"delta_vs_none_{metric}_pp"] = (
                100 * (r[metric] - control[metric]) if control else None
            )
    dst = folder / f"{dataset}-split1337-seed292.csv"
    tmp = dst.with_suffix(".csv.tmp")
    with tmp.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(dst)
    print("Validation:", dst, rows[-1], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("datasets/Six4475"))
    parser.add_argument("--out", type=Path, default=Path("runs/plan_b"))
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=["rim"])
    parser.add_argument(
        "--variants",
        nargs="+",
        type=str.lower,
        choices=VARIANTS,
        default=list(VARIANTS),
    )
    parser.add_argument("--weights", default="dinov2")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.weights in ("random", "imagenet"):
        parser.error("Official DINOv2-B/14 weights required")
    if any(len(set(s)) != len(s) for s in (args.variants, args.datasets)):
        parser.error("Repeated dataset or variant")
    jobs = []
    for dataset in args.datasets:
        reference = args.out / "six4475" / f"intra-{dataset}" / "split1337-seed292"
        for variant in args.variants:
            opts = options(args, dataset, variant)
            a = arguments(opts)
            plan = build_plan(a)
            if plan.settings["protocol"] != "B1-full4475":
                raise ValueError("This runner requires Six4475")
            check_baseline(a, plan)
            if not json.loads((reference / "run.json").read_text())["config"]["amp"]:
                raise ValueError("Expected AMP baseline")
            baseline = best(reference, a.epochs)
            directory = plan.directory
            if directory.exists():
                if not all(
                    (directory / name).is_file()
                    for name in ("best.pt", "last.pt", "run.json")
                ):
                    raise FileExistsError(
                        f"Refusing to overwrite incomplete directory: {directory}"
                    )
                # fit revalidates checkpoint configuration and manifests before resuming.
                opts.append("--resume")
            jobs.append((dataset, variant, opts, directory, a.epochs, baseline))
            print(
                dataset,
                variant,
                "resume" if "--resume" in opts else "new",
                directory,
                flush=True,
            )
    if args.dry_run:
        return
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required for the experiment queue")
    verified_path(args.weights)
    results = {}
    for dataset, variant, opts, directory, epochs, baseline in jobs:
        subprocess.run(
            [sys.executable, "-u", str(Path(__file__).with_name("plan_b.py")), *opts],
            check=True,
        )
        rows = results.setdefault(dataset, [])
        rows.append(row(directory, variant, epochs, baseline))
        report = (
            args.out / "six4475" / "anatodino_b" / "summaries" / "_".join(args.variants)
        )
        write_summary(report, dataset, rows)


if __name__ == "__main__":
    main()

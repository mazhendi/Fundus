"""Paired Plan B validation on RIM/G1020 with D0, D5 and D6, no test scoring."""

import argparse
import csv
import json
import math
import statistics
import subprocess
import sys
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import torch

from model import build_model, initialize, model_from_plan
from plan_b import arguments
from plan_data import Plan, build_plan
from run_anatodino import METRICS
from run_backbones import check_record

SEEDS = (292, 293, 294)
DATASETS = ("rim", "g1020")
MODELS = ("d0", "d5", "d6")
PAIRS = (("d5", "d6"), ("d6", "d0"), ("d5", "d0"))


@dataclass
class Job:
    code: str
    opts: list
    args: argparse.Namespace
    plan: Plan

    @property
    def label(self):
        return f"{self.args.dataset}-{self.code}-seed{self.args.seed}"


def job_for(root, out, dataset, seed, code):
    opts = [
        str(root),
        "--out",
        str(out),
        "--dataset",
        dataset,
        "--seed",
        str(seed),
        "--split-seed",
        "1337",
        "--epochs",
        "50",
        "--batch",
        "8",
        "--size",
        "256",
    ]
    if code == "d0":
        opts += ["--model", "mit_b2"]
    else:
        opts += [
            "--model",
            "anatodino_b",
            "--backbone",
            code,
            "--modules",
            "none",
            "--check-baseline",
        ]
    args = arguments(opts)
    return Job(code, opts, args, build_plan(args))


def inspect_run(job):
    """Return status and history. Never overwrite or relabel a different experiment."""
    a, plan = job.args, job.plan
    path = plan.directory
    if not path.exists():
        return "new", []
    cfg = check_record(a, plan)
    if cfg["weights"] != a.weights or cfg["target"] != a.target:
        raise ValueError(f"Weight source or target mismatch in {path}")
    history = path / "history.json"
    rows = json.loads(history.read_text()) if history.is_file() else []
    if len(rows) > a.epochs or [r["epoch"] for r in rows] != list(
        range(1, len(rows) + 1)
    ):
        raise ValueError(f"Unexpected epoch sequence in {path}")
    for r in rows:
        if not all(0 <= r[k] <= 1 for k in METRICS) or not math.isclose(
            r["mean_dice"], (r["oc_dice"] + r["od_dice"]) / 2, abs_tol=1e-6
        ):
            raise ValueError(f"Invalid validation metrics in {path}")
    if len(rows) == a.epochs:
        return "reuse", rows
    if cfg["workers"] != a.workers or not all(
        (path / f).is_file() for f in ("best.pt", "last.pt")
    ):
        raise ValueError(f"Incomplete run cannot be resumed safely: {path}")
    return "resume", rows


def prepare(root, out):
    jobs = []
    for ds in DATASETS:
        manifest = None
        for seed in SEEDS:
            for code in MODELS:
                job = job_for(root, out, ds, seed, code)
                p = job.plan
                if (
                    p.settings["protocol"] != "B1-full4475"
                    or p.settings.get("modules", "none") != "none"
                ):
                    raise ValueError("Expected Six4475 with ABC disabled")
                if manifest is None:
                    manifest = p.manifest(root)
                if p.manifest(root) != manifest:
                    raise ValueError(f"Split changed in {job.label}")
                status, _ = inspect_run(job)
                if seed == 292 and code in ("d0", "d5") and status != "reuse":
                    raise ValueError(
                        f"Missing completed historical control: {p.directory}"
                    )
                print(
                    job.label,
                    status,
                    len(p.train),
                    len(p.validation),
                    len(p.test),
                    flush=True,
                )
                jobs.append((job, status))
    print("Queue:", dict(Counter(s for _, s in jobs)), flush=True)
    return jobs


@lru_cache(maxsize=1)
def d0_parameters():
    # The original MiT-B2 run.json predates parameter logging.
    net = build_model("mit_b2")
    return {
        "total": sum(p.numel() for p in net.parameters()),
        "trainable": sum(p.numel() for p in net.parameters() if p.requires_grad),
    }


def result(job, rows):
    best = max(rows, key=lambda r: r["mean_dice"])
    cfg = json.loads((job.plan.directory / "run.json").read_text())["config"]
    params = d0_parameters() if job.code == "d0" else cfg["parameters"]
    return {
        "dataset": job.args.dataset,
        "seed": job.args.seed,
        "model": job.code,
        "best_epoch": best["epoch"],
        **{k: best[k] for k in METRICS},
        "final_mean_dice": rows[-1]["mean_dice"],
        **params,
        "train_val_seconds": sum(r["train_val_seconds"] for r in rows),
        "cuda_peak_allocated_mib": max(
            (
                r["cuda_peak_allocated_mib"]
                for r in rows
                if "cuda_peak_allocated_mib" in r
            ),
            default=None,
        ),
    }


def aggregate(rows):
    by_key = {(r["dataset"], r["seed"], r["model"]): r for r in rows}
    keys = {(ds, s, m) for ds in DATASETS for s in SEEDS for m in MODELS}
    if set(by_key) != keys or len(rows) != len(keys):
        raise ValueError("All paired results are needed for summary statistics")
    # Macro-average the datasets within seed before computing between-seed SD.
    for seed in SEEDS:
        for code in MODELS:
            by_key["macro", seed, code] = {
                k: statistics.mean(by_key[ds, seed, code][k] for ds in DATASETS)
                for k in METRICS
            }
    stats, paired = [], []
    for ds in (*DATASETS, "macro"):
        for code in MODELS:
            record = {"dataset": ds, "model": code, "n": len(SEEDS)}
            for k in METRICS:
                values = [by_key[ds, s, code][k] for s in SEEDS]
                record[k + "_mean"] = statistics.mean(values)
                record[k + "_sd"] = statistics.stdev(values)
            stats.append(record)
        for lhs, rhs in PAIRS:
            for k in METRICS:
                deltas = [
                    100 * (by_key[ds, s, lhs][k] - by_key[ds, s, rhs][k]) for s in SEEDS
                ]
                paired.append(
                    {
                        "dataset": ds,
                        "difference": f"{lhs}-{rhs}",
                        "metric": k,
                        **{f"seed{s}_pp": v for s, v in zip(SEEDS, deltas)},
                        "mean_pp": statistics.mean(deltas),
                        "sd_pp": statistics.stdev(deltas),
                    }
                )
    return stats, paired


def write(path, rows):
    tmp = path.with_suffix(".csv.tmp")
    with tmp.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def launch(job, status, folder):
    cmd = [sys.executable, "-u", str(Path(__file__).with_name("plan_b.py")), *job.opts]
    if status == "resume":
        cmd.append("--resume")
    with (
        (folder / f"{job.label}.log").open("a", encoding="utf-8") as log,
        subprocess.Popen(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
        ) as proc,
    ):
        for line in proc.stdout:
            print(line, end="", flush=True)
            log.write(line)
            log.flush()
        if proc.wait():
            raise subprocess.CalledProcessError(proc.returncode, cmd)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("datasets/Six4475"))
    parser.add_argument("--out", type=Path, default=Path("runs/plan_b"))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    jobs = prepare(args.root, args.out)
    if args.dry_run:
        return
    pending = {j.code for j, s in jobs if s != "reuse"}
    if pending:
        if args.report_only:
            parser.error("Missing results. Reporting only, no jobs started.")
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA required for training")
        for code in sorted(pending):
            job = next(j for j, _ in jobs if j.code == code)
            net = model_from_plan(job.plan.settings)
            initialize(net, job.args.weights)
            print(code, "pretrained weights OK", flush=True)
            del net
    folder = args.out / "six4475" / "paired_d0_d5_d6" / "split1337-seeds292_293_294"
    folder.mkdir(parents=True, exist_ok=True)
    results = []
    for job, _ in jobs:
        status, rows = inspect_run(job)
        if status != "reuse":
            if args.report_only:
                raise ValueError(f"Missing {job.label}")
            launch(job, status, folder)
            status, rows = inspect_run(job)
            if status != "reuse":
                raise RuntimeError(f"Incomplete history: {job.label}")
        results.append(result(job, rows))
        write(folder / "runs.csv", results)
    stats, paired = aggregate(results)
    write(folder / "summary.csv", stats)
    write(folder / "paired.csv", paired)
    print("Validation only:", folder, flush=True)


if __name__ == "__main__":
    main()

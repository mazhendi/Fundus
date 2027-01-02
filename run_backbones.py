"""D2-D5 single-split screen against existing D0 and D1 validation histories."""

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

import torch

from anatodino import SCREENS
from model import initialize, model_from_plan
from plan_b import arguments, check_baseline
from plan_data import build_plan
from run_anatodino import METRICS, best, options, row


def check_record(a, plan):
    run = json.loads((plan.directory / "run.json").read_text())
    cfg = run["config"]
    if (
        cfg["plan"] != plan.settings
        or run["manifest"] != plan.manifest(a.root)
        or not cfg["amp"]
        or any(
            cfg[k] != getattr(a, k)
            for k in ("size", "eval_size", "sampler", "seed", "batch", "lr")
        )
    ):
        raise ValueError(f"Settings or split differ from {plan.directory}")
    return cfg


def prepare(args, dataset):
    base = options(args, dataset, "none")
    d1_args = arguments(base)
    d1 = build_plan(d1_args)
    if d1.settings["protocol"] != "B1-full4475":
        raise ValueError("Expected Six4475")
    check_baseline(d1_args, d1)
    root = args.out / "six4475"
    d0_dir = root / f"intra-{dataset}" / d1.directory.name
    if not json.loads((d0_dir / "run.json").read_text())["config"]["amp"]:
        raise ValueError("Expected AMP for D0")
    check_record(d1_args, d1)
    refs = [best(folder, d1_args.epochs) for folder in (d0_dir, d1.directory)]
    for ref in refs:
        if not all(0 <= ref[k] <= 1 for k in METRICS):
            raise ValueError("Invalid reference Dice")
    jobs = []
    for code in args.variants:
        opts = base + ["--backbone", code]
        a = arguments(opts)
        p = build_plan(a)
        if p.manifest(a.root) != d1.manifest(a.root) or p.settings["modules"] != "none":
            raise ValueError("D1 split mismatch or ABC enabled")
        directory = p.directory
        action = "new"
        if directory.exists():
            if not all(
                (directory / name).is_file()
                for name in ("run.json", "last.pt", "best.pt")
            ):
                raise FileExistsError(
                    f"Refusing to overwrite incomplete run: {directory}"
                )
            cfg = check_record(a, p)
            if cfg["weights"] != a.weights or cfg["workers"] != a.workers:
                raise ValueError(f"Resume configuration differs: {directory}")
            opts.append("--resume")
            action = "resume"
        print(
            dataset,
            code,
            action,
            "ABC off",
            len(p.train),
            len(p.validation),
            len(p.test),
            directory,
            flush=True,
        )
        jobs.append((opts, p))
    return refs, jobs


def check_weights(jobs, weights):
    for _, plan in jobs:
        net = model_from_plan(plan.settings)
        initialize(net, weights)
        trainable = sum(p.numel() for p in net.parameters() if p.requires_grad)
        print(
            plan.settings["backbone"], "weights OK, trainable:", trainable, flush=True
        )
        del net


def report_row(plan, refs):
    settings = plan.settings
    data = row(plan.directory, "none", settings["epochs"], refs[0])
    for i, ref in enumerate(refs):
        data[f"d{i}_epoch"] = ref["epoch"]
        for k in METRICS:
            data[f"d{i}_{k}"] = ref[k]
            data[f"delta_vs_d{i}_{k}_pp"] = 100 * (data[k] - ref[k])
    for k in METRICS:
        del data["delta_vs_mit_" + k + "_pp"]
    return {"backbone": settings["backbone"], **data}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("datasets/Six4475"))
    parser.add_argument("--out", type=Path, default=Path("runs/plan_b"))
    parser.add_argument(
        "--datasets", nargs="+", choices=["rim", "g1020"], default=["rim", "g1020"]
    )
    parser.add_argument(
        "--variants", nargs="+", type=str.lower, choices=SCREENS, default=list(SCREENS)
    )
    parser.add_argument("--weights", default="dinov2")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--dry-run",
        action="store_true",
        help="Check manifests and both control histories only",
    )
    mode.add_argument(
        "--check-weights",
        action="store_true",
        help="Verify all pretrained states without training",
    )
    args = parser.parse_args()
    if any(len(set(s)) != len(s) for s in (args.variants, args.datasets)):
        parser.error("Duplicate dataset or variant")
    batches = {ds: prepare(args, ds) for ds in args.datasets}
    if args.dry_run:
        return
    if not args.check_weights and not torch.cuda.is_available():
        raise RuntimeError("CUDA required for the experiment queue")
    # Fail on a missing source or bad download before launching the first job.
    check_weights(batches[args.datasets[0]][1], args.weights)
    if args.check_weights:
        return
    output = (
        args.out
        / "six4475"
        / "anatodino_b"
        / "backbones"
        / "summaries"
        / "_".join(args.variants)
    )
    output.mkdir(exist_ok=True, parents=True)
    for dataset, (refs, jobs) in batches.items():
        results = []
        dst = output / f"{dataset}-split1337-seed292.csv"
        for opts, plan in jobs:
            cmd = [
                sys.executable,
                "-u",
                str(Path(__file__).with_name("plan_b.py")),
                *opts,
            ]
            log = output / f"{dataset}-{plan.settings['backbone']}.log"
            with (
                log.open("a", encoding="utf-8") as f,
                subprocess.Popen(
                    cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
                ) as proc,
            ):
                for line in proc.stdout:
                    print(line, end="", flush=True)
                    f.write(line)
                    f.flush()
                if proc.wait():
                    raise subprocess.CalledProcessError(proc.returncode, cmd)
            results.append(report_row(plan, refs))
            tmp = dst.with_suffix(".csv.tmp")
            with tmp.open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=results[0].keys())
                writer.writeheader()
                writer.writerows(results)
            tmp.replace(dst)
            print("Validation:", dst, results[-1], flush=True)


if __name__ == "__main__":
    main()

"""Single-dataset supervised training or pooled-source zero-shot evaluation."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import torch

from evaluate import evaluate
from plan_data import DATASETS, build_plan
from train import fit


def arguments(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--mode", choices=["intra", "zero"], default="intra")
    p.add_argument(
        "--dataset",
        choices=DATASETS,
        help="intra dataset (rim) or zero-shot target (drishti)",
    )
    p.add_argument(
        "--sources",
        choices=DATASETS,
        nargs="+",
        help="zero-shot only, default: all other datasets in Six or DoFE",
    )
    p.add_argument("--patients", type=Path, help="CSV with image,patient_id columns")
    p.add_argument("--out", type=Path, default=Path("runs/plan_b"))
    p.add_argument("--seed", type=int, default=1337)
    p.add_argument("--split-seed", type=int, default=1337)
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--size", type=int, default=256)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--patience", type=int, default=0, help="0 disables early stopping")
    p.add_argument("--model", choices=["mit_b2", "segdino_s"], default="mit_b2")
    p.add_argument("--lr", type=float, help="MiT-B2: 2e-4, SegDINO-S: 1e-4")
    p.add_argument(
        "--weights", help="encoder checkpoint path or random (smoke tests only)"
    )
    p.add_argument("--augment", choices=["none", "flip", "strong"], default="strong")
    for flag in ["amp", "cache", "tta"]:
        p.add_argument("--" + flag, action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--tensorboard", action="store_true")
    p.add_argument("--visuals", type=int, default=4)
    actions = p.add_mutually_exclusive_group()
    actions.add_argument("--resume", action="store_true")
    actions.add_argument(
        "--test", action="store_true", help="only score best.pt on held-out images"
    )
    actions.add_argument(
        "--dry-run", action="store_true", help="inspect partitions without training"
    )
    a = p.parse_args(argv)
    if a.model == "segdino_s":
        from setup_segdino import WEIGHTS

        if a.size % 16 or a.weights == "imagenet":
            p.error("SegDINO-S requires a multiple of 16 and DINOv3 weights")
        if a.weights is None:
            a.weights = WEIGHTS
        if a.lr is None:
            a.lr = 1e-4
    else:
        if a.weights is None:
            a.weights = "imagenet"
        if a.lr is None:
            a.lr = 2e-4
    if (
        min(a.epochs, a.batch) < 1
        or min(a.workers, a.patience, a.visuals) < 0
        or a.size < 32
        or not a.lr > 1e-6
    ):
        p.error("Invalid settings")
    a.target = a.dataset or ("drishti" if a.mode == "zero" else "rim")
    a.sampler = "random"
    a.eval_size = a.size
    return a


def main():
    a = arguments()
    plan = build_plan(a)
    print(plan.directory, plan.settings, flush=True)
    print(
        "train / validation / test:",
        len(plan.train),
        len(plan.validation),
        len(plan.test),
        flush=True,
    )
    if a.dry_run:
        return
    device = "cuda" if torch.cuda.is_available() else "cpu"
    start = perf_counter()
    if a.test:
        evaluate(a, plan.directory / "best.pt", device, plan=plan)
    else:
        fit(a, device, plan=plan)
        history = json.loads((plan.directory / "history.json").read_text())
        best = max(history, key=lambda row: row["mean_dice"])
        print("Best validation:", best, "Test not run. Append --test to evaluate.")
    print(f"Elapsed: {perf_counter() - start:.1f} s")


if __name__ == "__main__":
    main()

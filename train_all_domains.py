"""Run four independent leave-one-domain-out experiments."""

import json

import torch

from evaluate import evaluate
from train import arguments, fit


def main():
    args = arguments()
    if args.test:
        raise ValueError("Use train.py --test for a single checkpoint")
    run(args)


def run(args):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    restart = args.resume
    checkpoints = {}
    for d in range(1, 5):
        args.target = d
        folder = args.out / f"d{d}-seed{args.seed}"
        args.resume = restart and folder.exists()
        checkpoints[d] = fit(args, device)
    scores = {}
    for d, path in checkpoints.items():
        args.target = d
        scores[d] = evaluate(args, path, device)
    means = {}
    for key in scores[1]:
        if key in ("n", "vcdr_valid"):
            continue
        values = [s[key] for s in scores.values()]
        means[key] = sum(values) / 4 if None not in values else None
    result = {
        "domains": scores,
        "macro": means,
        "worst_mean_dice": min(r["mean_dice"] for r in scores.values()),
    }
    (args.out / f"summary-{args.seed}.json").write_text(
        json.dumps(result, indent=2, allow_nan=False)
    )
    print(means)


if __name__ == "__main__":
    main()

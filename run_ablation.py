"""Run controlled four-domain experiments against the original A0 baseline."""

import argparse
from pathlib import Path

from train_all_domains import run

PRESETS = {"A1": (384, "random"), "A2": (512, "random"), "A3": (256, "balanced")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument(
        "--experiments", nargs="+", choices=PRESETS, default=list(PRESETS)
    )
    parser.add_argument("--out", type=Path, default=Path("runs/v11"))
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.epochs < 1 or args.workers < 0:
        parser.error("Invalid epochs or workers")
    for name in dict.fromkeys(args.experiments):
        size, sampler = PRESETS[name]
        print(name, size, sampler, flush=True)
        run(
            argparse.Namespace(
                root=args.root,
                out=args.out / name,
                epochs=args.epochs,
                workers=args.workers,
                seed=args.seed,
                resume=args.resume,
                size=size,
                sampler=sampler,
                eval_size=256,
                batch=4,
                lr=1e-4,
                weights="imagenet",
                amp=True,
                tensorboard=True,
                visuals=8,
            )
        )


if __name__ == "__main__":
    main()

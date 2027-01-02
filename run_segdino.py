"""Compare the first three SegDINO-S validation runs to existing Plan B runs."""

import argparse
import json
import subprocess
import sys

import torch

from plan_b import arguments
from plan_data import build_plan
from setup_segdino import WEIGHTS, check_sources


def check_reference(a, plan, reference):
    previous = json.loads((reference / "run.json").read_text())
    if previous["manifest"] != plan.manifest(a.root):
        raise ValueError(f"Split lists differ from {reference}")
    old = previous["config"]
    shared = plan.settings.copy()
    for key in ("model", "initialization", "segdino_revision", "dinov3_revision"):
        shared.pop(key)
    if old["plan"] != shared or any(
        old[k] != getattr(a, k)
        for k in ("seed", "size", "batch", "eval_size", "sampler")
    ):
        raise ValueError(
            f"Plan, audit hash or training settings differ from {reference}"
        )
    if old["weights"] != "imagenet" or old["lr"] != 2e-4 or not old["amp"]:
        raise ValueError(f"Unexpected MiT-B2 reference configuration in {reference}")


def best(directory):
    rows = json.loads((directory / "history.json").read_text())
    if [row["epoch"] for row in rows] != list(range(1, 51)):
        raise ValueError(f"Incomplete history in {directory}")
    return max(rows, key=lambda row: row["mean_dice"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="verify manifests only")
    mode.add_argument(
        "--check-weights",
        action="store_true",
        help="verify encoder and run one synthetic forward only",
    )
    parser.add_argument(
        "--weights",
        default=WEIGHTS,
        help="official Meta .pth or Facebook HF .safetensors",
    )
    parser.add_argument("--root", default="datasets/Six4475")
    parser.add_argument("--out", default="runs/plan_b")
    args = parser.parse_args()
    if args.weights in ("random", "imagenet"):
        parser.error("Official DINOv3 ViT-S/16 weights required")
    if args.check_weights:
        from segdino import SegDinoS

        model = SegDinoS().eval()
        model.load_pretrained(args.weights)
        with torch.inference_mode():
            outputs = model(torch.zeros(1, 3, 256, 256))
        if outputs.shape != (1, 2, 256, 256) or not torch.isfinite(outputs).all():
            raise RuntimeError("Invalid SegDINO-S forward")
        print("Weight check passed, OC/OD logits:", tuple(outputs.shape))
        return
    jobs = []
    for ds in ("g1020", "origa", "refuge"):
        opts = [
            args.root,
            "--out",
            args.out,
            "--weights",
            args.weights,
            "--model",
            "segdino_s",
            "--dataset",
            ds,
            "--size",
            "256",
            "--batch",
            "8",
            "--seed",
            "292",
            "--split-seed",
            "1337",
            "--epochs",
            "50",
            "--lr",
            "0.0001",
        ]
        a = arguments(opts)
        plan = build_plan(a)
        if plan.settings["protocol"] != "B1-full4475":
            raise ValueError("This comparison requires the full Six4475 protocol")
        reference = a.out / "six4475" / f"intra-{ds}" / "split1337-seed292"
        check_reference(a, plan, reference)
        print(
            ds,
            "matched MiT-B2 splits and audit",
            plan.settings["supervision"],
            flush=True,
        )
        jobs.append((ds, opts, plan.directory, best(reference)))
    if args.dry_run:
        return
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required for the three-run comparison")
    check_sources()
    results = {}
    for ds, opts, directory, baseline in jobs:
        if directory.exists():
            if not (directory / "last.pt").exists():
                raise FileExistsError(f"No last.pt, refusing to overwrite {directory}")
            opts.append("--resume")
        # Separate processes release CUDA allocations and dataset caches between runs.
        subprocess.run([sys.executable, "-u", "plan_b.py", *opts], check=True)
        current = best(directory)
        results[ds] = {
            "mit_b2": baseline,
            "segdino_s": current,
            "delta": {
                k: current[k] - baseline[k] for k in ("oc_dice", "od_dice", "mean_dice")
            },
        }
        print(ds, results[ds], flush=True)
        report = directory.parents[1] / "validation_comparison.json"
        report.write_text(json.dumps(results, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()

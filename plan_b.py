"""Single-dataset supervised training or pooled-source zero-shot evaluation."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import torch

from anatodino import BACKBONES, D7_VARIANTS, PLAIN_DECODERS, VARIANTS
from evaluate import evaluate
from plan_data import DATASETS, build_plan
from train import fit


def arguments(argv=None, *, datasets=DATASETS):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--mode", choices=["intra", "zero"], default="intra")
    p.add_argument(
        "--dataset",
        choices=datasets,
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
    p.add_argument(
        "--model",
        choices=["mit_b2", "mit_b2_abc", "segdino_s", "anatodino_b"],
        default="mit_b2",
    )
    p.add_argument(
        "--backbone",
        type=str.lower,
        choices=BACKBONES,
        help="D2-D5 controls, D6 with optional MDC/RCA/NSSM or plain D7/D8/D9 or d7_abc / d7_abc_v2 / d7_abc_v3 / d7_abc_v4 / d7_abc_v5 / d7_abc_v6 / d7_abc_v7 / d7_abc_v8 / d7_abc_v9 / d7_dwim",
    )
    p.add_argument(
        "--modules",
        type=str.lower,
        choices=VARIANTS,
        help="D1 uses AnatoDINO modules (default abc), D6 uses MDC/RCA/NSSM, d7_abc uses BODConv/CSDA/AS-SSM, "
        "d7_abc_v2 uses ASIM / adaptive upsampling / AMSP, "
        "d7_abc_v3 removes the ASIM residual and blends the two upsampling paths. "
        "d7_abc_v4 uses residual-free ASIM and raw encoder queries without blending. "
        "d7_abc_v5 spatially gates the V2 ASIM residual only. "
        "d7_abc_v6 uses raw encoder queries and adaptive fusion in B. "
        "d7_abc_v7 uses V2 A/B with channel-group scale weights in C. "
        "d7_abc_v8 splits D1 conv2 by task for any V2 module selection. "
        "d7_abc_v9 adds a cup-only residual after shared D1. "
        "d7_dwim replaces V2 ASIM with directional Haar wavelet skips.",
    )
    p.add_argument(
        "--d7-ds",
        type=str.lower,
        choices=("ds1", "ds2", "ds3", "ds4"),
        help="Plain D7 only. Supervise S1 through Sn, default ds4 (historical D7).",
    )
    p.add_argument(
        "--d7-ashs",
        type=str.lower,
        choices=("e1", "e2", "e3", "e4", "e5"),
        help="Native-grid D7 auxiliary targets. Use run_d7_ashs.py to reuse E0.",
    )
    p.add_argument(
        "--check-baseline",
        action="store_true",
        help="require matching MiT-B2 split and audit in the same Plan B output root",
    )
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
    if a.d7_ashs and (
        a.backbone != "d7" or a.d7_ds not in (None, "ds4") or a.size % 32 or a.test
    ):
        p.error("--d7-ashs requires plain D7 DS4, size divisible by 32 and no --test")
    if a.d7_ds and a.backbone != "d7":
        p.error("--d7-ds requires plain --backbone d7 with ABC disabled")
    if a.check_baseline and a.model not in ("mit_b2_abc", "anatodino_b"):
        p.error("--check-baseline is for mit_b2_abc or anatodino_b")
    if a.model != "anatodino_b" and a.modules is not None:
        p.error("--modules requires --model anatodino_b")
    if a.backbone is not None:
        if a.model != "anatodino_b" or (
            a.backbone not in ("d6", *D7_VARIANTS) and a.modules not in (None, "none")
        ):
            p.error(
                "--backbone requires --model anatodino_b, D6 and D7 ABC variants accept modules here"
            )
        if a.weights == "random":
            p.error("D2-D9 require pretrained weights")
        a.modules = a.modules or ("abc" if a.backbone in D7_VARIANTS else "none")
        # V8 and V9 retain their D1 changes even without A/B/C.
        if (
            a.backbone in D7_VARIANTS
            and a.modules == "none"
            and a.backbone not in ("d7_abc_v8", "d7_abc_v9")
        ):
            a.backbone = "d7"
        elif (
            (a.backbone == "d7_abc_v7" and "c" not in a.modules)
            or (a.backbone == "d7_abc_v6" and "b" not in a.modules)
            or (a.backbone in ("d7_abc_v5", "d7_dwim") and "a" not in a.modules)
        ):
            a.backbone = "d7_abc_v2"
        elif a.backbone == "d7_abc_v4" and a.modules not in ("ab", "abc"):
            # The new routing only changes variants containing BOTH A and B.
            a.backbone = "d7_abc_v3" if "a" in a.modules else "d7_abc_v2"
        elif a.backbone == "d7_abc_v3" and a.modules == "c":
            # No A or B changes here. Keep the existing C-only run and metadata.
            a.backbone = "d7_abc_v2"
    if a.backbone in ("d6", *PLAIN_DECODERS):
        if a.weights not in (None, "imagenet"):
            p.error("D6/D7/D8/D9 require ImageNet MiT-B2 only")
        a.weights = "imagenet"
        if a.lr is None:
            a.lr = 2e-4
    elif a.model == "anatodino_b":
        if a.weights == "imagenet":
            p.error("AnatoDINO requires DINOv2 ViT-B/14 weights")
        a.modules = a.modules or "abc"
        a.weights = a.weights or "dinov2"
        if a.lr is None:
            a.lr = 2e-4
    elif a.model == "segdino_s":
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


def check_baseline(a, plan):
    from copy import copy

    ref_args = copy(a)
    ref_args.model = "mit_b2"
    reference = build_plan(ref_args).directory / "run.json"
    old = json.loads(reference.read_text())
    shared = plan.settings.copy()
    for key in (
        "model",
        "head_weights",
        "fusion",
        "initialization",
        "modules",
        "frozen_encoder_sha256",
        "backbone",
        "adaptation",
    ):
        shared.pop(key, None)
    if old["manifest"] != plan.manifest(a.root) or old["config"]["plan"] != shared:
        raise ValueError(f"Split, audit or Plan B protocol differs from {reference}")
    for key in ("size", "seed", "batch", "lr", "weights", "sampler", "eval_size"):
        if key == "weights" and a.model == "anatodino_b":
            # Different pretrained encoders by design. Do not compare random to pretrained.
            if (old["config"][key] == "random") != (a.weights == "random"):
                raise ValueError(
                    "Baseline and variant must use the same initialization regime"
                )
            continue
        if old["config"][key] != getattr(a, key):
            raise ValueError(f"{key} differs from {reference}")
    print(f"Verified MiT-B2 split, audit and protocol: {reference}", flush=True)


def main():
    a = arguments()
    plan = build_plan(a)
    if a.check_baseline:
        check_baseline(a, plan)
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

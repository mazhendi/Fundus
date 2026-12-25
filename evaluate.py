"""Target-domain evaluation, separate from source checkpoint selection."""

import csv
import json

import torch
from torch.utils.data import DataLoader

from fundus_data import ROI, pairs
from metrics import measure, overlay, scale_groups, summarize
from model import model_from_plan, restore_weights


def on_grid(x, size):
    if x.shape[-2:] == (size, size):
        return x
    return torch.nn.functional.interpolate(
        x, size=(size, size), mode="bilinear", align_corners=False
    )


@torch.inference_mode()
def probabilities(model, x, grid, tta):
    """Raw and averaged probabilities before cup/disc multiplication."""
    raw = on_grid(model(x), grid).sigmoid()
    probs = raw.clone()
    if tta:
        for dim in (-1, -2):
            probs += on_grid(model(x.flip(dim)), grid).flip(dim).sigmoid()
        probs /= 3
    if not torch.isfinite(probs).all():
        raise FloatingPointError("Invalid probabilities")
    return raw, probs


@torch.inference_mode()
def predict(model, x, grid, plan=None):
    if plan is None:
        logits = on_grid(model(x), grid)
        if not torch.isfinite(logits).all():
            raise FloatingPointError("Invalid logits")
        return logits >= 0
    _, probs = probabilities(model, x, grid, plan.settings["tta"])
    probs[:, 0] *= probs[:, 1]
    return probs >= 0.5


@torch.inference_mode()
def evaluate(args, checkpoint, device, *, plan=None):
    ck = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if ck["target"] != args.target:
        raise ValueError("Checkpoint target mismatch")
    if plan is not None and (
        ck.get("plan") != plan.settings or ck.get("splits") != plan.manifest(args.root)
    ):
        raise ValueError("Plan B settings or data split mismatch")
    grid = ck.get("eval_size", ck["size"])
    if args.eval_size is not None and args.eval_size != grid:
        raise ValueError("Evaluation grid must match checkpoint validation grid")
    model = model_from_plan(ck.get("plan", {}))
    restore_weights(model, ck, getattr(args, "weights", None))
    model.to(device).eval()
    rows = plan.test if plan else pairs(args.root, args.target, "test")
    data = DataLoader(
        ROI(rows, ck["size"], mask_size=grid, validity=plan.validity if plan else None),
        args.batch,
        num_workers=args.workers,
    )
    folder = checkpoint.parent / (checkpoint.stem + "-test")
    folder.mkdir(exist_ok=True)
    results = []
    for x, y, *flags in data:
        masks = predict(model, x.to(device), grid, plan)
        for image, p, t, valid in zip(
            on_grid(x, grid).numpy(),
            masks.cpu().numpy(),
            y.bool().numpy(),
            flags[0].tolist() if flags else [None] * len(x),
        ):
            idx = len(results)
            path = rows[idx][0]
            name = path.relative_to(args.root).as_posix() if plan else path.name
            results.append(dict(image=name, **measure(p, t, valid)))
            if idx < args.visuals:
                overlay(image, p, t, folder / (f"{idx}-{path.name}" if plan else name))
    with (folder / "images.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=results[0])
        writer.writeheader()
        writer.writerows(results)
    stats = summarize(results)
    report = {
        "target": args.target,
        "epoch": ck["epoch"],
        "size": ck["size"],
        "seed": ck["seed"],
        "metrics": stats,
        "eval_size": grid,
        "sampler": ck.get("sampler", "random"),
    }
    if plan:
        report["plan"] = plan.settings
    (folder / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    (folder / "scale_groups.json").write_text(
        json.dumps(scale_groups(results), indent=2, allow_nan=False)
    )
    print(report, flush=True)
    return stats

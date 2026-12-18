"""Target-domain evaluation, separate from source checkpoint selection."""

import csv
import json

import torch
from torch.utils.data import DataLoader

from fundus_data import ROI, pairs
from metrics import measure, overlay, scale_groups, summarize
from model import Baseline


def on_grid(x, size):
    if x.shape[-2:] == (size, size):
        return x
    return torch.nn.functional.interpolate(
        x, size=(size, size), mode="bilinear", align_corners=False
    )


@torch.inference_mode()
def evaluate(args, checkpoint, device):
    ck = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if ck["target"] != args.target:
        raise ValueError("Checkpoint target mismatch")
    grid = ck.get("eval_size", ck["size"])
    if args.eval_size is not None and args.eval_size != grid:
        raise ValueError("Evaluation grid must match checkpoint validation grid")
    model = Baseline()
    model.load_state_dict(ck["model"])
    model.to(device).eval()
    rows = pairs(args.root, args.target, "test")
    data = DataLoader(
        ROI(rows, ck["size"], mask_size=grid), args.batch, num_workers=args.workers
    )
    folder = checkpoint.parent / (checkpoint.stem + "-test")
    folder.mkdir(exist_ok=True)
    results = []
    for x, y in data:
        logits = on_grid(model(x.to(device)), grid)
        if not torch.isfinite(logits).all():
            raise FloatingPointError("Invalid logits")
        for image, p, t in zip(
            on_grid(x, grid).numpy(), (logits >= 0).cpu().numpy(), y.bool().numpy()
        ):
            idx = len(results)
            name = rows[idx][0].name
            results.append(dict(image=name, **measure(p, t)))
            if idx < args.visuals:
                overlay(image, p, t, folder / name)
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
    (folder / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    (folder / "scale_groups.json").write_text(
        json.dumps(scale_groups(results), indent=2, allow_nan=False)
    )
    print(report, flush=True)
    return stats

"""Target-domain evaluation, separate from source checkpoint selection."""

import csv
import json

import torch
from torch.utils.data import DataLoader

from fundus_data import ROI, pairs
from metrics import measure, overlay, summarize
from model import Baseline


@torch.inference_mode()
def evaluate(args, checkpoint, device):
    ck = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if ck["target"] != args.target:
        raise ValueError("Checkpoint target mismatch")
    model = Baseline()
    model.load_state_dict(ck["model"])
    model.to(device).eval()
    rows = pairs(args.root, args.target, "test")
    data = DataLoader(ROI(rows, ck["size"]), args.batch, num_workers=args.workers)
    folder = checkpoint.parent / (checkpoint.stem + "-test")
    folder.mkdir(exist_ok=True)
    results = []
    for x, y in data:
        logits = model(x.to(device))
        if not torch.isfinite(logits).all():
            raise FloatingPointError("Invalid logits")
        for image, p, t in zip(
            x.numpy(), (logits >= 0).cpu().numpy(), y.bool().numpy()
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
    }
    (folder / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    print(report, flush=True)
    return stats

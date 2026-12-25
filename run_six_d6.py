"""Fill four D6 runs and compare six matched D0/D6 validation cohorts at seed 292."""

import argparse
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from evaluate import probabilities
from fundus_data import ROI
from model import initialize, model_from_plan, restore_weights
from paired_errors import compare_image, report, write_table
from plan_data import grouped_ids
from prepare_six import full_audit
from run_d6 import inspect_run, job_for, launch, result

NEW = ("drishti", "origa", "refuge", "chaksu")
ALL = ("rim", "g1020", *NEW)


def checkpoint(job, rows, *, load=False):
    """Check run/weights correspondence before any prediction."""
    a, plan = job.args, job.plan
    best = max(rows, key=lambda r: r["mean_dice"])
    path = plan.directory / "best.pt"
    ck = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    required = {
        "plan": plan.settings,
        "splits": plan.manifest(a.root),
        "seed": a.seed,
        "target": a.target,
        "epoch": best["epoch"],
        "size": a.size,
        "eval_size": a.eval_size,
    }
    for key, val in required.items():
        if ck.get(key) != val:
            raise ValueError(f"{key} mismatch in {path}")
    if not ck.get("model"):
        raise ValueError(f"Missing model weights in {path}")
    if load:
        net = model_from_plan(plan.settings)
        restore_weights(net, ck, a.weights)
        return net.eval(), best


def prepare(root, out):
    pairs = {}
    for ds in ALL:
        jobs = [job_for(root, out, ds, 292, k) for k in ("d0", "d6")]
        base, candidate = (j.plan for j in jobs)
        if (
            base.settings["protocol"] != "B1-full4475"
            or candidate.settings["backbone"] != "d6"
            or candidate.settings["modules"] != "none"
            or not all(candidate.settings.get(k) == v for k, v in base.settings.items())
            or candidate.manifest(root) != base.manifest(root)
            or candidate.validity != base.validity
        ):
            raise ValueError(f"Unmatched Plan B cohorts for {ds}")
        for job in jobs:
            status, rows = inspect_run(job)
            if status == "reuse":
                checkpoint(job, rows)
            elif job.code != "d6" or ds not in NEW:
                raise ValueError(f"Expected completed reference: {job.plan.directory}")
            print(job.label, status, "validation", len(job.plan.validation), flush=True)
        pairs[ds] = jobs
    return pairs


def verify_dice(records, code, best, tolerance=1e-5):
    for key in ("oc_dice", "od_dice"):
        values = [r[code][key] for r in records if r[code][key] is not None]
        if not values or not np.isclose(
            np.mean(values), best[key], rtol=0, atol=tolerance
        ):
            raise ValueError(
                f"{code} {key} does not reproduce best validation Dice "
                f"({np.mean(values)} vs {best[key]})"
            )


@torch.inference_mode()
def analyze_pair(jobs, groups, device):
    a, p = jobs[0].args, jobs[0].plan
    paths = p.manifest(a.root)["validation"]
    if (
        len(set(paths)) != len(paths)
        or paths != jobs[1].plan.manifest(a.root)["validation"]
    ):
        raise ValueError("Validation order or uniqueness mismatch")
    nets = {}
    expected = {}
    for job in jobs:
        status, rows = inspect_run(job)
        if status != "reuse":
            raise ValueError(f"Incomplete run: {job.label}")
        net, expected[job.code] = checkpoint(job, rows, load=True)
        nets[job.code] = net.to(device)
    # Both models consume the very same tensors, in Plan B validation order.
    dataset = ROI(p.validation, a.size, mask_size=a.eval_size, validity=p.validity)
    records = []
    for x, y, flags in DataLoader(dataset, batch_size=a.batch, shuffle=False):
        batch = x.to(device)
        maps = {}
        for code, model in nets.items():
            raw, tta = probabilities(model, batch, a.eval_size, p.settings["tta"])
            maps[code] = (raw.cpu().numpy(), tta.cpu().numpy())
        for i in range(len(x)):
            path = paths[len(records)]
            record = compare_image(
                x[i].numpy(),
                y[i].bool().numpy(),
                flags[i].tolist(),
                {k: (r[i], t[i]) for k, (r, t) in maps.items()},
            )
            record.update(dataset=a.dataset, image=path, group=groups[path])
            records.append(record)
    counts = p.settings["supervision"]["validation"]
    if (
        len(records),
        sum(r["oc_valid"] for r in records),
        sum(r["od_valid"] for r in records),
    ) != (counts["images"], counts["oc"], counts["od"]):
        raise ValueError(f"Label coverage mismatch: {a.dataset}")
    for code in nets:
        verify_dice(records, code, expected[code])
    print(
        a.dataset, len(records), "pairs; both validation scores reproduced", flush=True
    )
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("datasets/Six4475"))
    parser.add_argument("--out", type=Path, default=Path("runs/plan_b"))
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--dry-run", action="store_true")
    modes.add_argument("--analysis-only", action="store_true")
    args = parser.parse_args()
    pairs = prepare(args.root, args.out)
    pending = [j for ds in NEW for j in pairs[ds][1:] if inspect_run(j)[0] != "reuse"]
    print("D6 jobs pending:", [j.label for j in pending], flush=True)
    if args.dry_run:
        return
    if pending:
        if args.analysis_only:
            parser.error("Training incomplete; --analysis-only will not train.")
        if not torch.cuda.is_available():
            raise RuntimeError("Training requires CUDA")
        net = model_from_plan(pending[0].plan.settings)
        initialize(net, pending[0].args.weights)
        del net
    folder = args.out / "six4475" / "paired_errors_d0_d6" / "split1337-seed292"
    folder.mkdir(parents=True, exist_ok=True)
    for job in pending:
        status, _ = inspect_run(job)
        if status != "reuse":
            launch(job, status, folder)
        status, rows = inspect_run(job)
        if status != "reuse":
            raise RuntimeError(f"Incomplete training: {job.label}")
        checkpoint(job, rows)
    audit = full_audit(args.root, json.loads((args.root / "six.json").read_text()))
    groups = grouped_ids(audit, None)
    records = []
    summary = []
    for jobs in pairs.values():
        records.extend(
            analyze_pair(jobs, groups, "cuda" if torch.cuda.is_available() else "cpu")
        )
        for job in jobs:
            summary.append(result(job, inspect_run(job)[1]))
    dest = folder / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    dest.mkdir()
    write_table(dest / "runs.csv", summary)
    report(records, dest)
    print("Validation only. Results:", dest, flush=True)


if __name__ == "__main__":
    main()

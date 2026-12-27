"""Compare the plain D7 U decoder against completed single-split D6 controls."""

import argparse
import math
from collections import Counter
from datetime import datetime
from pathlib import Path
from statistics import mean

import torch
from torch.utils.data import DataLoader

from evaluate import predict
from fundus_data import ROI
from metrics import measure, summarize
from model import initialize, model_from_plan
from plan_b import check_baseline
from run_anatodino import METRICS
from run_d6 import inspect_run, job_for, launch, result, write
from run_six_d6 import checkpoint

DATASETS = ("g1020", "origa")
EXTRA = ("oc_assd", "od_assd", "oc_hd95", "od_hd95", "vcdr_mae")


def check_pair(control, candidate):
    a, b = control.plan, candidate.plan
    expected = dict(
        a.settings,
        backbone="d7",
        adaptation=dict(
            a.settings["adaptation"], decoder="plain_double_conv_512_256_128_64"
        ),
    )
    if (
        a.settings["protocol"] != "B1-full4475"
        or a.settings["modules"] != "none"
        or a.settings["backbone"] != "d6"
        or b.settings != expected
        or a.manifest(control.args.root) != b.manifest(candidate.args.root)
        or a.validity != b.validity
        or a.directory == b.directory
        or any(
            getattr(control.args, k) != getattr(candidate.args, k)
            for k in (
                "seed",
                "batch",
                "weights",
                "size",
                "eval_size",
                "lr",
                "amp",
                "sampler",
                "cache",
            )
        )
    ):
        raise ValueError(
            f"Unmatched D6/D7 protocol or split for {control.args.dataset}"
        )


def prepare(root, out):
    jobs, counts = [], Counter()
    for ds in DATASETS:
        control, candidate = [
            job_for(root, out, ds, 292, name) for name in ("d6", "d7")
        ]
        check_pair(control, candidate)
        check_baseline(control.args, control.plan)
        for job in (control, candidate):
            status, rows = inspect_run(job)
            if status == "reuse":
                checkpoint(job, rows)
            elif job.code == "d6":
                raise ValueError(f"Missing completed D6 control: {job.plan.directory}")
            counts[status] += 1
            p = job.plan
            print(
                job.label,
                status,
                len(p.train),
                len(p.validation),
                len(p.test),
                flush=True,
            )
            jobs.append(job)
    print("Queue:", dict(counts), flush=True)
    return jobs


@torch.inference_mode()
def validation(job, rows, device):
    """Score only the validation list at the best mean-Dice epoch, with Plan B TTA."""
    a, p = job.args, job.plan
    net, best = checkpoint(job, rows, load=True)
    net.to(device)
    dataset = ROI(p.validation, a.size, mask_size=a.eval_size, validity=p.validity)
    records = []
    for x, truth, flags in DataLoader(dataset, batch_size=a.batch, shuffle=False):
        pred = predict(net, x.to(device), a.eval_size, p).cpu().numpy()
        records.extend(
            measure(y, t, v)
            for y, t, v in zip(pred, truth.bool().numpy(), flags.tolist())
        )
    scores = summarize(records)
    counts = p.settings["supervision"]["validation"]
    if (scores["n"], scores["oc_valid"], scores["od_valid"], scores["paired_n"]) != (
        counts["images"],
        counts["oc"],
        counts["od"],
        counts["paired"],
    ):
        raise ValueError(f"Validation label coverage mismatch for {job.label}")
    if not all(
        math.isclose(scores[k], best[k], abs_tol=1e-5, rel_tol=0) for k in METRICS
    ):
        raise ValueError(f"Validation Dice do not reproduce {job.label}")
    return {
        **result(job, rows),
        **{k: scores[k] for k in ("n", "oc_valid", "od_valid", "vcdr_valid", *EXTRA)},
    }


def compare(rows):
    indexed = {(r["dataset"], r["model"]): r for r in rows}
    if len(rows) != 4 or set(indexed) != {
        (ds, m) for ds in DATASETS for m in ("d6", "d7")
    }:
        raise ValueError("Need both D6 and D7 for each dataset")
    output = []
    for ds in (*DATASETS, "macro"):
        row = {"dataset": ds}
        for k in (*METRICS, *EXTRA):
            for model in ("d6", "d7"):
                cohort = DATASETS if ds == "macro" else [ds]
                vals = [indexed[d, model][k] for d in cohort]
                row[f"{model}_{k}"] = mean(vals) if None not in vals else None
            d6, d7 = row[f"d6_{k}"], row[f"d7_{k}"]
            delta = d7 - d6 if None not in (d6, d7) else None
            if k in METRICS:
                row[f"delta_{k}_pp"] = 100 * delta
            else:
                row[f"delta_{k}"] = delta
        output.append(row)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("datasets/Six4475"))
    parser.add_argument("--out", type=Path, default=Path("runs/plan_b"))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--report-only", action="store_true")
    a = parser.parse_args()
    jobs = prepare(a.root, a.out)
    if a.dry_run:
        return
    pending = [j for j in jobs if j.code == "d7" and inspect_run(j)[0] != "reuse"]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if pending:
        if a.report_only:
            parser.error("D7 training incomplete, --report-only cannot train")
        if device != "cuda":
            raise RuntimeError("Training queue requires CUDA")
        net = model_from_plan(pending[0].plan.settings)
        initialize(net, "imagenet")
        del net
    dest = (
        a.out
        / "six4475"
        / "paired_d6_d7"
        / "split1337-seed292"
        / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    )
    dest.mkdir(parents=True)
    print("Summary directory:", dest, flush=True)
    rows = []
    for job in jobs:
        status, history = inspect_run(job)
        if status != "reuse":
            if job.code != "d7" or a.report_only:
                raise RuntimeError(f"Missing record: {job.label}")
            launch(job, status, dest)
            status, history = inspect_run(job)
            if status != "reuse":
                raise RuntimeError(f"Training incomplete: {job.label}")
        rows.append(validation(job, history, device))
        print("Verified validation:", rows[-1], flush=True)
        write(dest / "runs.csv", rows)
    write(dest / "comparison.csv", compare(rows))
    print("Validation only. Test not run.", dest / "comparison.csv", flush=True)


if __name__ == "__main__":
    main()

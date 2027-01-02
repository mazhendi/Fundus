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


COHORTS = {
    "d7": ("d6", "d7"),
    "d8": ("d6", "d7", "d8"),
    "d9": ("d6", "d7", "d8", "d9"),
}


def check_pair(control, candidate):
    a, b = control.plan, candidate.plan
    if candidate.code == "d7":
        decoder = {"decoder": "plain_double_conv_512_256_128_64"}
    elif candidate.code in ("d8", "d9"):
        decoder = {
            "decoder": "plain_double_conv_512_256_128_64_32",
            "head_strides": [2, 8, 16, 32],
        }
        if candidate.code == "d9":
            decoder["stem"] = "rgb_conv3_s2_16_conv3_s1_16_concat"
    else:
        raise ValueError("Expected a D7, D8 or D9 candidate")
    expected = dict(
        a.settings,
        backbone=candidate.code,
        adaptation={**a.settings["adaptation"], **decoder},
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
            f"Unmatched D6/{candidate.code.upper()} protocol or split for {control.args.dataset}"
        )


def prepare(root, out, target="d7"):
    jobs, counts = [], Counter()
    for ds in DATASETS:
        group = [job_for(root, out, ds, 292, name) for name in COHORTS[target]]
        control = group[0]
        for candidate in group[1:]:
            check_pair(control, candidate)
        check_baseline(control.args, control.plan)
        for job in group:
            status, rows = inspect_run(job)
            if status == "reuse":
                checkpoint(job, rows)
            elif job.code != target:
                raise ValueError(
                    f"Missing completed {job.code.upper()} control: {job.plan.directory}"
                )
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
        **{
            k: scores[k]
            for k in (
                "n",
                "oc_valid",
                "od_valid",
                "vcdr_valid",
                "oc_iou",
                "od_iou",
                *EXTRA,
            )
        },
    }


def compare(rows, target="d7"):
    models = COHORTS[target]
    indexed = {(r["dataset"], r["model"]): r for r in rows}
    if len(rows) != len(indexed) or set(indexed) != {
        (ds, m) for ds in DATASETS for m in models
    }:
        raise ValueError(f"Need one run per dataset and model: {models}")
    output = []
    for ds in (*DATASETS, "macro"):
        row = {"dataset": ds}
        cohort = DATASETS if ds == "macro" else [ds]
        for k in (*METRICS, *EXTRA):
            for model in models:
                vals = [indexed[d, model][k] for d in cohort]
                row[f"{model}_{k}"] = mean(vals) if None not in vals else None
            for ref in models[:-1]:
                baseline, value = row[f"{ref}_{k}"], row[f"{target}_{k}"]
                # Keep the original D7 report schema for existing consumers.
                prefix = "delta" if target == "d7" else f"{target}_minus_{ref}"
                key = f"{prefix}_{k}" + ("_pp" if k in METRICS else "")
                scale = 100 if k in METRICS else 1
                row[key] = (
                    None if None in (baseline, value) else scale * (value - baseline)
                )
        output.append(row)
    return output


def main(target="d7", description=__doc__):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--root", type=Path, default=Path("datasets/Six4475"))
    parser.add_argument("--out", type=Path, default=Path("runs/plan_b"))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--report-only", action="store_true")
    a = parser.parse_args()
    jobs = prepare(a.root, a.out, target)
    if a.dry_run:
        return
    pending = [j for j in jobs if j.code == target and inspect_run(j)[0] != "reuse"]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if pending:
        if a.report_only:
            parser.error(
                f"{target.upper()} training incomplete, --report-only cannot train"
            )
        if device != "cuda":
            raise RuntimeError("Training queue requires CUDA")
        net = model_from_plan(pending[0].plan.settings)
        initialize(net, "imagenet")
        del net
    dest = (
        a.out
        / "six4475"
        / ("paired_" + "_".join(COHORTS[target]))
        / "split1337-seed292"
        / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    )
    dest.mkdir(parents=True)
    print("Summary directory:", dest, flush=True)
    rows = []
    for job in jobs:
        status, history = inspect_run(job)
        if status != "reuse":
            if job.code != target or a.report_only:
                raise RuntimeError(f"Missing record: {job.label}")
            launch(job, status, dest)
            status, history = inspect_run(job)
            if status != "reuse":
                raise RuntimeError(f"Training incomplete: {job.label}")
        rows.append(validation(job, history, device))
        print("Verified validation:", rows[-1], flush=True)
        write(dest / "runs.csv", rows)
    write(dest / "comparison.csv", compare(rows, target))
    print("Validation only. Test not run.", dest / "comparison.csv", flush=True)


if __name__ == "__main__":
    main()

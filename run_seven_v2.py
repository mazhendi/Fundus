"""Run only D7 V2 ABC with Adam 1e-4 across seven datasets. Validation only."""

import argparse
import fcntl
from collections import Counter
from pathlib import Path
from statistics import mean, stdev

import torch

from mihi_data import SIZES
from nas_queue import Queue, cached
from plan_b import arguments
from plan_data import S11, build_plan
from run_abc_nas import freeze
from run_abc_search import digest
from run_d6 import Job, write
from run_mihi import METRICS, mihi_jobs, status, training_options

MODEL = "d7_abc_v2"
PAPER = ("drishti", "rim", "refuge", "origa", "gamma")
EXTRA = ("g1020", "chaksu")
EXPECTED = {
    (ds, i) for ds in PAPER + EXTRA for i in range(1, 6 if ds == "refuge" else 2)
}


def supplemental_job(args, ds):
    # Plan B handles partial labels (notably disc-only G1020) and duplicates.
    opts = training_options(args.root, args.dest / "supplement" / "e1", ds, MODEL, 1e-4)
    a = arguments(opts)
    p = build_plan(a)
    manifest = p.manifest(a.root)
    if ds not in EXTRA or p.settings["protocol"] != "B1-full4475" or p.validity is None:
        raise ValueError("Expected Six4475 with per-structure validity")
    p.settings.update(
        optimizer="adam",
        lr=a.lr,
        weight_decay=1e-4,
        repeat=1,
        experiment="e1",
        split_sha256=digest(manifest),
    )
    freeze(
        args.dest / "splits" / f"s11-{ds}.json",
        {"audit_sha256": p.settings["audit_sha256"], "manifest": manifest},
    )
    return Job(MODEL, opts, a, p)


def check(job):
    a, p = job.args, job.plan
    s = p.settings
    sizes = (len(p.train), len(p.validation), len(p.test))
    if sizes != (SIZES[a.dataset] if a.dataset in PAPER else S11[a.dataset]):
        raise ValueError(f"Unexpected split for {job.label}")
    fixed = {
        "model": "anatodino_b",
        "backbone": MODEL,
        "modules": "abc",
        "weights": "imagenet",
        "lr": 1e-4,
        "epochs": 50,
        "seed": 292,
        "split_seed": 1337,
        "batch": 8,
        "size": 256,
        "test": False,
        "amp": True,
        "augment": "strong",
        "cache": True,
        "tta": True,
        "patience": 0,
    }
    recipe = {
        "experiment": "e1",
        "optimizer": "adam",
        "lr": 1e-4,
        "weight_decay": 1e-4,
        "backbone": MODEL,
        "modules": "abc",
        "head_weights": [8, 4, 2, 1],
        "eta_min": 1e-6,
        "clip_norm": 1.0,
        "split_sha256": digest(p.manifest(a.root)),
    }
    if (
        job.code != MODEL
        or any(getattr(a, k) != v for k, v in fixed.items())
        or any(s.get(k) != v for k, v in recipe.items())
    ):
        raise ValueError(f"Expected fixed E1 V2 ABC protocol for {job.label}")
    state = status(job)
    if cached(job) is not None:
        state = "cached"
    v = s["supervision"]["validation"]
    print(
        job.label,
        "repeat",
        s["repeat"],
        state,
        "split",
        sizes,
        "val OC/OD",
        v["oc"],
        v["od"],
        flush=True,
    )
    return state


def prepare(args):
    if not (args.gamma_root / "gamma.json").is_file():
        raise FileNotFoundError(
            "Prepare GAMMA first with python prepare_mihi_gamma.py --dest "
            + str(args.gamma_root)
        )
    jobs = list(mihi_jobs(args, (MODEL,)))
    jobs.extend(supplemental_job(args, ds) for ds in EXTRA)
    if (
        {(j.args.dataset, j.plan.settings["repeat"]) for j in jobs} != EXPECTED
        or len(jobs) != len(EXPECTED)
        or len({j.plan.directory for j in jobs}) != len(jobs)
    ):
        raise ValueError("Expected eleven distinct jobs across seven datasets")
    counts = Counter(check(j) for j in jobs)
    print("V2 ABC only, E1, validation only", len(jobs), dict(counts), flush=True)
    # Start larger training sets early to reduce the tail of the parallel queue.
    return sorted(jobs, key=lambda j: len(j.plan.train), reverse=True), counts


def summarize(rows):
    if (
        len(rows) != len(EXPECTED)
        or {(r["dataset"], r["repeat"]) for r in rows} != EXPECTED
    ):
        raise ValueError("Missing or duplicated validation results")

    def stats(name, group, fn=mean):
        return {"dataset": name, **{k: fn(r[k] for r in group) for k in METRICS}}

    by = {ds: [r for r in rows if r["dataset"] == ds] for ds in PAPER + EXTRA}
    avgs = {ds: stats(ds, group) for ds, group in by.items()}
    return [
        *avgs.values(),
        stats("refuge_sd", by["refuge"], stdev),
        stats("mihi5_macro", [avgs[ds] for ds in PAPER]),
        stats("s11_extra_macro", [avgs[ds] for ds in EXTRA]),
        stats("all7_macro", avgs.values()),
    ]


def run(args):
    jobs, counts = prepare(args)
    if args.dry_run:
        return
    if counts["cached"] != len(jobs) and not torch.cuda.is_available():
        raise RuntimeError("CUDA required for pending training or validation")
    out = args.dest / "reports" / "v2_abc_only_e1_seven"
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for j, r in zip(jobs, Queue(args).run(jobs), strict=True):
        s = j.plan.settings
        if r["model"] != MODEL or r["dataset"] != j.args.dataset or r["epochs"] != 50:
            raise ValueError(f"Unexpected score for {j.label}")
        rows.append(
            {
                **r,
                **{
                    k: s[k]
                    for k in (
                        "protocol",
                        "experiment",
                        "optimizer",
                        "lr",
                        "repeat",
                        "split_sha256",
                    )
                },
            }
        )
    summary = summarize(rows)
    write(out / "runs.csv", rows)
    write(out / "summary.csv", summary)
    print((out / "summary.csv").read_text(), flush=True)
    print("Validation reports", out, "Test not run", flush=True)


def arguments_for_queue(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("datasets/Six4475"))
    p.add_argument("--gamma-root", type=Path, default=Path("datasets/MiHiGamma"))
    p.add_argument("--dest", type=Path, default=Path("runs/plan_b/mihi_optimizer"))
    p.add_argument("--dry-run", action="store_true")
    p.add_argument(
        "--max-parallel",
        type=int,
        choices=range(1, 5),
        default=4,
        help="Upper bound for automatic GPU calibration. Use 1 for serial execution.",
    )
    p.set_defaults(datasets=PAPER, experiments=("e1",))
    args = p.parse_args(argv)
    args.parallel = "1" if args.max_parallel == 1 else "auto"
    return args


def main():
    args = arguments_for_queue()
    args.dest.mkdir(parents=True, exist_ok=True)
    with (args.dest / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args)


if __name__ == "__main__":
    main()

"""ASHS E0-E5. E0 is always a verified historical DS4 run, never a new job."""

import argparse
from pathlib import Path

from d7_ashs import NEW, protocol
from plan_b import arguments
from plan_data import build_plan
from run_anatodino import METRICS
from run_d6 import Job, write
from run_d7 import DATASETS, EXTRA
from run_d7_abc import comparison, prepare_matched, run_matched


def variant_job(control, variant):
    ref = control.plan
    if (
        control.code != "d7"
        or ref.settings["backbone"] != "d7"
        or ref.settings["modules"] != "none"
        or ref.settings["head_weights"] != [8, 4, 2, 1]
        or "ashs" in ref.settings["adaptation"]
    ):
        raise ValueError("Expected original D7 DS4 as E0")
    expected = dict(
        ref.settings,
        adaptation=dict(ref.settings["adaptation"], ashs=protocol(variant)),
    )
    opts = control.opts + ["--d7-ashs", variant]
    a = arguments(opts)
    plan = build_plan(a)
    if (
        plan.settings != expected
        or vars(a) != dict(vars(control.args), d7_ashs=variant)
        or plan.manifest(a.root) != ref.manifest(a.root)
        or plan.validity != ref.validity
        or plan.directory == ref.directory
        or a.test
    ):
        raise ValueError(f"Unmatched ASHS protocol: {a.dataset}/{variant}")
    return Job("d7_" + variant, opts, a, plan)


def prepare(root, out, datasets=DATASETS, variants=NEW):
    return prepare_matched(root, out, datasets, variants, variant_job)


def incremental(rows, datasets, variants):
    """Report only consecutive steps present in this selection, even if reordered."""
    scores = comparison(rows, datasets, variants)
    index = {(r["dataset"], r["model"]): r for r in scores}
    changes = []
    for row in scores:
        ds, code = row["dataset"], row["model"]
        step = NEW.index(code.removeprefix("d7_"))
        prev = "d7_" + NEW[step - 1] if step else "d7"
        if step and (ds, prev) not in index:
            continue
        change = {"dataset": ds, "model": code, "reference": prev}
        for metric in (*METRICS, *EXTRA):
            old = index[ds, prev][metric] if step else row["d7_" + metric]
            new = row[metric]
            dice = metric in METRICS
            change["delta_" + metric + ("_pp" if dice else "")] = (
                None if None in (new, old) else (new - old) * (100 if dice else 1)
            )
        changes.append(change)
    return changes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("datasets/Six4475"))
    parser.add_argument("--out", type=Path, default=Path("runs/plan_b"))
    parser.add_argument(
        "--datasets", nargs="+", choices=DATASETS, type=str.lower, default=DATASETS
    )
    parser.add_argument(
        "--variants",
        nargs="+",
        choices=("e0", *NEW),
        type=str.lower,
        default=NEW,
        help="E0 is included automatically. E0 alone only verifies controls.",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--report-only", action="store_true")
    a = parser.parse_args()
    if any(len(set(items)) != len(items) for items in (a.datasets, a.variants)):
        parser.error("Repeated datasets or variants")
    a.variants = tuple(v for v in a.variants if v != "e0")
    print("E0 = D7 DS4 (reuse only). ASHS with ABC off. Validation only.")
    jobs = prepare(a.root, a.out, a.datasets, a.variants)
    report = run_matched(a, jobs, "d7_ashs")
    if report:
        dest, rows = report
        changes = incremental(rows, a.datasets, a.variants)
        if changes:
            write(dest / "incremental.csv", changes)


if __name__ == "__main__":
    main()

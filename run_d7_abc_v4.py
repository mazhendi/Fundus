"""D7 v4 raw-query AB and ABC versus completed D7, v2 and v3 controls."""

import argparse
from functools import partial
from pathlib import Path

from d7_abc_v4 import adaptation
from run_d6 import write
from run_d7 import DATASETS
from run_d7_abc import comparison, prepare_matched, run_matched
from run_d7_abc import variant_job as matched_variant
from run_d7_abc_v3 import make_job as historical_job

BACKBONE = "d7_abc_v4"
DEFAULT = ("ab", "abc")
CONTROLS = ("v3_a", "v2_b", "v2_c", "v2_ab", "v2_abc", "v3_ab", "v3_abc")
LABELS = (*CONTROLS, "v4_ab", "v4_abc")
REUSE_ONLY = frozenset("d7_" + code for code in CONTROLS)
variant_job = partial(
    matched_variant, backbone=BACKBONE, describe=adaptation, prefix="v4_"
)


def make_job(control, label):
    if label in CONTROLS:
        return historical_job(control, label)
    if label in ("v4_ab", "v4_abc"):
        return variant_job(control, label.removeprefix("v4_"))
    raise ValueError(f"Unexpected V4 comparison label: {label}")


def contrasts(rows, datasets):
    # Include the effect of adding C to V4 AB, separately from comparisons
    # across generations. V2/V3 comparisons change more than the Query input.
    pairs = [
        ("v4_" + variant, parent + "_" + variant)
        for variant in DEFAULT
        for parent in ("v2", "v3")
    ]
    pairs.extend([("v4_ab", "v3_a"), ("v4_ab", "v2_b"), ("v4_abc", "v4_ab")])
    output = []
    for target, control in pairs:
        reference = "d7_" + control
        pair = [r for r in rows if r["model"] in (reference, "d7_" + target)]
        for row in comparison(
            pair, datasets, [target], reference=reference, include_iou=True
        ):
            values = {k.replace(reference + "_", "ref_"): v for k, v in row.items()}
            output.append(dict(reference=reference, **values))
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("datasets/Six4475"))
    parser.add_argument("--out", type=Path, default=Path("runs/plan_b"))
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=DATASETS)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    if len(set(args.datasets)) != len(args.datasets):
        parser.error("Repeated datasets")
    args.variants = LABELS
    jobs = prepare_matched(
        args.root, args.out, args.datasets, LABELS, make_job, reuse_only=REUSE_ONLY
    )
    report = run_matched(args, jobs, BACKBONE, reuse_only=REUSE_ONLY, include_iou=True)
    if report:
        dest, rows = report
        write(dest / "contrasts.csv", contrasts(rows, args.datasets))
        print("V4 paired comparisons:", dest / "contrasts.csv", flush=True)


if __name__ == "__main__":
    main()

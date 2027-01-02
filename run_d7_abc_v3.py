"""Compare D7 v3 with original D7 and each matching v2 model, validation only."""

import argparse
from functools import partial
from pathlib import Path

from d7_abc_v3 import adaptation
from run_d6 import write
from run_d7 import DATASETS
from run_d7_abc import comparison, prepare_matched, run_matched
from run_d7_abc import variant_job as matched_variant
from run_d7_abc_v2 import variant_job as v2_job

BACKBONE = "d7_abc_v3"
DEFAULT = ("a", "b", "ab", "abc")
CHOICES = (*DEFAULT, "ac", "bc")
variant_job = partial(
    matched_variant, backbone=BACKBONE, describe=adaptation, prefix="v3_"
)


def make_job(control, label):
    family, variant = label.split("_")
    if family == "v2":
        return v2_job(control, variant)
    if family == "v3" and variant in CHOICES:
        return variant_job(control, variant)
    raise ValueError(f"Unexpected comparison label: {label}")


def queue_labels(variants):
    # C is unchanged and needs no retraining. Include it when comparing a
    # variant that contains C. Both generations are evaluated on the same images.
    controls = ["v2_" + v for v in variants]
    if any("c" in v for v in variants):
        controls.append("v2_c")
    labels = controls + ["v3_" + v for v in variants]
    return labels, {"d7_" + v for v in controls}


def paired_versions(rows, datasets, variants):
    output = []
    for v in variants:
        pair = [r for r in rows if r["model"] in ("d7_v2_" + v, "d7_v3_" + v)]
        for row in comparison(
            pair, datasets, ["v3_" + v], reference="d7_v2_" + v, include_iou=True
        ):
            # Same column names for all variants in the CSV.
            output.append(
                {
                    key.replace("d7_v2_" + v + "_", "v2_"): value
                    for key, value in row.items()
                }
            )
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("datasets/Six4475"))
    parser.add_argument("--out", type=Path, default=Path("runs/plan_b"))
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=DATASETS)
    parser.add_argument(
        "--variants", nargs="+", type=str.lower, choices=CHOICES, default=DEFAULT
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--report-only", action="store_true")
    a = parser.parse_args()
    if any(len(set(items)) != len(items) for items in (a.datasets, a.variants)):
        parser.error("Repeated datasets or variants")
    requested = a.variants
    a.variants, reuse_only = queue_labels(requested)
    jobs = prepare_matched(
        a.root, a.out, a.datasets, a.variants, make_job, reuse_only=reuse_only
    )
    report = run_matched(a, jobs, BACKBONE, reuse_only=reuse_only, include_iou=True)
    if report:
        dest, rows = report
        write(dest / "vs_v2.csv", paired_versions(rows, a.datasets, requested))
        print("V3 minus matching V2:", dest / "vs_v2.csv", flush=True)


if __name__ == "__main__":
    main()

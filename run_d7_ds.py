"""Matched supervision-depth ablations on plain D7. Historical D7 is DS4."""

import argparse
from pathlib import Path

from plan_b import arguments
from plan_data import build_plan
from run_d6 import Job
from run_d7 import DATASETS
from run_d7_abc import prepare_matched, run_matched

NEW = ("ds1", "ds2", "ds3")


def variant_job(control, variant):
    ref = control.plan
    if (
        variant not in NEW
        or control.code != "d7"
        or ref.settings["backbone"] != "d7"
        or ref.settings["modules"] != "none"
        or ref.settings["head_weights"] != [8, 4, 2, 1]
    ):
        raise ValueError("Expected original DS4 D7 control and a DS1-DS3 variant")
    opts = control.opts + ["--d7-ds", variant]
    a = arguments(opts)
    plan = build_plan(a)
    depth = NEW.index(variant) + 1
    expected = dict(ref.settings, head_weights=[8, 4, 2][:depth])
    if (
        plan.settings != expected
        or vars(a) != dict(vars(control.args), d7_ds=variant)
        or plan.manifest(a.root) != ref.manifest(a.root)
        or plan.validity != ref.validity
        or plan.directory == ref.directory
        or a.test
    ):
        raise ValueError(f"Unmatched D7 supervision protocol: {a.dataset}/{variant}")
    return Job("d7_" + variant, opts, a, plan)


def prepare(root, out):
    return prepare_matched(root, out, DATASETS, NEW, variant_job)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("datasets/Six4475"))
    parser.add_argument("--out", type=Path, default=Path("runs/plan_b"))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--report-only", action="store_true")
    parser.set_defaults(datasets=DATASETS, variants=NEW)
    a = parser.parse_args()
    print("D7 = DS4 (reuse only). ABC off. Train DS1, DS2, DS3. Validation only.")
    jobs = prepare(a.root, a.out)
    run_matched(a, jobs, "d7_ds")


if __name__ == "__main__":
    main()

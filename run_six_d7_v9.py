"""Screen only V9 ABC against 48 D7/V2 controls and six V8 ABC runs."""

import run_six_d7_v8 as v8
from d7_abc_v9 import adaptation
from d7_screen import FOUR, parse_args, rank_candidate, run_screen
from run_d7_abc import prepare_matched, variant_job
from run_six_d7_v2 import DATASETS

__all__ = ["FOUR", "make_job", "run", "tables"]

BACKBONE = "d7_abc_v9"
CANDIDATE = "d7_v9_abc"
EXTRA_CONTROLS = (v8.CANDIDATE,)
CONTROLS = v8.ALL_MODELS
ALL_MODELS = (*CONTROLS, CANDIDATE)


def make_job(control, label):
    if label != "v9_abc":
        return v8.make_job(control, label)
    return variant_job(
        control, "abc", backbone=BACKBONE, describe=adaptation, prefix="v9_"
    )


def tables(rows):
    return rank_candidate(rows, CANDIDATE, extra_controls=EXTRA_CONTROLS)


def run(args):
    args.datasets = DATASETS
    args.variants = (*v8.LABELS, "v8_abc", "v9_abc")
    jobs = prepare_matched(
        args.root, args.out, DATASETS, args.variants, make_job, reuse_only=CONTROLS
    )
    run_screen(args, jobs, BACKBONE, CANDIDATE, extra_controls=EXTRA_CONTROLS)


if __name__ == "__main__":
    run(parse_args(__doc__))

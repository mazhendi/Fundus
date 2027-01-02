"""Screen only V7 ABC against all 48 read-only D7/V2 validation controls."""

from d7_abc_v7 import adaptation
from d7_screen import FOUR, parse_args, rank_candidate, run_screen
from run_d7_abc import prepare_matched, variant_job
from run_d7_abc_v2 import variant_job as v2_job
from run_six_d7_v2 import DATASETS, LABELS, MODELS

__all__ = ["FOUR", "make_job", "run", "tables"]

BACKBONE = "d7_abc_v7"
CANDIDATE = "d7_v7_abc"
ALL_MODELS = (*MODELS, CANDIDATE)


def make_job(control, label):
    if label in LABELS:
        return v2_job(control, label.removeprefix("v2_"))
    if label != "v7_abc":
        raise ValueError("Only V7 ABC can be trained in this screen")
    return variant_job(
        control, "abc", backbone=BACKBONE, describe=adaptation, prefix="v7_"
    )


def tables(rows):
    return rank_candidate(rows, CANDIDATE)


def run(args):
    args.datasets = DATASETS
    args.variants = (*LABELS, "v7_abc")
    jobs = prepare_matched(
        args.root, args.out, DATASETS, args.variants, make_job, reuse_only=MODELS
    )
    run_screen(args, jobs, BACKBONE, CANDIDATE)


def main():
    run(parse_args(__doc__))


if __name__ == "__main__":
    main()

"""D7 v2 ASIM / adaptive upsampling / AMSP ablations against historical D7 DS4."""

from functools import partial

from d7_abc_v2 import adaptation
from run_d7 import DATASETS
from run_d7_abc import DEFAULT, prepare_matched, run_cli
from run_d7_abc import variant_job as matched_variant

BACKBONE = "d7_abc_v2"
PREFIX = "v2_"
variant_job = partial(
    matched_variant, backbone=BACKBONE, describe=adaptation, prefix=PREFIX
)


def prepare(root, out, datasets=DATASETS, variants=DEFAULT):
    return prepare_matched(root, out, datasets, variants, variant_job)


def main():
    run_cli(__doc__, BACKBONE, prepare, PREFIX)


if __name__ == "__main__":
    main()

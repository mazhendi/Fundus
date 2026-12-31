"""Screen only V5 ABC against all 48 read-only D7/V2 validation controls."""

import argparse
from pathlib import Path
from statistics import mean

from d7_abc_v5 import adaptation
from run_d6 import write
from run_d7_abc import prepare_matched, run_matched, variant_job
from run_d7_abc_v2 import variant_job as v2_job
from run_six_d7_v2 import DATASETS, LABELS, MODELS

BACKBONE = "d7_abc_v5"
CANDIDATE = "d7_v5_abc"
TOL = 1e-12
FOUR = ("oc_dice", "oc_iou", "od_dice", "od_iou")
ALL_MODELS = (*MODELS, CANDIDATE)


def make_job(control, label):
    if label in LABELS:
        return v2_job(control, label.removeprefix("v2_"))
    if label != "v5_abc":
        raise ValueError("Only V5 ABC can be trained in this screen")
    return variant_job(
        control, "abc", backbone=BACKBONE, describe=adaptation, prefix="v5_"
    )


def tables(rows):
    """Rank unrounded metrics separately. Macro ranks compare model-wise means."""
    index = {(r["dataset"], r["model"]): r for r in rows}
    if len(rows) != len(index) or set(index) != {
        (d, m) for d in DATASETS for m in ALL_MODELS
    }:
        raise ValueError("Expected exactly 54 distinct dataset/model results")
    for row in rows:
        if any(row[k] is None or not 0 <= row[k] <= 1 for k in FOUR):
            raise ValueError(f"Invalid score for {row['dataset']}/{row['model']}")
    scores, gaps, wins = [], [], []
    for ds in (*DATASETS, "macro_six"):
        cohort = DATASETS if ds == "macro_six" else (ds,)
        values = {
            m: {k: mean(index[d, m][k] for d in cohort) for k in FOUR}
            for m in ALL_MODELS
        }
        scores.extend(dict(dataset=ds, model=m, **v) for m, v in values.items())
        first = tied = 0
        for k in FOUR:
            x = values[CANDIDATE][k]
            best = max(values[m][k] for m in MODELS)

            # Ignore floating-point noise only, never the printed rounding.
            rank = 1 + sum(values[m][k] - x > TOL for m in MODELS)
            status = (
                "behind" if rank > 1 else "tie" if abs(best - x) <= TOL else "first"
            )
            first += status == "first"
            tied += status == "tie"
            gaps.append(
                {
                    "dataset": ds,
                    "metric": k,
                    "v5_abc": x,
                    "rank": rank,
                    "status": status,
                    "historical_best": best,
                    "leaders": "|".join(
                        m for m in MODELS if best - values[m][k] <= TOL
                    ),
                    "vs_best_pp": 100 * (x - best),
                    "vs_d7_pp": 100 * (x - values["d7"][k]),
                    "vs_v2_abc_pp": 100 * (x - values["d7_v2_abc"][k]),
                }
            )
        wins.append(
            {
                "dataset": ds,
                "strict_first": first,
                "tied_first": tied,
                "all_four_strict": first == 4,
                "all_four_including_ties": first + tied == 4,
            }
        )
    return scores, gaps, wins


def run(args):
    args.datasets = DATASETS
    args.variants = (*LABELS, "v5_abc")
    jobs = prepare_matched(
        args.root, args.out, DATASETS, args.variants, make_job, reuse_only=MODELS
    )
    if len(jobs) != 54 or len({j.plan.directory for j in jobs}) != 54:
        raise ValueError("Expected 54 separate run directories")
    if args.dry_run:
        return
    dest, rows = run_matched(
        args, jobs, BACKBONE + "_six", reuse_only=MODELS, include_iou=True
    )
    scores, gaps, wins = tables(rows)
    write(dest / "four_metrics.csv", scores)
    write(dest / "vs_best.csv", gaps)
    write(dest / "wins.csv", wins)
    for key in ("all_four_strict", "all_four_including_ties"):
        passed = [r["dataset"] for r in wins if r["dataset"] in DATASETS and r[key]]
        print(key, f"{len(passed)}/6", passed, "macro_six:", wins[-1][key])
    print("V5 ABC screen complete. Validation only. Test not run.", dest, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("datasets/Six4475"))
    parser.add_argument("--out", type=Path, default=Path("runs/plan_b"))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--report-only", action="store_true")
    run(parser.parse_args())


if __name__ == "__main__":
    main()

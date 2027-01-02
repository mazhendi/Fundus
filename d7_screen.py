"""Compare one ABC candidate to fixed historical controls on each dataset."""

import argparse
from collections import Counter
from pathlib import Path
from statistics import mean

from run_d6 import write
from run_d7_abc import run_matched
from run_six_d7_v2 import DATASETS, MODELS

TOL = 1e-12
FOUR = ("oc_dice", "oc_iou", "od_dice", "od_iou")


def rank_candidate(rows, candidate, *, extra_controls=()):
    """Rank unrounded metrics separately. Macro ranks compare model-wise means."""
    controls = (*MODELS, *extra_controls)
    index = {(r["dataset"], r["model"]): r for r in rows}
    if len(rows) != len(index) or set(index) != {
        (d, m) for d in DATASETS for m in (*controls, candidate)
    }:
        count = len(DATASETS) * (len(controls) + 1)
        raise ValueError(f"Expected exactly {count} distinct dataset/model results")
    for row in rows:
        if any(row[k] is None or not 0 <= row[k] <= 1 for k in FOUR):
            raise ValueError(f"Invalid score for {row['dataset']}/{row['model']}")
    scores, gaps, wins = [], [], []
    for ds in (*DATASETS, "macro_six"):
        cohort = DATASETS if ds == "macro_six" else (ds,)
        values = {
            m: {k: mean(index[d, m][k] for d in cohort) for k in FOUR}
            for m in (*controls, candidate)
        }
        scores.extend(dict(dataset=ds, model=m, **v) for m, v in values.items())
        first = tied = 0
        for k in FOUR:
            x = values[candidate][k]
            best = max(values[m][k] for m in controls)

            # Ignore floating-point noise only, never the printed rounding.
            rank = 1 + sum(values[m][k] - x > TOL for m in controls)
            status = (
                "behind" if rank > 1 else "tie" if abs(best - x) <= TOL else "first"
            )
            first += status == "first"
            tied += status == "tie"
            gaps.append(
                {
                    "dataset": ds,
                    "metric": k,
                    candidate.removeprefix("d7_"): x,
                    "rank": rank,
                    "status": status,
                    "historical_best": best,
                    "leaders": "|".join(
                        m for m in controls if best - values[m][k] <= TOL
                    ),
                    "vs_best_pp": 100 * (x - best),
                    "vs_d7_pp": 100 * (x - values["d7"][k]),
                    "vs_v2_abc_pp": 100 * (x - values["d7_v2_abc"][k]),
                    **{
                        "vs_" + m.removeprefix("d7_") + "_pp": 100 * (x - values[m][k])
                        for m in extra_controls
                    },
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


def run_screen(args, jobs, backbone, candidate, *, extra_controls=()):
    controls = (*MODELS, *extra_controls)
    count = len(DATASETS) * (len(controls) + 1)
    if len(jobs) != count or len({j.plan.directory for j in jobs}) != count:
        raise ValueError(f"Expected {count} separate run directories")
    expected = {code: len(DATASETS) for code in (*controls, candidate)}
    if Counter(job.code for job in jobs) != expected:
        raise ValueError("Expected each control and ABC candidate once per dataset")
    if args.dry_run:
        return
    dest, rows = run_matched(
        args, jobs, backbone + "_six", reuse_only=controls, include_iou=True
    )
    scores, gaps, wins = rank_candidate(rows, candidate, extra_controls=extra_controls)
    write(dest / "four_metrics.csv", scores)
    write(dest / "vs_best.csv", gaps)
    write(dest / "wins.csv", wins)
    for key in ("all_four_strict", "all_four_including_ties"):
        passed = [r["dataset"] for r in wins if r["dataset"] in DATASETS and r[key]]
        print(key, f"{len(passed)}/6", passed, "macro_six:", wins[-1][key])
    print(
        candidate, "screen complete. Validation only. Test not run.", dest, flush=True
    )


def parse_args(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--root", type=Path, default=Path("datasets/Six4475"))
    parser.add_argument("--out", type=Path, default=Path("runs/plan_b"))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--report-only", action="store_true")
    return parser.parse_args()

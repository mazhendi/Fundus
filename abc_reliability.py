"""Replay original best-so-far checkpoint selection. Histories contain Dice only."""

from statistics import mean

from scipy.stats import spearmanr

from run_six_d7_v2 import DATASETS, MODELS, SCREEN

CUTS = (10, 15, 20, 25, 30, 35, 40)
REFERENCE = "d7_v2_abc"


def balance(values, reference):
    """Reward joint gains over ABC and penalize a loss in either structure."""
    deltas = [100 * (x - y) for x, y in zip(values, reference, strict=True)]
    mid = len(deltas) // 2
    return (mean(deltas) + min(mean(deltas[:mid]), mean(deltas[mid:]))) / 2


def prefix(histories, datasets, cap):
    # Each library has its own best checkpoint. Never mix heads/epochs.
    values = {}
    for code in MODELS:
        rows = [
            max(histories[d, code][:cap], key=lambda r: r["mean_dice"])
            for d in datasets
        ]
        values[code] = [mean(r[k] for r in rows) for k in ("oc_dice", "od_dice")]
    return {
        "oc": [v[0] for v in values.values()],
        "od": [v[1] for v in values.values()],
        "mean": [mean(v) for v in values.values()],
        "balanced": [balance(v, values[REFERENCE]) for v in values.values()],
    }


def evaluate_rank(early, final):
    # Count ties at the cutoff pessimistically. Flat curves cannot pass.
    if min(len(set(early)), len(set(final))) < 2:
        rho = 0.0
    else:
        rho = float(spearmanr(early, final).statistic)
    winners = [i for i, x in enumerate(final) if x == max(final)]
    ranks = [sum(y >= early[i] for y in early) for i in winners]
    return {
        "rho": rho,
        "winner_rank": max(ranks),
        "regret_pp": max(final)
        - min(y for x, y in zip(early, final) if x == max(early)),
    }


def replay(histories, final_four=None):
    if set(histories) != {(d, m) for d in DATASETS for m in MODELS} or any(
        [r["epoch"] for r in h] != list(range(1, 51)) for h in histories.values()
    ):
        raise ValueError("Need 48 distinct 50-epoch D7/V2 histories")
    groups = {d: (d,) for d in DATASETS}
    groups.update(screen=SCREEN, six=DATASETS)
    rows = []
    for name, datasets in groups.items():
        final = prefix(histories, datasets, 50)
        if final_four is not None:
            values = {
                m: [mean(final_four[d, m][i] for d in datasets) for i in range(4)]
                for m in MODELS
            }
            final["four"] = [balance(v, values[REFERENCE]) for v in values.values()]
        for cap in CUTS:
            early = prefix(histories, datasets, cap)
            for key, target in final.items():
                result = evaluate_rank(
                    early["balanced" if key == "four" else key], target
                )
                if key not in ("balanced", "four"):
                    result["regret_pp"] *= 100
                rows.append(dict(cohort=name, cap=cap, metric=key, **result))
    return rows


def select_cap(rows):
    by = {(r["cap"], r["cohort"], r["metric"]): r for r in rows}
    for cap in CUTS:
        screen = by[cap, "screen", "balanced"]
        target = by.get((cap, "screen", "four"), screen)
        if (
            min(screen["rho"], target["rho"]) >= 0.7
            and max(screen["winner_rank"], target["winner_rank"]) <= 2
            and min(by[cap, "screen", k]["rho"] for k in ("oc", "od", "mean")) >= 0.5
            and sum(by[cap, d, "balanced"]["rho"] >= 0.5 for d in DATASETS) >= 4
        ):
            return cap
    return 50

"""Validation-only Optuna TPE search over the original D7 V2 pipeline."""

import argparse
import contextlib
import fcntl
import hashlib
import json
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path
from statistics import mean

import torch

from abc_reliability import REFERENCE, balance, prefix, replay, select_cap
from abc_search_space import DEFAULT, SPACE, check
from d7_screen import FOUR, rank_candidate
from run_d6 import inspect_run, job_for, write
from run_d7 import validation
from run_d7_abc_v2 import variant_job
from run_six_d7_v2 import ADDITIONAL, DATASETS, MODELS, SCREEN, prepare
from train import fit


def save(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, sort_keys=True, indent=2, allow_nan=False))
    tmp.replace(path)


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def four(row):
    vals = [row[k] for k in FOUR]
    if not all(0 <= x <= 1 for x in vals):
        raise ValueError("Invalid validation metric")
    return vals


def macro(rows):
    return [mean(col) for col in zip(*(four(row) for row in rows), strict=True)]


def make_job(root, out, dest, ds, params, seed=292, variant="abc"):
    check(params)
    base = job_for(root, out, ds, seed, "d7")
    job = base if variant == "none" else variant_job(base, variant)
    p = job.plan
    if (
        job.args.test
        or job.args.epochs != 50
        or p.settings["protocol"] != "B1-full4475"
    ):
        raise ValueError(
            "Only validation with the original 50-epoch protocol is allowed"
        )
    p.directory = dest / "models" / digest(params)[:16] / variant / ds / f"seed{seed}"
    job.code = "search_" + variant
    p.settings["abc_search"] = dict(params)
    meta = p.settings["adaptation"]
    meta["version"] = "abc_optuna_1"
    if "a" in variant:
        meta["skip"].update(
            cutoff=params["a_cutoff"],
            levels=params["a_levels"],
            residual=params["a_residual"],
            gates=params["a_gates"],
        )
    if "b" in variant:
        meta["upsample"].update(
            kernel=params["b_window"],
            query=params["b_query"],
            attention=params["b_attention"],
        )
    if "c" in variant:
        meta["bridge"].update(
            width=params["c_width"],
            kernel=params["c_kernel"],
            groups=params["c_groups"],
            pools=list(map(int, params["c_grids"])),
        )
    p.settings["head_weights"] = list(map(int, params["ds4"]))
    return job


def execute(job, cap):
    path = job.plan.directory
    # Interrupted before the first checkpoint: keep the incomplete attempt.
    if (
        path.is_dir()
        and not (path / "last.pt").exists()
        and not (path / "history.json").exists()
    ):
        path.rename(
            path.with_name(
                path.name + ".partial-" + datetime.now().strftime("%Y%m%d%H%M%S%f")
            )
        )
    status, rows = inspect_run(job)
    if status == "resume" and len(rows) < cap:
        # last.pt may have reached the cap immediately before a history.json write.
        state = torch.load(
            path / "last.pt", map_location="cpu", mmap=True, weights_only=True
        )
        if state["epoch"] > cap:
            raise ValueError("Uncommitted checkpoint exceeds the requested budget")
        if state["epoch"] == cap:
            if state["plan"] != job.plan.settings or state[
                "manifest"
            ] != job.plan.manifest(job.args.root):
                raise ValueError("Incompatible partial checkpoint")
            save(path / "history.json", state["history"])
            status, rows = inspect_run(job)
        del state
    if len(rows) > cap:
        raise ValueError("A longer trajectory cannot stand in for a shorter one")
    if len(rows) < cap:
        job.args.resume = status == "resume"
        print(job.label, status, len(rows), "->", cap, path, flush=True)
        with (
            (path.parent / (path.name + ".log")).open("a", buffering=1) as fp,
            contextlib.redirect_stdout(fp),
        ):
            fit(job.args, "cuda", plan=job.plan, stop_after=cap)
        _, rows = inspect_run(job)
    if len(rows) != cap:
        raise RuntimeError(f"Incomplete trial at {path}")
    result = validation(job, rows, "cuda")
    four(result)
    return dict(result, epochs=cap, directory=str(path))


def run_batch(args, pool, params, datasets, cap, seed=292, variant="abc"):
    jobs = [
        make_job(args.root, args.out, args.dest, d, params, seed, variant)
        for d in datasets
    ]
    for job in jobs:
        job.plan.directory.parent.mkdir(parents=True, exist_ok=True)
    if pool is None:
        return [execute(job, cap) for job in jobs]
    return list(pool.map(execute, jobs, [cap] * len(jobs)))


def search(args, pool, cap, count, proxy_ref, full_ref):
    import optuna
    from optuna.trial import TrialState

    db = args.dest / "study.sqlite3"
    # One coordinator owns the study. Only paired dataset jobs run concurrently.
    study = optuna.create_study(
        study_name="abc",
        directions=["maximize"] * 4,
        storage=f"sqlite:///{db.resolve()}",
        load_if_exists=True,
        sampler=optuna.samplers.TPESampler(seed=1337, n_startup_trials=6),
    )
    distributions = {
        k: optuna.distributions.CategoricalDistribution(v) for k, v in SPACE.items()
    }
    done = {}
    # Recover an interrupted ask/tell pair, including the original parameter vector.
    pending = []
    for t in study.trials:
        if t.state == TrialState.COMPLETE:
            done[digest(t.params)] = t
        elif t.state == TrialState.RUNNING:
            if set(t.params) == set(SPACE):
                pending.append(t)
            else:
                study.tell(t.number, state=TrialState.FAIL)
    retries = 0
    while len(done) < count:
        if pending:
            trial = pending.pop(0)
        else:
            trial = study.ask(fixed_distributions=distributions)
        params = trial.params
        key = digest(params)
        if key in done or params == DEFAULT:
            study.tell(trial.number, state=TrialState.PRUNED)
            retries += 1
            if retries > 100:
                raise RuntimeError(
                    "Sampler repeatedly returned duplicate configurations"
                )
            continue
        retries = 0
        print(f"Trial {trial.number} ({len(done) + 1}/{count})", params, flush=True)
        rows = run_batch(args, pool, params, SCREEN, cap)
        save(args.dest / f"trial_{trial.number}.json", {"params": params, "rows": rows})
        done[key] = study.tell(trial.number, macro(rows))
    frontier = {t.number for t in study.best_trials}
    leaderboard = []
    for t in done.values():
        # Match the calibrated two-Dice predictor at short budgets.
        score = (
            balance(t.values, full_ref)
            if cap == 50
            else balance(t.values[::2], proxy_ref)
        )
        leaderboard.append(
            dict(
                trial=t.number,
                cap=cap,
                pareto=t.number in frontier,
                score_pp=score,
                **dict(zip(FOUR, t.values)),
                **t.params,
            )
        )
    leaderboard.sort(key=lambda r: (-r["score_pp"], r["trial"]))
    write(args.dest / "screen.csv", leaderboard)
    return [study.trials[r["trial"]] for r in leaderboard[:5]]


def rank_stage(args, records, ref, name):
    table = []
    for trial, rows in records:
        vals = macro(rows)
        table.append(
            dict(
                trial=trial.number, score_pp=balance(vals, ref), **dict(zip(FOUR, vals))
            )
        )
    table.sort(key=lambda r: (-r["score_pp"], r["trial"]))
    write(args.dest / (name + ".csv"), table)
    write(
        args.dest / (name + "_runs.csv"),
        [dict(trial=t.number, **r) for t, rs in records for r in rs],
    )
    index = {t.number: (t, rs) for t, rs in records}
    return [index[r["trial"]] for r in table]


def pipeline(args, pool, histories, controls, cap):
    dest = args.dest
    count = args.trials if cap < 50 else args.full_trials
    refs = [r for r in controls if r["model"] == REFERENCE]
    screen_ref = macro([r for r in refs if r["dataset"] in SCREEN])
    proxy = prefix(histories, SCREEN, cap)
    proxy_ref = [proxy[k][MODELS.index(REFERENCE)] for k in ("oc", "od")]
    print(
        f"Screen {count} distinct configs at epoch {cap}, promote 5 then 2", flush=True
    )
    trials = search(args, pool, cap, count, proxy_ref, screen_ref)
    full = [(t, run_batch(args, pool, t.params, SCREEN, 50)) for t in trials]
    top = rank_stage(args, full, screen_ref, "full_screen")[:2]
    final = [
        (t, rows + run_batch(args, pool, t.params, ADDITIONAL, 50)) for t, rows in top
    ]
    ranked = rank_stage(args, final, macro(refs), "six")
    wins = {}
    for t, rows in ranked:
        for label, table in zip(
            ("four_metrics", "vs_best", "wins"),
            rank_candidate(controls + rows, "search_abc"),
            strict=True,
        ):
            write(dest / f"trial_{t.number}_{label}.csv", table)
            if label == "wins":
                wins[t.number] = [
                    r["dataset"]
                    for r in table
                    if r["dataset"] in DATASETS and r["all_four_strict"]
                ]
                print(
                    f"Trial {t.number} vs 48 controls: {len(wins[t.number])}/6 strict",
                    wins[t.number],
                )
    winner, rows = ranked[0]
    score = balance(macro(rows), macro(refs))
    save(
        dest / "best.json",
        {
            "trial": winner.number,
            "params": winner.params,
            "score_pp": score,
            "metrics": dict(zip(FOUR, macro(rows))),
            "reference": dict(zip(FOUR, macro(refs))),
            "improves_score": score > 0,
            "all_four_strict_vs_history": wins[winner.number],
            "at_least_three_vs_history": len(wins[winner.number]) >= 3,
            "validation_only": True,
        },
    )
    print(
        "Highest ranked searched candidate:",
        winner.number,
        "score pp:",
        score,
        flush=True,
    )
    if args.confirm:
        confirm(args, pool, winner.params)
    print("Validation only. Test not run.", dest, flush=True)


def confirm(args, pool, params):
    # Freeze the selected recipe even for the no-module control.
    rows = []
    for seed in (292, 293, 294):
        for v in ("none", "a", "b", "c", "ab", "ac", "bc", "abc"):
            for sets in (SCREEN, ADDITIONAL):
                rows.extend(run_batch(args, pool, params, sets, 50, seed, v))
                write(args.dest / "matched_ablation.csv", rows)
    report = []
    for d in DATASETS:
        variants = {}
        for v in ("none", "a", "b", "c", "ab", "ac", "bc", "abc"):
            runs = [
                r for r in rows if r["model"] == "search_" + v and r["dataset"] == d
            ]
            if {r["seed"] for r in runs} != {292, 293, 294} or len(runs) != 3:
                raise ValueError("Missing paired seed")
            variants[v] = macro(runs)
        for v, vals in variants.items():
            ranks = {
                f"{k}_rank": 1 + sum(x[i] > vals[i] + 1e-12 for x in variants.values())
                for i, k in enumerate(FOUR)
            }
            strict = all(
                all(a > b + 1e-12 for a, b in zip(vals, x, strict=True))
                for other, x in variants.items()
                if other != v
            )
            report.append(
                dict(
                    dataset=d,
                    variant=v,
                    **dict(zip(FOUR, vals)),
                    **ranks,
                    all_four_strict=strict,
                )
            )
    write(args.dest / "matched_seed_means.csv", report)


def run(args):
    dest = args.dest
    jobs, counts = prepare(args.root, args.out)
    if counts["reuse"] != 48 or len(jobs) != 48:
        raise ValueError(
            "All 48 original controls must be present. No automatic retraining."
        )
    histories = {(j.args.dataset, j.code): inspect_run(j)[1] for j in jobs}
    if len(histories) != len(DATASETS) * len(MODELS):
        raise ValueError("Duplicate historical records")
    fingerprint = digest(
        [
            (
                j.plan.settings,
                j.plan.manifest(args.root),
                histories[j.args.dataset, j.code],
                (j.plan.directory / "best.pt").stat().st_mtime_ns,
            )
            for j in jobs
        ]
    )
    config = {
        "version": 1,
        "space": SPACE,
        "history": fingerprint,
        "trials": args.trials,
        "full_trials": args.full_trials,
    }
    marker = dest / "protocol.json"
    if marker.exists():
        if digest(json.loads(marker.read_text())) != digest(config):
            raise ValueError("Study inputs changed. Choose a new --dest.")
    elif any(p.name != ".lock" for p in dest.iterdir()):
        raise ValueError("Use a new study directory")
    else:
        save(marker, config)
    report = replay(histories)
    write(dest / "curves.csv", report)
    print(
        "48 histories checked. Preliminary Dice-only cap:",
        select_cap(report),
        flush=True,
    )
    if args.dry_run:
        return
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required for checkpoint validation and training")
    cache = dest / "controls.json"
    if not cache.exists():
        save(
            cache,
            [
                validation(job, histories[job.args.dataset, job.code], "cuda")
                for job in jobs
            ],
        )
    controls = json.loads(cache.read_text())
    scores = {(r["dataset"], r["model"]): four(r) for r in controls}
    if len(controls) != 48 or scores.keys() != histories.keys():
        raise ValueError("Invalid controls cache")
    write(dest / "controls.csv", controls)
    report = replay(histories, scores)
    write(dest / "reliability.csv", report)
    cap = select_cap(report)
    decision = {
        "cap": cap,
        "short_screen": cap < 50,
        "trials": args.trials if cap < 50 else args.full_trials,
    }
    previous = dest / "decision.json"
    if previous.exists() and json.loads(previous.read_text()) != decision:
        raise ValueError("Screen budget changed. Use a fresh --dest")
    save(previous, decision)
    print("Reliability decision", decision, flush=True)
    if args.audit_only:
        return
    import optuna

    print("Optuna", optuna.__version__, flush=True)
    if args.parallel == 1:
        pipeline(args, None, histories, controls, cap)
    else:
        with ProcessPoolExecutor(
            2, mp_context=multiprocessing.get_context("spawn")
        ) as pool:
            pipeline(args, pool, histories, controls, cap)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("datasets/Six4475"))
    parser.add_argument("--out", type=Path, default=Path("runs/plan_b"))
    parser.add_argument(
        "--dest", type=Path, default=Path("runs/plan_b/six4475/optuna_v2/search01")
    )
    parser.add_argument("--trials", type=int, default=30)
    parser.add_argument("--full-trials", type=int, default=10)
    parser.add_argument("--parallel", type=int, choices=(1, 2), default=1)
    parser.add_argument("--confirm", action="store_true")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--audit-only", action="store_true")
    args = parser.parse_args()
    if min(args.trials, args.full_trials) < 5:
        parser.error("Use at least five candidates at either budget")
    args.dest.mkdir(parents=True, exist_ok=True)
    with (args.dest / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args)


if __name__ == "__main__":
    main()

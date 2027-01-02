"""Full-budget evolutionary NAS of V2 A/B/C on matched Six4475 validation cohorts."""

import argparse
import copy
import fcntl
import json
import math
from pathlib import Path

import torch

from abc_reliability import REFERENCE, balance
from d7_screen import FOUR, rank_candidate
from model import model_from_plan, training_loss
from nas_cells import SPACE, VERSION, validate
from nas_queue import Queue
from plan_b import check_baseline
from run_abc_search import digest, four, macro, save
from run_d6 import inspect_run, job_for, write
from run_d7_abc_v2 import variant_job
from run_six_d7_v2 import DATASETS, VARIANTS

SCREEN = DATASETS[:4]
GENS = 4
POP = 8
FINALISTS = 3
POLICY = {
    "population_size": POP,
    "mutation_prob": 0.13,
    "crossover_prob": 0.9,
    "seed": 1337,
}


def verify(job, history, row):
    if len(history) != 50 or [x["epoch"] for x in history] != list(range(1, 51)):
        raise ValueError(f"Missing full control history for {job.label}")
    best = max(history, key=lambda x: x["mean_dice"])
    c = job.plan.settings["supervision"]["validation"]
    four(row)
    if (
        row["dataset"],
        row["model"],
        row["seed"],
        row["best_epoch"],
        row["n"],
        row["oc_valid"],
        row["od_valid"],
    ) != (
        job.args.dataset,
        job.code,
        292,
        best["epoch"],
        c["images"],
        c["oc"],
        c["od"],
    ) or not all(
        math.isclose(row[k], best[k], abs_tol=1e-5, rel_tol=0)
        for k in ("oc_dice", "od_dice", "mean_dice")
    ):
        raise ValueError(f"Controls cache does not reproduce {job.label}")


def prepare(args):
    cache = args.controls or args.out / "six4475/optuna_v2/search01/controls.json"
    rows = json.loads(cache.read_text())
    lookup = {(r["dataset"], r["model"]): r for r in rows}
    if len(lookup) != 48 or len(rows) != 48:
        raise ValueError("Need 48 distinct verified controls")
    templates = {}
    inputs = []
    for d in DATASETS:
        base = job_for(args.root, args.out, d, 292, "d7")
        check_baseline(base.args, base.plan)
        if base.plan.settings["protocol"] != "B1-full4475":
            raise ValueError("Six4475 required")
        jobs = [base] + [variant_job(base, v) for v in VARIANTS]
        for job in jobs:
            status, h = inspect_run(job)
            if status != "reuse":
                raise ValueError(f"Missing control {job.label}")
            verify(job, h, lookup[d, job.code])
            inputs.append(digest((h, job.plan.settings, job.plan.manifest(args.root))))
        templates[d] = jobs[-1]
        print(
            d,
            "8 verified controls, train",
            len(base.plan.train),
            "validation",
            len(base.plan.validation),
            flush=True,
        )
    return templates, rows, digest([inputs, rows])


def nas_job(template, dest, g):
    validate(g)
    job = copy.copy(template)
    job.args = a = copy.copy(template.args)
    job.plan = p = copy.copy(template.plan)
    p.settings = s = copy.deepcopy(template.plan.settings)
    if (
        a.lr,
        a.weights,
        a.augment,
        a.tta,
        a.eval_size,
        a.sampler,
        a.epochs,
        a.batch,
        a.size,
        a.seed,
        a.split_seed,
        a.patience,
        a.test,
        a.amp,
        a.cache,
        s["modules"],
        s["head_weights"],
        s["backbone"],
    ) != (
        2e-4,
        "imagenet",
        "strong",
        True,
        256,
        "random",
        50,
        8,
        256,
        292,
        1337,
        0,
        False,
        True,
        True,
        "abc",
        [8, 4, 2, 1],
        "d7_abc_v2",
    ):
        raise ValueError("Expected unmodified V2 ABC protocol")
    # Cache loaders run inside the worker. No nested subprocesses.
    a.workers = 0
    p.directory = dest / "models" / digest(g)[:16] / a.dataset / "seed292"
    job.code = "nas_abc"
    s["nas_genes"] = dict(g)
    s["adaptation"] = {
        k: v
        for k, v in s["adaptation"].items()
        if k not in {"bridge", "skip", "upsample", "version"}
    }
    s["adaptation"].update(version=VERSION, decoder="nas_bridge_double_conv_256_128_64")
    return job


def check_graph(settings):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(292)
        net = model_from_plan(settings)
        count = sum(p.numel() for p in net.parameters())
        if count > 32_000_000:
            raise ValueError("Architecture exceeds 32M parameters")
        y = torch.rand(1, 2, 64, 64)
        outputs = net(torch.randn(1, 3, 64, 64))
        if len(outputs) != 4 or any(o.shape != y.shape for o in outputs):
            raise ValueError("Expected four segmentation outputs")
        loss = training_loss(
            outputs, y, torch.ones(1, 2, dtype=torch.bool), settings["head_weights"]
        )
        loss.backward()
        for name, p in net.named_parameters():
            if p.requires_grad and (p.grad is None or not p.grad.isfinite().all()):
                raise ValueError(f"Invalid gradient in {name}")
        return count


def freeze(path, obj):
    if path.exists():
        if digest(json.loads(path.read_text())) != digest(obj):
            raise ValueError(
                f"Study replay mismatch: {path}. Use the original code and environment or a new --dest."
            )
    else:
        save(path, obj)


class Evolution:
    def __init__(self):
        import optuna

        optuna.logging.set_verbosity(optuna.logging.WARNING)
        self.opt = optuna
        self.sampler = optuna.samplers.NSGAIISampler(**POLICY)
        self.study = optuna.create_study(
            directions=["maximize"] * len(FOUR), sampler=self.sampler
        )
        self.dist = {
            k: optuna.distributions.CategoricalDistribution(v) for k, v in SPACE.items()
        }
        self.seen = set()

    def propose(self):
        cohort = []
        for _ in range(1000):
            t = self.study.ask(fixed_distributions=self.dist)
            key = digest(t.params)[:16]
            try:
                validate(t.params)
            except ValueError:
                self.study.tell(t, state=self.opt.trial.TrialState.FAIL)
                continue
            if key in self.seen:
                self.study.tell(t, state=self.opt.trial.TrialState.FAIL)
                continue
            self.seen.add(key)
            cohort.append(t)
            if len(cohort) == POP:
                return cohort
        raise RuntimeError("Could not form a unique population")

    def complete(self, generation, cohort, values):
        for t, v in zip(cohort, values, strict=True):
            self.study.tell(t, v)
        if len(self.sampler.get_population(self.study, generation)) != POP:
            raise RuntimeError("Incomplete NSGA-II generation")


def summary(g, rows, ref):
    values = macro(rows)
    return dict(
        architecture=digest(g)[:16],
        **dict(zip(FOUR, values, strict=True)),
        balanced_pp=balance(values, ref),
    )


def ranked(records):
    return sorted(records, key=lambda r: (-r["balanced_pp"], r["architecture"]))


def search(args, templates, controls, source):
    dest = args.dest
    evo = Evolution()
    config = {
        "version": VERSION,
        "space": SPACE,
        "policy": POLICY,
        "controls": source,
        "screen": SCREEN,
        "datasets": DATASETS,
        "generations": GENS,
        "finalists": FINALISTS,
        "objectives": FOUR,
        "optuna": evo.opt.__version__,
        "torch": str(torch.__version__),
        "epochs": 50,
        "seed": 292,
        "split_seed": 1337,
    }
    marker = dest / "protocol.json"
    if not marker.exists() and any(p.name != ".lock" for p in dest.iterdir()):
        raise ValueError("Use an empty NAS destination")
    freeze(marker, config)
    print(
        "32 unique architectures x 4 datasets + 3 finalists x 2 datasets = 134 full 50-epoch fits. No test evaluation.",
        flush=True,
    )
    ref = {r["dataset"]: r for r in controls if r["model"] == REFERENCE}
    screen_ref = macro([ref[d] for d in SCREEN])
    queue = Queue(args)
    scores, models, results = [], {}, {}
    for generation in range(GENS):
        cohort = evo.propose()
        graphs = []
        for t in cohort:
            g = t.params
            key = digest(g)[:16]
            models[key] = g
            size = check_graph(nas_job(templates[SCREEN[0]], dest, g).plan.settings)
            graphs.append(
                {"architecture": key, "trial": t.number, "genes": g, "parameters": size}
            )
        parents = [
            t.number for t in evo.sampler.get_parent_population(evo.study, generation)
        ]
        freeze(
            dest / f"generation_{generation + 1}.json",
            {"parent_pool": parents, "graphs": graphs},
        )
        print(
            "Generation",
            generation + 1,
            "verified",
            len(graphs),
            "graphs. Parents",
            parents,
            flush=True,
        )
        jobs = [nas_job(templates[d], dest, t.params) for t in cohort for d in SCREEN]
        if args.dry_run and not all(
            (j.plan.directory / "nas_score.json").exists() for j in jobs
        ):
            print(
                "Dry run: remaining generations depend on completed scores. No training."
            )
            return
        metrics = queue.run(jobs)
        values = []
        for i, t in enumerate(cohort):
            rows = metrics[i * len(SCREEN) : (i + 1) * len(SCREEN)]
            r = summary(t.params, rows, screen_ref)
            scores.append(dict(generation=generation + 1, trial=t.number, **r))
            results[r["architecture"]] = rows
            values.append(macro(rows))
        evo.complete(generation, cohort, values)
        front = {t.number for t in evo.study.best_trials}
        write(
            dest / "screen.csv",
            [dict(r, pareto=r["trial"] in front) for r in ranked(scores)],
        )
        write(
            dest / "screen_runs.csv",
            [dict(architecture=k, **r) for k, rows in results.items() for r in rows],
        )
    keys = [r["architecture"] for r in ranked(scores)[:FINALISTS]]
    freeze(dest / "shortlist.json", keys)
    if args.dry_run:
        print("Dry run: all four generations scored. No training.")
        return
    tail = DATASETS[len(SCREEN) :]
    extra = queue.run(
        [nas_job(templates[d], dest, models[k]) for k in keys for d in tail]
    )
    finals = []
    for i, k in enumerate(keys):
        rows = results[k] + extra[i * len(tail) : (i + 1) * len(tail)]
        directory = dest / k
        directory.mkdir(exist_ok=True)
        write(directory / "runs.csv", rows)
        tables = rank_candidate(controls + rows, "nas_abc")
        for name, table in zip(
            ("four_metrics", "vs_best", "wins"), tables, strict=True
        ):
            write(directory / f"{name}.csv", table)
        wins = sum(r["all_four_strict"] for r in tables[-1] if r["dataset"] in DATASETS)
        finals.append(
            dict(
                **summary(models[k], rows, macro(list(ref.values()))),
                all_four_strict=wins,
            )
        )
    finals = ranked(finals)
    write(dest / "finalists.csv", finals)
    winner = finals[0]
    save(
        dest / "winner.json",
        dict(**winner, genes=models[winner["architecture"]], validation_only=True),
    )
    print("Completed 134 fits. Validation leader", winner, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("datasets/Six4475"))
    p.add_argument("--out", type=Path, default=Path("runs/plan_b"))
    p.add_argument(
        "--dest", type=Path, default=Path("runs/plan_b/six4475/nas_v2/search01")
    )
    p.add_argument("--controls", type=Path)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--parallel", choices=("auto", "1", "2", "3", "4"), default="auto")
    p.add_argument("--max-parallel", type=int, choices=range(1, 5), default=4)
    args = p.parse_args()
    torch.set_num_threads(2)
    args.dest.mkdir(parents=True, exist_ok=True)
    with (args.dest / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        templates, controls, source = prepare(args)
        search(args, templates, controls, source)


if __name__ == "__main__":
    main()

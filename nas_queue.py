"""Single-device, spawn-only queue. Parallelism is a resource setting, never a search gene."""

import gc
import json
import multiprocessing as mp
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from time import perf_counter

import torch

from model import model_from_plan, training_loss
from run_abc_search import digest, execute, four, save
from run_d6 import inspect_run

GIB = 2**30


def init_worker(barrier=None):
    global sync
    sync = barrier
    torch.set_num_threads(2)


def pool(n, barrier=None):
    return ProcessPoolExecutor(
        max_workers=n,
        mp_context=mp.get_context("spawn"),
        initializer=init_worker,
        initargs=(barrier,),
    )


def probe(settings):
    """Measure simultaneous AMP forward/backward throughput without touching the dataset."""
    try:
        net = model_from_plan(settings).cuda().train()
        image = torch.randn(8, 3, 256, 256, device="cuda")
        truth = (torch.rand(8, 2, 256, 256, device="cuda") > 0.5).float()
        flags = torch.ones(8, 2, device="cuda", dtype=torch.bool)

        def step():
            net.zero_grad(set_to_none=True)
            with torch.autocast("cuda"):
                out = net(image)
            training_loss(out, truth, flags, [8, 4, 2, 1]).backward()

        for _ in range(3):
            step()
        torch.cuda.synchronize()
        sync.wait()
        start = perf_counter()
        for _ in range(10):
            step()
        torch.cuda.synchronize()
        elapsed = perf_counter() - start
        sync.wait()
        return (
            elapsed,
            torch.cuda.max_memory_reserved() / GIB,
            torch.cuda.mem_get_info()[0] / GIB,
        )
    except torch.cuda.OutOfMemoryError:
        sync.abort()
        return None


def choose(samples):
    best = max(r["images_s"] for r in samples)
    return min(r["workers"] for r in samples if r["images_s"] >= 0.95 * best)


def calibrate(settings, limit, dest):
    from threading import BrokenBarrierError

    if "nas_genes" in settings:
        # Include a large local window and a second branch in the stress test.
        settings = dict(
            settings,
            nas_genes=dict(
                settings["nas_genes"],
                b_path="local7",
                b_side="shuffle+concat",
                b_refine="inverted",
            ),
        )
    samples = []
    free = torch.cuda.mem_get_info()[0] / GIB
    for n in range(1, limit + 1):
        if samples and n * (samples[0]["reserved_gib"] + 1.2) + 2 > free:
            break
        barrier = mp.get_context("spawn").Barrier(n, timeout=120)
        try:
            with pool(n, barrier) as workers:
                reports = list(workers.map(probe, [settings] * n))
        except BrokenBarrierError:
            if not samples:
                raise
            break
        if not all(reports) or min(x[2] for x in reports) < 2 + n * 0.6:
            break
        samples.append(
            {
                "workers": n,
                "images_s": 80 * n / max(x[0] for x in reports),
                "reserved_gib": max(x[1] for x in reports),
                "free_gib": min(x[2] for x in reports),
            }
        )
        print("CUDA probe", samples[-1], flush=True)
    if not samples:
        raise RuntimeError(
            "Insufficient GPU headroom for a single probe. Free GPU memory first."
        )
    n = choose(samples)
    save(dest / "parallel.json", {"probes": samples, "workers": n})
    return n


def signature(job):
    p = job.plan.directory
    return digest(
        [
            job.plan.settings,
            job.args.dataset,
            job.args.seed,
            [
                (f, (p / f).stat().st_size, (p / f).stat().st_mtime_ns)
                for f in ("best.pt", "run.json", "history.json")
            ],
        ]
    )


def cached(job):
    file = job.plan.directory / "nas_score.json"
    if not file.exists():
        return None
    data = json.loads(file.read_text())
    if data["signature"] != signature(job) or inspect_run(job)[0] != "reuse":
        raise ValueError(f"Changed completed NAS run at {file}")
    row = data["row"]
    four(row)
    if (
        data["checksum"] != digest(row)
        or row["epochs"] != 50
        or row["dataset"] != job.args.dataset
        or row["model"] != job.code
    ):
        raise ValueError(f"Corrupt NAS score at {file}")
    return row


def run_job(job):
    path = job.plan.directory
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        row = execute(job, 50)
        save(
            path / "nas_score.json",
            {"row": row, "checksum": digest(row), "signature": signature(job)},
        )
        return row
    except torch.cuda.OutOfMemoryError:
        return None
    finally:
        gc.collect()
        torch.cuda.empty_cache()


class Queue:
    def __init__(self, args):
        self.args = args
        self.width = None if args.parallel == "auto" else int(args.parallel)

    def run(self, jobs, *, worker=None):
        # Keep result order independent of worker completion order.
        # A custom worker owns its completion checks, including variable budgets.
        if worker is None:
            worker = run_job
            results = [cached(job) for job in jobs]
        else:
            results = [None] * len(jobs)
        todo = [i for i, r in enumerate(results) if r is None]
        if todo and self.width is None:
            self.width = calibrate(
                jobs[0].plan.settings, self.args.max_parallel, self.args.dest
            )
        while todo:
            width = min(self.width, len(todo))
            print("Jobs pending", len(todo), "parallel", width, flush=True)
            running = {}
            retry = []
            with pool(width) as workers:
                while running or (todo and not retry):
                    while todo and not retry and len(running) < width:
                        i = todo.pop(0)
                        running[workers.submit(worker, jobs[i])] = i
                    for task in wait(running, return_when=FIRST_COMPLETED).done:
                        i = running.pop(task)
                        results[i] = task.result()
                        if results[i] is None:
                            retry.append(i)
                        else:
                            print("Verified", jobs[i].plan.directory, flush=True)
            if retry:
                if width == 1:
                    raise RuntimeError(
                        f"CUDA OOM even in serial at {jobs[retry[0]].plan.directory}"
                    )
                self.width = width - 1
                print("CUDA OOM, retrying with", self.width, "workers", flush=True)
                todo = retry + todo
        return results

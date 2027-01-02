"""FundusDG training entry point. Validation uses only source-domain data."""

import argparse
import json
import math
import random
from pathlib import Path
from time import perf_counter

import torch
from torch.utils.data import DataLoader

from evaluate import evaluate, predict
from fundus_data import ROI, BalancedDomains, source_split
from model import (
    checkpoint_weights,
    dice,
    initialize,
    model_from_plan,
    restore_weights,
    training_loss,
)
from plan_data import augment_batch


def save_history(directory, history):
    tmp = directory / "history.json.tmp"
    tmp.write_text(json.dumps(history, indent=2))
    tmp.replace(directory / "history.json")


def save(obj, path):
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


@torch.inference_mode()
def validate(model, loader, device, plan=None):
    model.eval()
    scores = []
    for x, y, *flags in loader:
        pred = predict(model, x.to(device), y.shape[-1], plan)
        values = dice(pred.float(), y.to(device))
        if flags:
            values = values.masked_fill(~flags[0].to(device), float("nan"))
        scores.append(values)
    means = torch.cat(scores).nanmean(0)
    if not means.isfinite().all():
        raise ValueError("Validation needs both structures represented")
    return means.tolist()


def cached(dataset, workers):
    # Single decoding pass. Each batch shares storage between its sample views.
    data = []
    for batch in DataLoader(dataset, batch_size=16, num_workers=workers):
        data.extend(zip(*(part.clone() for part in batch)))
    return data


def make_optimizer(params, lr, name):
    """Legacy plans use AdamW. Keep the decay coefficient fixed across optimizers."""
    if name not in ("adam", "adamw"):
        raise ValueError(f"Unsupported optimizer: {name}")
    cls = torch.optim.Adam if name == "adam" else torch.optim.AdamW
    return cls(params, lr=lr, weight_decay=1e-4)


def fit(a, device, *, plan=None, stop_after=None):
    # A fidelity cap must not change the cosine schedule or checkpoint protocol.
    limit = a.epochs if stop_after is None else stop_after
    if not 1 <= limit <= a.epochs:
        raise ValueError("Invalid epoch cap")
    random.seed(a.seed)
    torch.manual_seed(a.seed)
    train, val = (
        (plan.train, plan.validation)
        if plan
        else source_split(a.root, a.target, a.seed)
    )
    print(device, "train", len(train), "source val", len(val), flush=True)
    directory = plan.directory if plan else a.out / f"d{a.target}-seed{a.seed}"
    amp = a.amp and device == "cuda"
    config = {
        "target": a.target,
        "seed": a.seed,
        "size": a.size,
        "eval_size": a.eval_size or a.size,
        "sampler": a.sampler,
        "batch": a.batch,
        "lr": a.lr,
        "workers": a.workers,
        "amp": amp,
        "weights": a.weights,
    }
    manifest = {
        k: [str(im.relative_to(a.root)) for im, _ in rows]
        for k, rows in [("train", train), ("validation", val)]
    }
    if plan:
        config["plan"] = plan.settings
        manifest = plan.manifest(a.root)
    settings = plan.settings if plan else {}
    ashs = settings.get("adaptation", {}).get("ashs")
    if ashs:
        from d7_ashs import ashs_loss

    net = model_from_plan(settings)
    v2 = settings.get("model") == "anatodino_b"
    track_peak = v2 or (
        plan is not None and settings.get("model", "mit_b2") == "mit_b2"
    )
    if v2:
        config["parameters"] = {
            "total": sum(p.numel() for p in net.parameters()),
            "trainable": sum(p.numel() for p in net.parameters() if p.requires_grad),
        }
        print("Parameters:", config["parameters"], flush=True)
    if not a.resume:
        initialize(net, a.weights)
    net.to(device)
    trainable = [p for p in net.parameters() if p.requires_grad]
    optim = make_optimizer(trainable, a.lr, settings.get("optimizer", "adamw"))
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    history = []
    if a.resume:
        ck = torch.load(directory / "last.pt", map_location="cpu", weights_only=True)
        ck["config"].setdefault("eval_size", ck["size"])
        ck["config"].setdefault("sampler", "random")
        if ck["config"] != config or ck["manifest"] != manifest:
            raise ValueError("Resume requires unchanged settings and source file lists")
        restore_weights(net, ck, a.weights)
        optim.load_state_dict(ck["optim"])
        scaler.load_state_dict(ck["scaler"])
        history = ck["history"]
        del ck
        if not (directory / "best.pt").exists():
            raise FileNotFoundError("Missing best.pt")
        if len(history) == a.epochs:
            # A process can stop between the final last.pt and history.json writes.
            save_history(directory, history)
            return directory / "best.pt"
        if len(history) > a.epochs:
            raise ValueError("epochs is the total count")
    else:
        directory.mkdir(parents=True, exist_ok=False)
        (directory / "run.json").write_text(
            json.dumps({"config": config, "manifest": manifest}, indent=2)
        )
    options = {
        "batch_size": a.batch,
        "num_workers": a.workers,
        "pin_memory": device == "cuda",
    }
    validity = plan.validity if plan else None
    head_weights = plan.settings.get("head_weights") if plan else None
    dataset = ROI(train, a.size, not plan, validity=validity)
    validation = ROI(val, a.size, mask_size=config["eval_size"], validity=validity)
    if plan and a.cache:
        dataset = cached(dataset, a.workers)
        validation = cached(validation, a.workers)
        options["num_workers"] = 0
    sampler = BalancedDomains(train, a.seed) if a.sampler == "balanced" else None
    loader = DataLoader(dataset, sampler=sampler, shuffle=sampler is None, **options)
    valid = DataLoader(validation, **options)
    writer = None
    if a.tensorboard:
        from torch.utils.tensorboard import SummaryWriter

        writer = SummaryWriter(str(directory / "events"), purge_step=len(history) + 1)
    best = max((r["mean_dice"] for r in history), default=-1.0)
    try:
        for epoch in range(len(history) + 1, limit + 1):
            if plan:
                if (
                    a.patience
                    and history
                    and len(history)
                    - next(r["epoch"] for r in history if r["mean_dice"] == best)
                    >= a.patience
                ):
                    print("Early stopping", flush=True)
                    break
                start = perf_counter()
                # Closed form avoids resetting scheduler state on resume.
                floor = plan.settings["eta_min"]
                lr = (
                    floor
                    + (a.lr - floor)
                    * (1 + math.cos(math.pi * (epoch - 1) / a.epochs))
                    / 2
                )
                for group in optim.param_groups:
                    group["lr"] = lr
            # Epoch-local RNG streams allow restarting at epoch boundaries.
            random.seed(a.seed + epoch)
            torch.manual_seed(a.seed + epoch)
            if sampler is not None:
                sampler.set_epoch(epoch)
            if track_peak and device == "cuda":
                torch.cuda.reset_peak_memory_stats()
            net.train()
            total = 0.0
            aux_totals = {}
            gate_stats = {}
            use_aux = settings.get("backbone") == "d7_abc"
            for x, y, *flags in loader:
                optim.zero_grad(set_to_none=True)
                x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
                if plan:
                    x, y = augment_batch(x, y, a.augment)
                with torch.autocast(device_type=device, enabled=amp):
                    if use_aux:
                        logits, aux = net(x, return_aux=True)
                    else:
                        logits = net(x)
                label_flags = flags[0].to(device) if flags else None
                if "abc_search" in settings:
                    # loss() normalizes by the sum of valid pair weights.
                    ratio = settings["abc_search"]["oc_weight"]
                    if ratio != 1:
                        label_flags = label_flags * y.new_tensor([ratio, 1.0])
                if ashs:
                    objective = ashs_loss(
                        logits, y, label_flags, head_weights, ashs, gate_stats
                    )
                else:
                    objective = training_loss(logits, y, label_flags, head_weights)
                if use_aux:
                    from d7_abc import auxiliary_losses

                    for name, term in auxiliary_losses(aux, y, label_flags).items():
                        objective = (
                            objective + settings["adaptation"][name + "_weight"] * term
                        )
                        aux_totals[name] = aux_totals.get(
                            name, 0
                        ) + term.detach() * x.size(0)
                    del aux
                if not objective.isfinite():
                    raise FloatingPointError("Nonfinite loss")
                scaler.scale(objective).backward()
                if plan:
                    scaler.unscale_(optim)
                    torch.nn.utils.clip_grad_norm_(
                        trainable, plan.settings["clip_norm"]
                    )
                scaler.step(optim)
                scaler.update()
                total += objective.item() * x.size(0)
            oc, od = validate(net, valid, device, plan)
            row = {
                "epoch": epoch,
                "loss": total / len(train),
                "oc_dice": oc,
                "od_dice": od,
                "mean_dice": (oc + od) / 2,
            }
            for name, value in gate_stats.items():
                numerator, count = value.tolist()
                if count:
                    row[name] = numerator / count
            for name, value in aux_totals.items():
                row[name + "_loss"] = value.item() / len(train)
            if plan:
                row.update(lr=lr, train_val_seconds=perf_counter() - start)
            if track_peak and device == "cuda":
                row["cuda_peak_allocated_mib"] = (
                    torch.cuda.max_memory_allocated() / 2**20
                )
            print(row, flush=True)
            history.append(row)
            state = {
                "model": checkpoint_weights(net, settings),
                "epoch": epoch,
                "target": a.target,
                "size": a.size,
                "eval_size": a.eval_size or a.size,
                "sampler": a.sampler,
                "seed": a.seed,
            }
            if plan:
                state.update(plan=plan.settings, splits=manifest)
            if row["mean_dice"] > best:
                best = row["mean_dice"]
                save(state, directory / "best.pt")
            save(
                dict(
                    **state,
                    optim=optim.state_dict(),
                    scaler=scaler.state_dict(),
                    history=history,
                    manifest=manifest,
                    config=config,
                ),
                directory / "last.pt",
            )
            save_history(directory, history)
            if writer:
                for key, v in row.items():
                    if key != "epoch":
                        writer.add_scalar(key, v, epoch)
    finally:
        if writer:
            writer.close()
    return directory / "best.pt"


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--target", type=int, choices=range(1, 5), default=4)
    p.add_argument("--seed", type=int, default=1337)
    p.add_argument(
        "--eval-size", type=int, help="Validation and test grid (default: input size)"
    )
    p.add_argument("--sampler", choices=("random", "balanced"), default="random")
    p.add_argument("--size", type=int, default=256)
    p.add_argument(
        "--epochs", type=int, default=1, help="Total including completed epochs"
    )
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--visuals", type=int, default=8)
    p.add_argument(
        "--weights",
        default="random",
        help="random, imagenet or encoder state dict path",
    )
    p.add_argument("--out", type=Path, default=Path("runs"))
    p.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--tensorboard", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--test", type=Path)
    a = p.parse_args()
    if a.test and a.resume:
        p.error("Choose test or resume")
    if (
        min(a.batch, a.epochs) < 1
        or a.size < 32
        or (a.eval_size is not None and a.eval_size < 1)
        or min(a.visuals, a.workers) < 0
        or not a.lr > 0
    ):
        p.error("Invalid dimensions, counts or learning rate")
    return a


def main():
    a = arguments()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if a.test:
        evaluate(a, a.test, device)
    else:
        fit(a, device)


if __name__ == "__main__":
    main()

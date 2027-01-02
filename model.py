import torch
import torch.nn.functional as F
from torch import nn


def build_model(name="mit_b2", *, modules=None, backbone="d1"):
    if name == "anatodino_b":
        from anatodino import D7_VARIANTS, AnatoDINO

        if modules is None:
            modules = "abc" if backbone in ("d1", *D7_VARIANTS) else "none"
        return AnatoDINO(modules, backbone)
    if backbone != "d1":
        raise ValueError("Backbone selection requires anatodino_b")
    if modules is not None:
        raise ValueError("Module switches are specific to anatodino_b")
    if name == "mit_b2":
        return Baseline()
    if name == "mit_b2_abc":
        from fundus_abc import FundusABC

        return FundusABC()
    if name == "segdino_s":
        from segdino import SegDinoS

        return SegDinoS()
    raise ValueError(f"Unsupported model: {name}")


def model_from_plan(settings):
    net = build_model(
        settings.get("model", "mit_b2"),
        modules=settings.get("modules"),
        backbone=settings.get("backbone", "d1"),
    )
    if "nas_genes" in settings:
        from nas_cells import install

        if "abc_search" in settings or settings.get("head_weights") != [8, 4, 2, 1]:
            raise ValueError("NAS requires fixed V2 supervision")
        install(net, settings["nas_genes"], settings["modules"])
    if "abc_search" in settings:
        from abc_search_space import configure

        configure(net, settings["abc_search"])
    if settings.get("backbone") == "d7" and "head_weights" in settings:
        depth = len(settings["head_weights"])
        if not 1 <= depth <= len(net.heads):
            raise ValueError("D7 needs one to four supervised heads")
        net.supervised_heads = depth
        if "ashs" in settings.get("adaptation", {}):
            if depth != 4 or settings["modules"] != "none":
                raise ValueError("ASHS requires plain D7 with all four heads")
            net.native_aux = True
    return net


def _encoder_updates(net):
    return {
        "encoder." + k for k, p in net.encoder.named_parameters() if p.requires_grad
    }


def checkpoint_weights(net, settings):
    state = net.state_dict()
    if settings.get("frozen_encoder_sha256"):
        updates = _encoder_updates(net)
        return {
            k: v
            for k, v in state.items()
            if not k.startswith("encoder.") or k in updates
        }
    return state


def restore_weights(net, checkpoint, weights):
    """Restore compact V2 checkpoints with a strictly verified frozen backbone."""
    state = checkpoint["model"]
    digest = checkpoint.get("plan", {}).get("frozen_encoder_sha256")
    if digest:
        from dino_b14 import SHA256

        updates = _encoder_updates(net)
        present = {k for k in state if k.startswith("encoder.")}
        if digest != SHA256 or present != updates:
            raise ValueError("Missing or unexpected DINO updates in checkpoint")
        # Spatial weights are fully checkpointed. Only reload the frozen DINO part.
        net.encoder.load_pretrained(weights)
        state = {**net.encoder.state_dict(prefix="encoder."), **state}
    net.load_state_dict(state, strict=True)


class Baseline(nn.Module):
    def __init__(self):
        super().__init__()
        from segbone import mit_b2

        self.encoder = mit_b2(pretrained=False)
        self.proj = nn.ModuleList(nn.Conv2d(c, 64, 1) for c in (64, 128, 320, 512))
        self.head = nn.Sequential(
            nn.Conv2d(256, 128, 1), nn.BatchNorm2d(128), nn.ReLU(), nn.Conv2d(128, 2, 1)
        )

    def forward(self, x):
        features = self.encoder(x)
        z = [
            F.interpolate(
                p(f), features[0].shape[-2:], mode="bilinear", align_corners=False
            )
            for p, f in zip(self.proj, features)
        ]
        return F.interpolate(
            self.head(torch.cat(z, 1)),
            x.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )


def dice(p, y):
    dims = (-1, -2)
    return (2 * (p * y).sum(dims) + 1e-6) / ((p + y).sum(dims) + 1e-6)


def loss(z, y, valid=None):
    if valid is not None:
        # Each annotated image/structure pair contributes equally.
        bce = F.binary_cross_entropy_with_logits(z, y, reduction="none").mean((-1, -2))
        per_label = bce + 1 - dice(z.sigmoid(), y)
        return (per_label * valid).sum() / valid.sum().clamp_min(1)
    return F.binary_cross_entropy_with_logits(z, y) + 1 - dice(z.sigmoid(), y).mean()


def training_loss(logits, y, valid=None, weights=None):
    if weights is None:
        return loss(logits.float(), y, valid)
    if not isinstance(logits, tuple) or len(logits) != len(weights):
        raise ValueError("One loss weight required for each supervised output")
    return sum(
        weight * loss(z.float(), y, valid) for weight, z in zip(weights, logits)
    ) / sum(weights)


def initialize(model, weights):
    """Load the full backbone. Never silently fall back to random weights."""
    if weights == "random":
        return
    if hasattr(model, "load_pretrained"):
        return model.load_pretrained(weights)
    if weights == "imagenet":
        from hashlib import sha256
        from pathlib import Path

        url = "https://github.com/bubbliiiing/segformer-pytorch/releases/download/v1.0/segformer_b2_backbone_weights.pth"
        digest = "ced22617efb7bae3c34ad0a80f20a9b8afb4d27368cb0835a23456baa9d0e092"
        path = (
            Path(torch.hub.get_dir())
            / "checkpoints"
            / ("mit-b2-" + digest[:8] + ".pth")
        )
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists():
            torch.hub.download_url_to_file(url, str(path), hash_prefix=digest)
        if sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Invalid cached backbone: {path}")
    else:
        path = weights
    state = torch.load(path, map_location="cpu", weights_only=True)
    for name in ("head.bias", "head.weight"):
        state.pop(name, None)
    model.encoder.load_state_dict(state, strict=True)

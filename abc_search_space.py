"""Reconstruct an Optuna candidate from its saved Plan B settings without Optuna."""

import torch
from torch import nn

from d7_abc_v2 import AMSP
from d7_abc_v7 import GroupedAMSP

# First value of each parameter is the original V2 ABC/DS4 protocol.
SPACE = {
    "a_levels": ("123", "12", "23"),
    "a_cutoff": (0.25, 0.15, 0.35),
    "a_residual": (1.0, 0.5, 0.0),
    "a_gates": ("cross", "self"),
    "b_window": (3, 5),
    "b_query": ("skip", "raw"),
    "b_attention": (1.0, 0.75, 0.5),
    "c_width": (128, 96, 64),
    "c_kernel": (3, 5),
    "c_groups": (1, 4, 8),
    "c_grids": ("421", "631", "842"),
    "oc_weight": (1.0, 1.25, 0.8),
    "ds4": ("8421", "8641", "8422", "8842"),
}
DEFAULT = {k: choices[0] for k, choices in SPACE.items()}


def check(params):
    if set(params) != set(SPACE) or any(params[k] not in v for k, v in SPACE.items()):
        raise ValueError("Invalid ABC search parameters")


class Blend(nn.Module):
    def __init__(self, alpha):
        super().__init__()
        self.alpha = alpha

    def forward(self, bilinear, attention):
        return bilinear * (1 - self.alpha) + attention * self.alpha


def configure(net, params):
    check(params)
    if net.backbone not in ("d7_abc_v2", "d7"):
        raise ValueError("Expected D7 or V2")
    for i, layer in enumerate(getattr(net, "asim", [])):
        if str(i + 1) not in params["a_levels"]:
            net.asim[i] = nn.Identity()
            continue
        layer.cutoff = params["a_cutoff"]
        layer.residual = params["a_residual"]
        layer.cross = params["a_gates"] == "cross"
    if hasattr(net, "reassembly"):
        net.raw_query = params["b_query"] == "raw"
        for layer in net.reassembly:
            layer.kernel = params["b_window"]
        if params["b_attention"] != 1:
            net.blend = nn.ModuleList(Blend(params["b_attention"]) for _ in range(3))
    if isinstance(net.decoders[3], AMSP):
        width, kernel, groups = (params[k] for k in ("c_width", "c_kernel", "c_groups"))
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(
                (torch.initial_seed() + 3) % (2**64)
            )
            channels = net.spatial.channels[3]
            bridge = (
                AMSP(channels, width)
                if groups == 1
                else GroupedAMSP(channels, width, groups)
            )
            if kernel != 3:
                bridge.local = nn.Conv2d(
                    width, width, kernel, padding=kernel // 2, groups=width
                )
            bridge.pools = tuple(map(int, params["c_grids"]))
            net.decoders[3] = bridge

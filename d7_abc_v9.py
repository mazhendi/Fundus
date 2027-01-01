"""D7 V9: add a cup-only residual after the full V2 shared D1."""

import torch
from torch import nn

import d7_abc_v2 as v2

VERSION = "v2_d1_cup_residual_v1"


def adaptation(variant):
    info = v2.adaptation(variant)
    info.update(
        version=VERSION,
        d1={
            "shared": "conv1_conv2",
            "oc": "residual_dw3_gn8_silu_pw1",
            "od": "identity",
            "init": "zero_pointwise",
            "s1": "grouped_1x1_oc_od",
        },
    )
    return info


class CupResidual(nn.Module):
    """Route [shared + delta, shared] to the two original S1 filters."""

    def __init__(self, channels):
        super().__init__()
        self.dw = nn.Conv2d(
            channels, channels, 3, padding=1, groups=channels, bias=False
        )
        self.norm = nn.GroupNorm(8, channels)
        self.act = nn.SiLU()
        self.project = nn.Conv2d(channels, channels, 1, bias=False)
        nn.init.zeros_(self.project.weight)

    def forward(self, x):
        delta = self.project(self.act(self.norm(self.dw(x))))
        return torch.cat((x + delta, x), dim=1)


def install(net, variant):
    v2.install(net, variant)
    head = net.heads[0]
    channels = head.in_channels
    # Match V2's random stream and original readout. Each group reads only
    # its own 64-channel slice, so OD loss cannot reach the new filters.
    with torch.random.fork_rng(devices=[]):
        net.decoders[0].add_module("cup_refine", CupResidual(channels))
        grouped = nn.Conv2d(2 * channels, 2, 1, groups=2)
    grouped.load_state_dict(head.state_dict())
    net.heads[0] = grouped

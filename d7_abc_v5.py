"""V5 changes only the amplitude of the V2 ASIM residual at each spatial site."""

import torch
from torch import nn

import d7_abc_v2 as v2

VERSION = "asim_spatial_gain_amsp_v1"


def adaptation(variant):
    info = v2.adaptation(variant)
    if "a" in variant:
        info["version"] = VERSION
        info["skip"].update(
            outer_residual=True,
            gate="dw3_gelu_pointwise1_2sigmoid",
            gate_channels=1,
            initial_gain=1.0,
        )
    return info


class SpatialASIM(nn.Module):
    def __init__(self, spectral):
        super().__init__()
        # Request just F_freq from V2, so x is added exactly once below.
        self.spectral = spectral
        spectral.outer_residual = False
        channels = spectral.reduce.in_channels
        self.gate = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, groups=channels),
            nn.GELU(),
            nn.Conv2d(channels, 1, 1),
        )
        nn.init.zeros_(self.gate[-1].weight)
        nn.init.zeros_(self.gate[-1].bias)

    def forward(self, x):
        gain = 2 * self.gate(x).sigmoid()
        return x + gain * self.spectral(x)


def install(net, variant):
    # Construct the entire matched V2 network before consuming any gate RNG.
    v2.install(net, variant)
    if "a" in variant:
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(
                (torch.initial_seed() + 4) % 2**64
            )
            net.asim = nn.ModuleList(SpatialASIM(block) for block in net.asim)

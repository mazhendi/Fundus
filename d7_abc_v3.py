"""D7 v3: ASIM without outer residual, blend local and bilinear upsampling."""

import math

import torch
from torch import nn

import d7_abc_v2 as v2

VERSION = "asim_no_residual_gated_up_v1"
INITIAL_ADAPTIVE = 0.10


def adaptation(variant):
    info = v2.adaptation(variant)
    info["version"] = VERSION
    if "a" in variant:
        info["skip"]["outer_residual"] = False
    if "b" in variant:
        info["upsample"].update(
            blend="bilinear_plus_pixel_gated_difference",
            initial_adaptive=INITIAL_ADAPTIVE,
        )
    return info


class PixelBlend(nn.Module):
    """One spatial gate per decoder level, shared over channels at each pixel."""

    def __init__(self, channels):
        super().__init__()
        self.gate = nn.Conv2d(2 * channels, 1, 1)
        nn.init.zeros_(self.gate.weight)
        nn.init.constant_(
            self.gate.bias, math.log(INITIAL_ADAPTIVE / (1 - INITIAL_ADAPTIVE))
        )

    def forward(self, bilinear, adaptive):
        logits = self.gate(torch.cat((bilinear, adaptive), dim=1))
        weight = logits.float().sigmoid().to(bilinear.dtype)
        return bilinear + weight * (adaptive - bilinear)


def install(net, variant):
    # Build the same ASIM, Q/K projections and AMSP with the same RNG streams.
    v2.install(net, variant)
    if "a" in variant:
        for block in net.asim:
            block.outer_residual = False
    if "b" in variant:
        with torch.random.fork_rng(devices=[]):
            net.blend = nn.ModuleList(PixelBlend(up.out_channels) for up in net.up)

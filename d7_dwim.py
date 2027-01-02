"""Directional wavelet interaction in the three V2 skips, without an outer residual."""

import torch
from torch import nn
from torch.nn import functional as F

import d7_abc_v2 as v2

VERSION = "dwim_up_amsp_v1"
KERNELS = ((1, 7), (7, 1), (3, 3))


def adaptation(variant):
    info = v2.adaptation(variant)
    if "a" in variant:
        info.update(
            version=VERSION,
            skip={
                "name": "dwim",
                "reduction": 4,
                "outer_residual": False,
                "haar": "orthonormal_replicate_right_bottom",
                "detail_order": ["LH_rows_high", "HL_cols_high", "HH"],
                "kernels": [list(k) for k in KERNELS],
                "gate": "abs_concat_pointwise_2sigmoid_split",
            },
        )
    return info


def haar4(a, b, c, d):
    # Symmetric orthonormal 4x4 transform: its inverse is the same matrix.
    return (
        (a + b + c + d) * 0.5,
        (a + b - c - d) * 0.5,
        (a - b + c - d) * 0.5,
        (a - b - c + d) * 0.5,
    )


def dwt(x):
    """LH responds to horizontal edges, HL to vertical edges."""
    h, w = x.shape[-2:]
    if h % 2 or w % 2:
        x = F.pad(x, (0, w % 2, 0, h % 2), mode="replicate")
    return haar4(
        x[..., ::2, ::2], x[..., ::2, 1::2], x[..., 1::2, ::2], x[..., 1::2, 1::2]
    )


def idwt(ll, lh, hl, hh):
    pixels = torch.stack(haar4(ll, lh, hl, hh), dim=2).flatten(1, 2)
    return F.pixel_shuffle(pixels, 2)


class DirectionalPair(nn.Module):
    def __init__(self, width, kernel):
        super().__init__()

        def branch():
            return nn.Sequential(
                nn.Conv2d(
                    width,
                    width,
                    kernel,
                    padding=tuple(k // 2 for k in kernel),
                    groups=width,
                ),
                nn.GELU(),
            )

        self.low = branch()
        self.detail = branch()
        self.gate = nn.Conv2d(2 * width, 2 * width, 1)
        # Initial gains are exactly one. Only the conditioning path discards signs.
        nn.init.zeros_(self.gate.weight)
        nn.init.zeros_(self.gate.bias)

    def forward(self, ll, band):
        lfeat, detail = self.low(ll), self.detail(band)
        context = torch.cat((lfeat.abs(), detail.abs()), dim=1)
        gl, gh = (2 * self.gate(context).sigmoid()).chunk(2, dim=1)
        return lfeat * gl, detail * gh


class DWIM(nn.Module):
    def __init__(self, channels):
        super().__init__()
        width = channels // 4
        self.reduce = nn.Conv2d(channels, width, 1, bias=False)
        self.pairs = nn.ModuleList(DirectionalPair(width, k) for k in KERNELS)
        self.merge_low = nn.Conv2d(3 * width, width, 1)
        self.merge_high = nn.Conv2d(3 * width, 3 * width, 1)
        self.expand = nn.Conv2d(width, channels, 1, bias=False)

    def forward(self, x):
        h, w = x.shape[-2:]
        z = self.reduce(x)
        ll, *bands = dwt(z.float())
        pairs = [pair(ll, band) for pair, band in zip(self.pairs, bands, strict=True)]
        low, high = zip(*pairs)
        ll = self.merge_low(torch.cat(low, 1))
        details = self.merge_high(torch.cat(high, 1)).float().chunk(3, dim=1)
        out = idwt(ll.float(), *details)[..., :h, :w]
        return self.expand(out.to(z.dtype))


def install(net, variant):
    # V2 initializes B and C in independent RNG streams. Preserve both exactly.
    v2.install(net, variant.replace("a", ""))
    if "a" in variant:
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(
                (torch.initial_seed() + 1) % 2**64
            )
            net.dwim = nn.ModuleList(DWIM(c) for c in net.spatial.channels[:3])

"""Discrete V2-derived cells. One shared topology per level family, independent weights."""

import torch
import torch.nn.functional as F
from torch import nn

from d7_abc_v2 import ASIM, AdaptiveUpsample

# Conditional choices are bundled so crossover cannot create inactive genes.
SPACE = {
    "a_edge": ("fft", "dw3+fft", "dw5|fft", "dilated*fft", "dw7>fft", "fft>dw3"),
    "a_mask": ("fixed", "learned", "adaptive"),
    "a_bands": ("cross", "self", "low_to_high", "high_to_low"),
    "a_skip": ("identity", "scaled", "none"),
    "b_path": ("local3", "local5", "local7", "shuffle", "grid"),
    "b_side": ("single", "bilinear+mean", "bilinear+gate", "shuffle+concat"),
    "b_guide": ("raw_pre", "skip_pre", "raw_post", "skip_post"),
    "b_fusion": ("concat", "sum", "complement"),
    "b_refine": ("identity", "dw3", "inverted"),
    "c_paths": (
        "dw3,pool1",
        "dw5,strip,pool2",
        "dw3,dilated,global",
        "dw3,pool4,pool2,pool1",
        "dw5,strip,dilated,global",
    ),
    "c_edges": ("parallel", "cascade", "dense", "split"),
    "c_fusion": ("spatial", "group", "channel"),
    "c_skip": ("identity", "none", "scaled"),
}
VERSION = "d7_v2_evolution_1"


def validate(genes):
    if set(genes) != set(SPACE) or any(
        genes[k] not in choices for k, choices in SPACE.items()
    ):
        raise ValueError("Invalid NAS topology")
    if genes["b_path"] == "shuffle" and genes["b_side"] == "shuffle+concat":
        raise ValueError("Duplicate shuffle branch")


def dw(c, kind):
    if kind == "strip":
        return nn.Sequential(
            nn.Conv2d(c, c, (1, 5), padding=(0, 2), groups=c),
            nn.Conv2d(c, c, (5, 1), padding=(2, 0), groups=c),
        )
    k, d = (3, 2) if kind == "dilated" else (int(kind[-1]), 1)
    return nn.Conv2d(c, c, k, padding=d * (k // 2), dilation=d, groups=c)


class Residual(nn.Module):
    def __init__(self, c, kind):
        super().__init__()
        self.gain = (
            nn.Parameter(torch.ones(1, c, 1, 1))
            if kind == "scaled"
            else int(kind == "identity")
        )

    def forward(self, x, y):
        return self.gain * x + y


class Spectrum(ASIM):
    """Positive real gains preserve phase. Cutoffs are radial, including for adaptive bands."""

    def __init__(self, c, genes):
        super().__init__(c)
        self.outer_residual = False
        self.mode = genes["a_bands"]
        width = c // 4
        if genes["a_mask"] == "learned":
            self.bias = nn.Parameter(torch.zeros(1, width, 1, 1))
        elif genes["a_mask"] == "adaptive":
            self.adjust = nn.Conv2d(width, width, 1)

    def spectral_gain(self, magnitude, spatial_width):
        fy = torch.fft.fftfreq(magnitude.size(-2), device=magnitude.device)[:, None]
        fx = torch.fft.rfftfreq(spatial_width, device=magnitude.device)[None, :]
        shift = getattr(self, "bias", 0.0)
        if hasattr(self, "adjust"):
            shift = self.adjust(torch.log1p(magnitude.mean((-2, -1), keepdim=True)))
        cut = 0.25 + 0.15 * torch.tanh(shift) if torch.is_tensor(shift) else 0.25
        m = torch.sigmoid((cut - torch.hypot(fy, fx)) / 0.05)
        lo = 2 * m * self.low(torch.log1p(magnitude * m)).sigmoid()
        hi = 2 * (1 - m) * self.high(torch.log1p(magnitude * (1 - m))).sigmoid()
        # Two distinct gates even when the same source drives both bands.
        src_l = hi if self.mode in ("cross", "high_to_low") else lo
        src_h = lo if self.mode in ("cross", "low_to_high") else hi
        return (
            lo * self.from_high(torch.log1p(magnitude * src_l)).sigmoid()
            + hi * self.from_low(torch.log1p(magnitude * src_h)).sigmoid()
        )


class SkipCell(nn.Module):
    def __init__(self, c, g):
        super().__init__()
        self.edge = g["a_edge"]
        self.fft = Spectrum(c, g)
        self.skip = Residual(c, g["a_skip"])
        if self.edge != "fft":
            op = self.edge[4:] if self.edge.startswith("fft>") else self.edge[:-4]
            self.spatial = dw(c, op)
        if "|" in self.edge:
            self.merge = nn.Conv2d(2 * c, c, 1)

    def forward(self, x):
        if self.edge == "fft":
            y = self.fft(x)
        elif self.edge.startswith("fft>"):
            y = self.spatial(self.fft(x))
        elif ">" in self.edge:
            y = self.fft(self.spatial(x))
        else:
            a, b = self.spatial(x), self.fft(x)
            if "|" in self.edge:
                y = self.merge(torch.cat((a, b), 1))
            elif "*" in self.edge:
                y = a.sigmoid() * b
            else:
                y = a + b
        return self.skip(x, y)


def shuffle(c):
    return nn.Sequential(nn.Conv2d(c, c * 4, 1), nn.PixelShuffle(2))


class Grid(nn.Module):
    """Predict one bounded subpixel displacement per output site in coarse pixels."""

    def __init__(self, c):
        super().__init__()
        self.delta = nn.Sequential(nn.Conv2d(c, 8, 1), nn.PixelShuffle(2))
        nn.init.zeros_(self.delta[0].weight)
        nn.init.zeros_(self.delta[0].bias)

    def forward(self, x):
        delta = self.delta(x)
        n, c, h, w = x.shape
        with torch.autocast(device_type=x.device.type, enabled=False):
            base = F.affine_grid(
                torch.eye(2, 3, device=x.device).expand(n, -1, -1),
                (n, c, 2 * h, 2 * w),
                align_corners=False,
            )
            offset = delta.float().permute(0, 2, 3, 1).tanh() * base.new_tensor(
                [1 / w, 1 / h]
            )
            out = F.grid_sample(
                x.float(), base + offset, padding_mode="border", align_corners=False
            )
        return out.to(x.dtype)


class UpCell(nn.Module):
    """Local cross-attention, learned grids or shuffle with an optional second path."""

    def __init__(self, skip, coarse, c, g):
        super().__init__()
        path = g["b_path"]
        self.local = path.startswith("local")
        self.pre = g["b_guide"].endswith("pre")
        self.side = g["b_side"]
        if self.local:
            self.main = AdaptiveUpsample(skip, coarse)
            self.main.kernel = int(path[-1])
        else:
            self.main = shuffle(c) if path == "shuffle" else Grid(c)
        self.guide = nn.Conv2d(skip, c, 1)
        if self.side == "shuffle+concat":
            self.extra = shuffle(c)
            self.merge = nn.Conv2d(2 * c, c, 1)
        elif self.side == "bilinear+gate":
            self.gate = nn.Conv2d(2 * c, 1, 1)
        self.refine = {
            "identity": nn.Identity,
            "dw3": lambda: dw(c, "dw3"),
            "inverted": lambda: nn.Sequential(
                nn.Conv2d(c, 2 * c, 1),
                nn.SiLU(),
                dw(2 * c, "dw3"),
                nn.SiLU(),
                nn.Conv2d(2 * c, c, 1),
            ),
        }[g["b_refine"]]()

    def forward(self, skip, coarse, value):
        h, w = skip.shape[-2:]
        guide = self.guide(skip)
        if self.pre:
            value = value * (
                2 * F.adaptive_avg_pool2d(guide, value.shape[-2:]).sigmoid()
            )
        y = (
            self.main(skip, coarse, value)
            if self.local
            else self.main(value)[..., :h, :w]
        )
        if self.side == "shuffle+concat":
            y = self.merge(torch.cat((y, self.extra(value)[..., :h, :w]), 1))
        elif self.side.startswith("bilinear"):
            other = F.interpolate(value, (h, w), mode="bilinear", align_corners=False)
            alpha = (
                self.gate(torch.cat((y, other), 1)).sigmoid()
                if hasattr(self, "gate")
                else 0.5
            )
            y = alpha * y + (1 - alpha) * other
        if not self.pre:
            y = y * (2 * guide.sigmoid())
        return self.refine(y)


class Join(nn.Module):
    """Retain the original D7 decoder input width, including the 320/256 pair."""

    def __init__(self, skip, c, mode):
        super().__init__()
        self.mode = mode
        if mode == "sum":
            self.align = nn.Conv2d(c, skip, 1)
        elif mode == "complement":
            self.gate = nn.Conv2d(skip + c, 1, 1)

    def forward(self, skip, up):
        if self.mode == "sum":
            skip = skip + self.align(up)
        elif self.mode == "complement":
            a = self.gate(torch.cat((skip, up), 1)).sigmoid()
            skip, up = 2 * a * skip, 2 * (1 - a) * up
        return torch.cat((skip, up), 1)


class Context(nn.Module):
    def __init__(self, c, kind):
        super().__init__()
        self.op = nn.Conv2d(c, c, 1)
        self.grid = int(kind[-1]) if kind.startswith("pool") else None
        if not self.grid:
            self.attn = nn.MultiheadAttention(c, 4, batch_first=True)

    def forward(self, x):
        if self.grid:
            size = tuple(min(d, self.grid) for d in x.shape[-2:])
            return F.interpolate(
                self.op(F.adaptive_avg_pool2d(x, size)),
                x.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )
        z = self.op(x).flatten(2).transpose(1, 2)
        y = self.attn(z, z, z, need_weights=False)[0]
        return y.transpose(1, 2).reshape_as(x)


class Bridge(nn.Module):
    def __init__(self, c, g):
        super().__init__()
        self.edges = g["c_edges"]
        paths = g["c_paths"].split(",")
        n = len(paths)
        width = 96
        self.groups = {"spatial": 1, "group": 8, "channel": width}[g["c_fusion"]]
        self.reduce = nn.Conv2d(c, width * n if self.edges == "split" else width, 1)
        self.ops = nn.ModuleList(
            Context(width, p) if p.startswith("pool") or p == "global" else dw(width, p)
            for p in paths
        )
        self.mix = nn.Sequential(
            nn.Conv2d(n * width, width, 1),
            nn.GELU(),
            nn.Conv2d(width, n * self.groups, 1),
        )
        self.expand = nn.Conv2d(width, c, 1)
        self.skip = Residual(c, g["c_skip"])

    def forward(self, x):
        z = self.reduce(x)
        paths = []
        inputs = (
            z.chunk(len(self.ops), 1) if self.edges == "split" else [z] * len(self.ops)
        )
        for op, source in zip(self.ops, inputs, strict=True):
            if paths and self.edges == "cascade":
                source = paths[-1]
            if paths and self.edges == "dense":
                source = source + torch.stack(paths).mean(0)
            paths.append(op(source))
        n = len(paths)
        weights = (
            self.mix(torch.cat(paths, 1))
            .unflatten(1, (self.groups, n))
            .float()
            .softmax(2)
        )
        stack = torch.stack(paths, 2).unflatten(1, (self.groups, -1))
        y = (stack * weights.unsqueeze(2).to(stack.dtype)).sum(3).flatten(1, 2)
        return self.skip(x, self.expand(y))


def install(net, genes, variant):
    validate(genes)
    if net.backbone != "d7_abc_v2" or variant not in (
        "a",
        "b",
        "c",
        "ab",
        "ac",
        "bc",
        "abc",
    ):
        raise ValueError("Expected V2 module switches")
    for i, letter in enumerate("abc", 1):
        if letter not in variant:
            continue
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(
                (torch.initial_seed() + i) % 2**64
            )
            sizes = net.spatial.channels
            if letter == "a":
                net.asim = nn.ModuleList(SkipCell(c, genes) for c in sizes[:3])
            if letter == "b":
                net.raw_query = genes["b_guide"].startswith("raw")
                net.reassembly = nn.ModuleList(
                    UpCell(s, u.in_channels, u.out_channels, genes)
                    for s, u in zip(sizes[:3], net.up, strict=True)
                )
                net.adaptive_fusion = nn.ModuleList(
                    Join(s, u.out_channels, genes["b_fusion"])
                    for s, u in zip(sizes[:3], net.up, strict=True)
                )
            if letter == "c":
                net.decoders[3] = Bridge(sizes[3], genes)

"""D7 skip, decoder and bottleneck modules. Requires only stock PyTorch."""

import math

import torch
import torch.nn.functional as F
from torch import nn

from fundus_abc import LayerNorm2d

VERSION = "bodconv_csda_asssm_v1"
DIRECTION_WEIGHT = 0.05
SCALE_WEIGHT = 0.1


def adaptation(variant):
    return {
        "blocks": VERSION,
        "decoder": "conv_csda_512_256_128_64"
        if "b" in variant
        else "plain_double_conv_512_256_128_64",
        "direction_weight": DIRECTION_WEIGHT if "a" in variant else 0.0,
        "scale_weight": SCALE_WEIGHT if "c" in variant else 0.0,
    }


class BODConv(nn.Module):
    """A. One normal field defines both five-tap deformable line kernels."""

    def __init__(self, channels):
        super().__init__()
        self.normal = nn.Sequential(
            LayerNorm2d(channels),
            nn.Conv2d(channels, channels, 3, padding=1, groups=channels),
            nn.SiLU(),
            nn.Conv2d(channels, 2, 1),
        )
        self.lines = nn.Conv2d(
            2 * channels,
            2 * channels,
            (1, 5),
            stride=(1, 5),
            groups=2 * channels,
            bias=False,
        )
        self.fuse = nn.Conv2d(2 * channels, channels, 1, bias=False)
        self.gain = nn.Parameter(torch.tensor(1e-3))

    @staticmethod
    def sample(x, n):
        # Grid order is (x,y). Sampling at p + r*d directly implements
        # offsets r*d - base for d = normal and its orthogonal tangent.
        b, c, h, w = x.shape
        yy, xx = torch.meshgrid(
            torch.arange(h, device=x.device),
            torch.arange(w, device=x.device),
            indexing="ij",
        )
        center = torch.stack((xx, yy), -1).float() + 0.5
        t = torch.stack((n[:, 1], -n[:, 0]), 1)
        axes = torch.stack((n, t), 1).movedim(2, -1)
        r = torch.arange(-2, 3, device=x.device, dtype=torch.float32)
        points = center[:, :, None, :] + axes[..., None, :] * r[:, None]
        grid = points * points.new_tensor([2 / w, 2 / h]) - 1
        samples = F.grid_sample(
            x.float(),
            grid.reshape(b, 2 * h, w * 5, 2),
            padding_mode="border",
            align_corners=False,
        )
        return (
            samples.reshape(b, c, 2, h, w * 5)
            .transpose(1, 2)
            .reshape(b, 2 * c, h, w * 5)
        )

    def forward(self, x):
        n = F.normalize(self.normal(x).float(), dim=1, eps=1e-3)
        samples = self.sample(x, n)
        return x + self.gain * self.fuse(self.lines(samples)), n


class CSDA(nn.Module):
    """B. Per-head channel attention over disjoint center and surround supports."""

    def __init__(self, channels):
        super().__init__()
        self.dim = 8
        self.heads = channels // self.dim
        self.qkv = nn.Sequential(
            nn.Conv2d(channels, 3 * channels, 1, bias=False),
            nn.Conv2d(
                3 * channels,
                3 * channels,
                3,
                padding=1,
                groups=3 * channels,
                bias=False,
            ),
        )
        self.mix = nn.Parameter(torch.zeros(1, self.heads, 1, 1, 1, 1))
        self.out = nn.Conv2d(channels, channels, 1, bias=False)

    @staticmethod
    def neighborhoods(m):
        def sums(x, k):
            return F.avg_pool2d(x, k, 1, k // 2, divisor_override=1)

        valid = m.new_ones((1, 1, *m.shape[-2:]))
        inner, n = sums(m, 3), sums(valid, 3)
        outer = sums(m, 5) - inner
        return inner / n, outer / (sums(valid, 5) - n).clamp_min(1)

    def forward(self, x):
        b, c, h, w = x.shape
        q, k, v = (
            self.qkv(x).reshape(b, 3, self.heads, self.dim, h, w).float().unbind(1)
        )
        m = (q.unsqueeze(3) * k.unsqueeze(2)).flatten(1, 3)
        center, ring = self.neighborhoods(m)

        def attention(t):
            return t.view(b, self.heads, self.dim, self.dim, h, w).softmax(dim=3)

        diff = attention(center) - self.mix.sigmoid() * attention(ring)
        out = (diff * v.unsqueeze(2)).sum(3).reshape(b, c, h, w)
        return x + self.out(out)


class ASSSM(nn.Module):
    """C. Cup/disc width and height control a bidirectional diagonal SSM."""

    def __init__(self):
        super().__init__()
        self.edge = nn.Parameter(torch.full((1, 2, 64, 1, 1), -2.0))
        self.scale = nn.Linear(512, 4)
        self.feat = nn.Sequential(
            LayerNorm2d(512),
            nn.Conv2d(512, 128, 1),
            nn.Conv2d(128, 128, 3, padding=1, groups=128),
            nn.SiLU(),
        )
        self.out = nn.Conv2d(128, 512, 1, bias=False)
        self.gain = nn.Parameter(torch.tensor(1e-3))

    def axial(self, u, s):
        # Last axis is the scan line. Each line resets at its own endpoint.
        half = (s.float() * u.shape[-1] / 2).clamp_min(0.5)
        rate = (math.log(2) / half)[..., None, None, None]
        a = torch.exp(-rate - F.softplus(self.edge) * u.diff(dim=-1).abs())

        def seq(x, decay):
            state = [x[..., 0]]
            for i in range(1, x.shape[-1]):
                state.append(torch.lerp(x[..., i], state[-1], decay[..., i - 1]))
            return torch.stack(state, dim=-1)

        return (seq(u, a) + seq(u.flip(-1), a.flip(-1)).flip(-1)) * 0.5

    def forward(self, x):
        s = self.scale(x.mean((2, 3))).float().sigmoid().view(x.shape[0], 2, 2)
        u = self.feat(x).float().unflatten(1, (2, 64))
        w = self.axial(u, s[:, :, 0])
        h = self.axial(u.transpose(3, 4), s[:, :, 1]).transpose(3, 4)
        return x + self.gain * self.out(((w + h) * 0.5).flatten(1, 2)), s


def install(net, variant):
    # Construct after D7 so shared layers keep the control initialization.
    # Separate RNG streams keep each enabled module identical across subsets.
    for offset, letter in enumerate("abc", 1):
        if letter not in variant:
            continue
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(
                (torch.initial_seed() + offset) % (2**64)
            )
            if letter == "a":
                net.bod = nn.ModuleList(BODConv(c) for c in net.spatial.channels[:3])
            elif letter == "b":
                for level, width in enumerate((64, 128, 256)):
                    net.decoders[level][1] = CSDA(width)
            else:
                net.as_ssm = ASSSM()


def _distance(mask, radius=10):
    """Separable squared Euclidean distance transform, truncated outside radius."""
    d = (~mask).float() * (radius**2)
    for _ in range(2):
        d = d.transpose(-2, -1)
        width = d.shape[-1]
        pad = F.pad(d, (radius, radius), value=radius**2)
        for step in range(1, radius + 1):
            lo, hi = radius - step, radius + step
            d = torch.minimum(
                d,
                torch.minimum(pad[..., lo : lo + width], pad[..., hi : hi + width])
                + step**2,
            )
    return d.sqrt()


@torch.no_grad()
def normal_target(mask, valid):
    """Outward unit normals of the nearest valid contour, ignoring exact ties."""
    inside, outside = _distance(torch.cat([mask, ~mask], 1)).chunk(2, 1)
    sdf = inside - outside
    dist = sdf.abs().masked_fill(~valid[..., None, None], float("inf"))
    best, idx = dist.min(1, keepdim=True)
    keep = (best <= 4) & (dist[:, 0:1] != dist[:, 1:2])
    # Smooth each signed field before selecting the nearest structure.
    t = torch.arange(-4, 5, device=sdf.device, dtype=sdf.dtype)
    g = (-0.5 * (t / 1.5).square()).softmax(0)
    kernel = torch.outer(g, g)[None, None]
    smooth = F.conv2d(
        F.pad(sdf.flatten(0, 1)[:, None], (4,) * 4, mode="replicate"), kernel
    ).view_as(sdf)
    dy, dx = torch.gradient(smooth, dim=(-2, -1))
    field = torch.cat([v.gather(1, idx) for v in (dx, dy)], 1)
    keep = keep & (field.norm(dim=1, keepdim=True) > 1e-4)
    return F.normalize(field, dim=1), keep


def extents(mask):
    """Inclusive bounding-box widths and heights as fractions of the ROI."""

    def length(active):
        n = active.size(-1)
        index = torch.arange(n, device=mask.device)
        lo = torch.where(active, index, n).amin(-1)
        hi = torch.where(active, index, -1).amax(-1)
        return (hi - lo + 1).clamp_min(0).float() / n

    return torch.stack([length(mask.any(-2)), length(mask.any(-1))], -1)


def auxiliary_losses(aux, y, valid):
    """Use the transformed masks only during training. No targets enter the network."""
    mask = y > 0.5
    present = mask.flatten(2).any(-1)
    if valid is not None:
        present = present & valid.bool()
    losses = {}
    if aux["normals"]:
        target, keep = normal_target(mask, present)
        terms = []
        for field in aux["normals"]:
            pred = F.interpolate(
                field.float(), size=y.shape[-2:], mode="bilinear", align_corners=False
            )
            error = 1 - F.cosine_similarity(pred, target, dim=1, eps=1e-4)
            terms.append((error * keep[:, 0]).sum() / keep.sum().clamp_min(1))
        losses["direction"] = torch.stack(terms).mean()
    if aux["scale"] is not None:
        error = F.smooth_l1_loss(
            aux["scale"].float(), extents(mask), beta=0.05, reduction="none"
        ).mean(-1)
        losses["scale"] = (error * present).sum() / present.sum().clamp_min(1)
    return losses

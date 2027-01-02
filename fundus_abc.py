"""MiT-B2 U-decoder with spatial, spectral and selective state-space blocks."""

import math

import torch
import torch.nn.functional as F
from torch import nn


class LayerNorm2d(nn.LayerNorm):
    def forward(self, x):
        return super().forward(x.movedim(1, -1)).movedim(-1, 1)


class DirectionalPair(nn.Module):
    def __init__(self, channels, k):
        super().__init__()
        self.horizontal = nn.Conv2d(
            channels, channels, (1, k), padding=(0, k // 2), groups=channels
        )
        self.vertical = nn.Conv2d(
            channels, channels, (k, 1), padding=(k // 2, 0), groups=channels
        )
        self.mix = nn.Conv2d(2 * channels, channels, 1)

    def forward(self, x):
        h = F.gelu(self.horizontal(x))
        v = F.gelu(self.vertical(x))
        return self.mix(torch.cat((h, v), dim=1))


class SpatialDWConv(nn.Module):
    """A. Two directional receptive fields exchange channel information."""

    def __init__(self, channels):
        super().__init__()
        hidden = channels // 2
        self.pre = nn.Sequential(LayerNorm2d(channels), nn.Conv2d(channels, hidden, 1))
        self.local = DirectionalPair(hidden, 3)
        self.wide = DirectionalPair(hidden, 7)
        self.out = nn.Conv2d(2 * hidden, channels, 1)

    def forward(self, x):
        z = self.pre(x)
        u, v = self.local(z).flatten(2), self.wide(z).flatten(2)
        # Rows index channels, with spatial samples as the vector components.
        with torch.autocast(device_type=x.device.type, enabled=False):
            u, v = u.float(), v.float()
            s = F.normalize(u, dim=-1) @ F.normalize(v, dim=-1).transpose(1, 2)
            local = u + s.softmax(-1) @ v
            wide = v + s.transpose(1, 2).softmax(-1) @ u
        return x + self.out(torch.cat((local, wide), dim=1).reshape_as(x))


class SGFM(nn.Module):
    """B. Complementary FFT filters and low-to-high gating, no identity path."""

    def __init__(self, channels):
        super().__init__()
        self.low = nn.Sequential(nn.Conv2d(channels, channels, 1), nn.GELU())
        self.high = nn.Sequential(nn.Conv2d(channels, channels, 1), nn.GELU())
        self.out = nn.Conv2d(2 * channels, channels, 1)

    @staticmethod
    def split(x):
        h, w = x.shape[-2:]
        with torch.autocast(device_type=x.device.type, enabled=False):
            # Unshifted native FFT grid. DC is exactly one, including even sizes.
            fy = torch.fft.fftfreq(h, device=x.device)[:, None]
            fx = torch.fft.rfftfreq(w, device=x.device)[None, :]
            mask = torch.exp(-(fy.square() + fx.square()) / (2 * 0.05**2))
            spectrum = torch.fft.rfft2(x.float(), norm="ortho")
            low = torch.fft.irfft2(spectrum * mask, s=(h, w), norm="ortho")
            high = torch.fft.irfft2(spectrum * (1 - mask), s=(h, w), norm="ortho")
        return low, high

    def forward(self, x):
        low, high = self.split(x)
        low = self.low(low)
        detail = self.high(high) * low.sigmoid()
        return self.out(torch.cat((low, detail), dim=1))


def affine_scan(decay, drive):
    """Inclusive parallel scan of h[t] = decay[t] * h[t-1] + drive[t].

    Initial state is zero. Compose affine maps in log2(length) steps along
    the last dimension, without dividing by small cumulative products.
    """
    stride = 1
    while stride < drive.size(-1):
        a = decay[..., stride:]
        drive = torch.cat(
            (drive[..., :stride], drive[..., stride:] + a * drive[..., :-stride]), -1
        )
        if 2 * stride < drive.size(-1):
            decay = torch.cat((decay[..., :stride], a * decay[..., :-stride]), -1)
        stride *= 2
    return drive


class SS2D(nn.Module):
    """Four independent selective scans, implemented in stock PyTorch."""

    def __init__(self, width, states=8):
        super().__init__()
        self.states = states
        self.rank = math.ceil(width / 16)
        self.params = nn.Conv1d(
            4 * width, 4 * (self.rank + 2 * states), 1, groups=4, bias=False
        )
        self.step = nn.Conv1d(4 * self.rank, 4 * width, 1, groups=4)
        # Start with positive steps log-uniform in [0.001, 0.1].
        with torch.no_grad():
            dt = (
                torch.empty_like(self.step.bias)
                .uniform_(math.log(0.001), math.log(0.1))
                .exp()
            )
            self.step.bias.copy_(dt.expm1().log())
        rates = torch.arange(1, states + 1, dtype=torch.float32).log()
        self.log_rates = nn.Parameter(rates.repeat(4, width, 1))
        self.direct = nn.Parameter(torch.ones(4, width))

    def forward(self, x):
        b, c, h, w = x.shape
        length = h * w
        with torch.autocast(device_type=x.device.type, enabled=False):
            x = x.float()
            rows = x.flatten(2)
            cols = x.transpose(2, 3).flatten(2)
            axes = torch.stack((rows, cols), 1)
            seq = torch.cat((axes, axes.flip(-1)), dim=1)
            p = self.params(seq.flatten(1, 2)).view(b, 4, -1, length)
            step, write, read = p.split((self.rank, self.states, self.states), dim=2)
            dt = F.softplus(self.step(step.flatten(1, 2))).view_as(seq)
            decay = torch.exp(-self.log_rates.exp()[..., None] * dt.unsqueeze(3))
            drive = (dt * seq).unsqueeze(3) * write.unsqueeze(2)
            state = affine_scan(decay, drive)
            y = (state * read.unsqueeze(2)).sum(3) + self.direct[..., None] * seq
            y = y[:, :2] + y[:, 2:].flip(-1)
            row_out = y[:, 0].reshape(b, c, h, w)
            col_out = y[:, 1].reshape(b, c, w, h).transpose(2, 3)
            return (row_out + col_out) * 0.25


class GlobalGatedSS2D(nn.Module):
    """C. SS2D and GAP gate share an input norm and one outer residual."""

    def __init__(self, channels, width=128):
        super().__init__()
        self.norm = LayerNorm2d(channels)
        # Pointwise convolutions are per-pixel linear maps in NCHW.
        self.spatial = nn.Sequential(
            nn.Conv2d(channels, width, 1),
            nn.Conv2d(width, width, 3, padding=1, groups=width),
            nn.SiLU(),
            SS2D(width),
            LayerNorm2d(width),
        )
        self.gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, width // 4, 1),
            nn.GELU(),
            nn.Conv2d(width // 4, width, 1),
            nn.Sigmoid(),
        )
        self.out = nn.Conv2d(width, channels, 1)

    def forward(self, x):
        z = self.norm(x)
        return x + self.out(self.spatial(z) * self.gate(z))


def decoder(in_channels):
    return nn.Sequential(
        nn.Conv2d(in_channels, 64, 3, padding=1, bias=False),
        nn.GroupNorm(8, 64),
        nn.SiLU(),
    )


def resize(x, size):
    return F.interpolate(x, size, mode="bilinear", align_corners=False)


class FundusABC(nn.Module):
    """Training returns S1..S4 in order. Evaluation returns only S1 logits."""

    def __init__(self):
        super().__init__()
        from segbone import mit_b2

        self.encoder = mit_b2(pretrained=False)
        dims = (64, 128, 320, 512)
        self.a = nn.ModuleList(SpatialDWConv(c) for c in dims)
        self.b = nn.ModuleList(SGFM(c) for c in dims[:3])
        self.fuse = nn.ModuleList(nn.Conv2d(2 * c, 64, 1) for c in dims[:3])
        self.c = GlobalGatedSS2D(dims[-1])
        self.decoders = nn.ModuleList(decoder(c) for c in (128, 128, 128, 512))
        self.heads = nn.ModuleList(nn.Conv2d(64, 2, 1) for _ in dims)

    def forward(self, x):
        features = self.encoder(x)
        d = self.decoders[3](self.c(self.a[3](features[3])))
        levels = [d]
        for i in (2, 1, 0):
            f = features[i]
            skip = self.fuse[i](torch.cat((self.a[i](f), self.b[i](f)), dim=1))
            d = self.decoders[i](torch.cat((skip, resize(d, f.shape[-2:])), dim=1))
            levels.append(d)
        size = x.shape[-2:]
        if not self.training:
            return resize(self.heads[0](d), size)
        return tuple(
            resize(head(f), size) for head, f in zip(self.heads, reversed(levels))
        )

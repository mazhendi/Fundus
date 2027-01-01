"""D7 v2: spectral skips, local adaptive upsampling and a multi-scale bridge."""

import torch
import torch.nn.functional as F
from torch import nn

VERSION = "asim_up_amsp_v1"
CUTOFF, TRANSITION = 0.25, 0.05
KEY_DIM = 32
POOL_SIZES = (4, 2, 1)


def adaptation(variant):
    return {
        "decoder": "amsp_512_double_conv_256_128_64"
        if "c" in variant
        else "plain_double_conv_512_256_128_64",
        "version": VERSION,
        "skip": {
            "name": "asim",
            "reduction": 4,
            "cutoff": CUTOFF,
            "transition": TRANSITION,
        }
        if "a" in variant
        else "raw",
        "upsample": {
            "name": "local_attention",
            "kernel": 3,
            "key_dim": KEY_DIM,
            "padding": "replicate",
        }
        if "b" in variant
        else "bilinear",
        "bridge": {"name": "amsp", "width": 128, "pools": list(POOL_SIZES)}
        if "c" in variant
        else "double_conv",
    }


class ASIM(nn.Module):
    """Cross-gate complementary frequency bands without changing their phase."""

    cutoff = CUTOFF
    residual = 1.0
    cross = True

    def __init__(self, channels):
        super().__init__()
        self.outer_residual = True
        width = channels // 4
        self.reduce = nn.Conv2d(channels, width, 1, bias=False)
        self.low = nn.Conv2d(width, width, 1)
        self.high = nn.Conv2d(width, width, 1)
        self.from_low = nn.Conv2d(width, width, 1)
        self.from_high = nn.Conv2d(width, width, 1)
        self.expand = nn.Conv2d(width, channels, 1, bias=False)

    def spectral_gain(self, magnitude, spatial_width):
        h = magnitude.shape[-2]
        fy = torch.fft.fftfreq(h, device=magnitude.device)[:, None]
        fx = torch.fft.rfftfreq(spatial_width, device=magnitude.device)[None, :]
        mask = torch.sigmoid((self.cutoff - torch.hypot(fy, fx)) / TRANSITION)
        # Pointwise channel mixing respects conjugate symmetry. Keep band
        # amplitudes non-negative and use log compression for the DC peak.
        lo = mask * 2 * self.low(torch.log1p(magnitude * mask)).sigmoid()
        hi = (1 - mask) * 2 * self.high(torch.log1p(magnitude * (1 - mask))).sigmoid()
        gate_l = self.from_low(torch.log1p(magnitude * lo)).sigmoid()
        gate_h = self.from_high(torch.log1p(magnitude * hi)).sigmoid()
        if not self.cross:
            return lo * gate_l + hi * gate_h
        return lo * gate_h + hi * gate_l

    def forward(self, x):
        z = self.reduce(x)
        with torch.autocast(device_type=x.device.type, enabled=False):
            spectrum = torch.fft.rfft2(z.float(), norm="ortho")
            # Z times the real gain equals polar(new amplitude, original
            # phase) and avoids angle/division at zero-magnitude bins.
            filtered = spectrum * self.spectral_gain(spectrum.abs(), z.shape[-1])
            y = torch.fft.irfft2(filtered, s=z.shape[-2:], norm="ortho")
        transformed = self.expand(y.to(z.dtype))
        if self.residual != 1:
            x = x * self.residual
        return x + transformed if self.outer_residual else transformed


class AdaptiveUpsample(nn.Module):
    """Four independent fine queries per coarse parent share its 3x3 K/V patch."""

    def __init__(self, skip_channels, coarse_channels):
        super().__init__()
        self.query = nn.Conv2d(skip_channels, KEY_DIM, 1)
        self.key = nn.Conv2d(coarse_channels, KEY_DIM, 1, bias=False)

    kernel = 3

    @staticmethod
    def patches(x, kernel=3):
        n, c, h, w = x.shape
        tiles = F.unfold(F.pad(x, (kernel // 2,) * 4, mode="replicate"), kernel)
        return tiles.reshape(n, c, kernel**2, h * w).permute(0, 3, 2, 1)

    def forward(self, skip, coarse, value):
        n, c, h, w = value.shape
        height, width = skip.shape[-2:]
        dh, dw = 2 * h - height, 2 * w - width
        if dh not in (0, 1) or dw not in (0, 1):
            raise ValueError("Expected adjacent MiT feature resolutions")
        q = F.pad(self.query(skip), (0, dw, 0, dh))
        q = F.pixel_unshuffle(q, 2).reshape(n, KEY_DIM, 4, h * w).permute(0, 3, 2, 1)
        k = self.patches(self.key(coarse), self.kernel)
        scores = (q * (KEY_DIM**-0.5)) @ k.transpose(-1, -2)
        weights = scores.float().softmax(dim=-1).to(value.dtype)
        out = weights @ self.patches(value, self.kernel)
        out = out.permute(0, 3, 2, 1).reshape(n, c * 4, h, w)
        return F.pixel_shuffle(out, 2)[..., :height, :width]


class AMSP(nn.Module):
    """One native path and three context grids, weighted separately at each site."""

    pools = POOL_SIZES

    def __init__(self, channels=512, width=128):
        super().__init__()
        self.reduce = nn.Conv2d(channels, width, 1)
        self.local = nn.Conv2d(width, width, 3, padding=1, groups=width)
        self.context = nn.ModuleList(nn.Conv2d(width, width, 1) for _ in POOL_SIZES)
        self.mix = nn.Sequential(
            nn.Conv2d(width * 4, width, 1),
            nn.GELU(),
            nn.Conv2d(width, 4, 1),
            nn.Softmax(dim=1),
        )
        self.expand = nn.Conv2d(width, channels, 1)

    def forward(self, x):
        z = self.reduce(x)
        size = z.shape[-2:]
        paths = [self.local(z)]
        for grid, project in zip(self.pools, self.context):
            target = tuple(min(grid, dim) for dim in size)
            pooled = project(F.adaptive_avg_pool2d(z, target))
            paths.append(
                F.interpolate(pooled, size, mode="bilinear", align_corners=False)
            )
        return x + self.expand(self.fuse(paths))

    def fuse(self, paths):
        weights = self.mix(torch.cat(paths, dim=1))
        return (weights.unsqueeze(2) * torch.stack(paths, dim=1)).sum(dim=1)


def install(net, variant, *, bridge=AMSP):
    # D7 is fully initialized first. Keep shared weights, data RNG and each
    # optional block's initialization invariant to the other two switches.
    for offset, letter in enumerate("abc", 1):
        if letter not in variant:
            continue
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(
                (torch.initial_seed() + offset) % (2**64)
            )
            channels = net.spatial.channels
            if letter == "a":
                net.asim = nn.ModuleList(ASIM(c) for c in channels[:3])
            elif letter == "b":
                net.reassembly = nn.ModuleList(
                    AdaptiveUpsample(c, up.in_channels)
                    for c, up in zip(channels[:3], net.up)
                )
            else:
                net.decoders[3] = bridge(channels[3])

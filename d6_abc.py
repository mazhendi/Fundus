"""D6 ablations. A operates on projections, B and C read the same native D2/S2."""

import torch
import torch.nn.functional as F
from torch import nn

from fundus_abc import SS2D, LayerNorm2d, affine_scan


def projection(cin, cout):
    """Start each added path at the unmodified D6 function."""
    layer = nn.Conv2d(cin, cout, 1, bias=False)
    nn.init.zeros_(layer.weight)
    return layer


class MDC(nn.Module):
    """A: three zero-DC spatial moments of one learned kernel per channel."""

    def __init__(self, channels):
        super().__init__()
        width = min(32, channels // 4)
        self.reduce = nn.Conv2d(channels, width, 1)
        self.weights = nn.Sequential(
            nn.Conv2d(width, width, 3, padding=1, groups=width),
            nn.SiLU(),
            nn.Conv2d(width, 3 * width, 1),
            nn.Tanh(),
        )
        self.logits = nn.Parameter(torch.zeros(width, 5, 5))
        y, x = torch.meshgrid(torch.arange(-2, 3), torch.arange(-2, 3), indexing="ij")
        self.register_buffer("coords", torch.stack([x, y, x * x + y * y]).float())
        self.out = projection(width, channels)

    def kernels(self):
        symmetric = (self.logits + self.logits.flip((-2, -1))) * 0.5
        k = symmetric.flatten(1).softmax(1).view_as(symmetric)
        x, y, radius2 = self.coords
        mu2 = (k * radius2).sum((-2, -1), keepdim=True)
        return torch.stack((k * x, k * y, k * (radius2 - mu2)), dim=1)

    def forward(self, feature):
        x = self.reduce(feature)
        b, c, h, w = x.shape
        alpha = self.weights(x).reshape(b, c, 3, h, w)
        # Interleaved x,y,r outputs for each feature channel.
        responses = F.conv2d(
            F.pad(x, (2, 2, 2, 2), mode="replicate"),
            self.kernels().reshape(c * 3, 1, 5, 5),
            groups=c,
        )
        return feature + self.out((responses.view_as(alpha) * alpha).sum(2))


class RCA(nn.Module):
    """B: shared local QK affinity, three region-wise normalizations, two contrasts."""

    def __init__(self, heads=4, dim=8, window=9):
        super().__init__()
        self.heads, self.dim, self.window = heads, dim, window
        width = heads * dim
        self.query = nn.Conv2d(64, width, 1)
        self.kv = nn.Conv2d(64, width * 2, 1)
        self.out = projection(width * 2, 64)

    @staticmethod
    def masks(s2, size):
        pc, pd = (
            F.interpolate(
                s2.detach().float(), size=size, mode="bilinear", align_corners=False
            )
            .sigmoid()
            .chunk(2, dim=1)
        )
        return torch.cat((pc * pd, (1 - pc) * pd, 1 - pd), dim=1)

    def forward(self, f1, d2, s2):
        b, _, h, w = f1.shape
        n, heads, dim = h * w, self.heads, self.dim
        q = self.query(F.interpolate(d2, (h, w), mode="bilinear", align_corners=False))
        k, v = self.kv(f1).chunk(2, dim=1)
        m = self.masks(s2, (h, w))

        def windows(t):
            return F.unfold(t, self.window, padding=self.window // 2)

        # Each query has a partial 9x9 window at the image border. Exclude padding
        # from both the softmax and the estimate of paired regional support.
        with torch.autocast(device_type=f1.device.type, enabled=False):
            mask = windows(m).reshape(b, 3, -1, n).permute(0, 3, 1, 2)
            valid = mask.sum(2, keepdim=True) > 0
            mass = mask.sum(-1) / valid.sum(-1)
            log_mask = mask.clamp_min(1e-7).log().masked_fill(~valid, -torch.inf)
            q = q.float().reshape(b, heads, dim, n).transpose(2, 3).unsqueeze(-2)
            keys = windows(k.float()).reshape(b, heads, dim, -1, n).movedim(-1, 2)
            logits = (q @ keys) * (dim**-0.5)
            attn = (logits + log_mask[:, None]).softmax(-1)
            values = (
                windows(v.float()).reshape(b, heads, dim, -1, n).permute(0, 1, 4, 3, 2)
            )
            regions = attn @ values  # batch, head, query, region, channel
            support = 2 * (mass[..., :-1] * mass[..., 1:]).sqrt()
            diff = (regions[..., :-1, :] - regions[..., 1:, :]) * support[
                :, None, :, :, None
            ]
            contrast = diff.permute(0, 3, 1, 4, 2).reshape(b, 2 * heads * dim, h, w)
        return self.out(contrast)


class NestedScan(SS2D):
    """Four directional SS2D recurrences with separate state per row/column."""

    def __init__(self, cup):
        super().__init__(32)
        self.cup = cup
        # Positive transition penalties. Cup uses both edges, disc only OD.
        self.strength = nn.Parameter(torch.zeros(2 if cup else 1))

    def log_gate(self, prob):
        edges = torch.diff(prob, dim=-1, prepend=prob[..., :1]).abs()
        if not self.cup:
            edges = edges[:, :, 1:]
        return -(edges * F.softplus(self.strength)[None, None, :, None]).sum(
            2, keepdim=True
        )

    def forward(self, x, prob):
        b, c, h, w = x.shape

        def sequences(t):
            axes = torch.stack((t.flatten(2), t.transpose(2, 3).flatten(2)), 1)
            return torch.cat((axes, axes.flip(-1)), dim=1)

        with torch.autocast(device_type=x.device.type, enabled=False):
            seq = sequences(x.float())
            p = self.params(seq.flatten(1, 2)).view(b, 4, -1, h * w)
            step, write, read = p.split((self.rank, self.states, self.states), dim=2)
            dt = F.softplus(self.step(step.flatten(1, 2))).view_as(seq)
            gate = self.log_gate(sequences(prob.float()))
            decay = torch.exp(
                gate.unsqueeze(3) - self.log_rates.exp()[..., None] * dt.unsqueeze(3)
            )
            drive = (dt * seq).unsqueeze(3) * write.unsqueeze(2)

            def scan(directions, length):
                # A separate zero initial state per line prevents row wrap.
                a = decay[:, directions].unflatten(-1, (-1, length))
                u = drive[:, directions].unflatten(-1, (-1, length))
                return affine_scan(a, u).flatten(-2)

            row = scan(slice(0, None, 2), w)
            col = scan(slice(1, None, 2), h)
            state = torch.stack((row, col), 2).flatten(1, 2)
            y = (state * read.unsqueeze(2)).sum(3) + self.direct[..., None] * seq
            y = y[:, :2] + y[:, 2:].flip(-1)
            return (
                y[:, 0].reshape(b, c, h, w)
                + y[:, 1].reshape(b, c, w, h).transpose(2, 3)
            ) * 0.25


class NSSM(nn.Module):
    """C: nested transition guidance from native-resolution S2 logits."""

    def __init__(self):
        super().__init__()
        self.pre = nn.Sequential(
            LayerNorm2d(64),
            nn.Conv2d(64, 64, 1),
            nn.Conv2d(64, 64, 3, padding=1, groups=64),
            nn.SiLU(),
        )
        self.cup, self.disc = NestedScan(True), NestedScan(False)
        self.out = projection(64, 64)

    def forward(self, d2, s2):
        prob = s2.detach().float().sigmoid()
        cup, disc = self.pre(d2).chunk(2, dim=1)
        features = torch.cat((self.cup(cup, prob), self.disc(disc, prob)), dim=1)
        return d2 + self.out(features)

"""AnatoDINO-B: frozen DINOv2, spatial CNN, and independent A/B/C ablations."""

import math

import torch
import torch.nn.functional as F
from torch import nn

from dino_b14 import DinoB14

SCREENS = ("d2", "d3", "d4", "d5")
D7_VARIANTS = (
    "d7_abc", "d7_abc_v2", "d7_abc_v3", "d7_abc_v4",
    "d7_abc_v5", "d7_abc_v6", "d7_abc_v7", "d7_abc_v8", "d7_abc_v9",
    "d7_dwim",
)
PLAIN_DECODERS = ("d7", "d8", "d9", *D7_VARIANTS)
BACKBONES = (*SCREENS, "d6", *PLAIN_DECODERS)
VARIANTS = ("none", "a", "b", "c", "ab", "ac", "bc", "abc")


def resize(x, size):
    return F.interpolate(x, size=size, mode="bilinear", align_corners=False)


def conv(cin, cout, stride=1):
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, stride=stride, padding=1, bias=False),
        nn.GroupNorm(8, cout),
        nn.SiLU(),
    )


def sample(x, offsets, radius=2.0):
    """Sample K points per target pixel in normalized ROI coordinates.

    Offsets are bounded by radius in *source* grid cells. FP32 coordinates
    preserve subpixel precision under AMP. Return B,C,H,W,K.
    """
    n, pairs, h, w = offsets.shape
    points = pairs // 2
    with torch.autocast(device_type=x.device.type, enabled=False):
        gx = (torch.arange(w, device=x.device).float() + 0.5) * (2 / w) - 1
        gy = (torch.arange(h, device=x.device).float() + 0.5) * (2 / h) - 1
        yy, xx = torch.meshgrid(gy, gx, indexing="ij")
        base = torch.stack((xx, yy), -1).unsqueeze(2)
        delta = offsets.float().reshape(n, points, 2, h, w).permute(0, 3, 4, 1, 2)
        scale = delta.new_tensor([2 * radius / x.size(-1), 2 * radius / x.size(-2)])
        grid = (base + delta.tanh() * scale).reshape(n, h, w * points, 2)
        values = F.grid_sample(
            x.float(), grid, padding_mode="border", align_corners=False
        )
    return values.reshape(n, -1, h, w, points)


class Fusion(nn.Module):
    """Spatial projection, with a semantic projection only for dual encoders."""

    def __init__(self, channels, *, spatial_only=None):
        super().__init__()
        self.spatial = nn.Conv2d(spatial_only or channels // 2, channels, 1)
        self.value = None if spatial_only else nn.Conv2d(768, channels, 1)
        self.adapter = None

    def forward(self, f, t=None):
        x = self.spatial(f)
        if self.value is None:
            return x
        v = self.value(t)
        if self.adapter is None:
            return x + resize(v, x.shape[-2:])
        return self.adapter(x, t, v)


class AGFA(nn.Module):
    """A. CNN queries attend to four displaced DINO key/value samples."""

    def __init__(self, channels):
        super().__init__()
        d = 32
        self.query = nn.Conv2d(channels, d, 1)
        self.key = nn.Conv2d(768, d, 1, bias=False)
        self.offset = nn.Conv2d(channels, 8, 3, padding=1)
        self.gate = nn.Conv2d(channels, channels, 1)
        # Distinct starting locations avoid a symmetric, zero-gradient softmax.
        nn.init.zeros_(self.offset.weight)
        with torch.no_grad():
            self.offset.bias.copy_(
                torch.tensor([1, 0, -1, 0, 0, 1, 0, -1]) * math.atanh(0.5)
            )

    def forward(self, x, t, v):
        q = self.query(x)
        kv = sample(torch.cat((self.key(t), v), 1), self.offset(x))
        k, values = kv.split([q.size(1), v.size(1)], dim=1)
        score = (q.float().unsqueeze(-1) * k).sum(1, keepdim=True) / math.sqrt(
            q.size(1)
        )
        z = (score.softmax(-1) * values).sum(-1).to(x.dtype)
        return x + self.gate(z).sigmoid() * z


class DCRM(nn.Module):
    """B. Separate disc/cup queries, simultaneous exchange, spatial readout."""

    def __init__(self, width=128, queries=4):
        super().__init__()
        self.project = nn.Conv2d(512, width, 1)
        self.disc = nn.Parameter(0.02 * torch.randn(1, queries, width))
        self.cup = nn.Parameter(0.02 * torch.randn(1, queries, width))
        self.read_disc, self.read_cup, self.update_disc, self.update_cup, self.write = (
            nn.MultiheadAttention(width, 4, batch_first=True) for _ in range(5)
        )
        self.out = nn.Conv2d(width, 512, 1)

    def forward(self, e):
        x = self.project(e).flatten(2).transpose(1, 2)
        d = self.read_disc(self.disc.expand(len(e), -1, -1), x, x, need_weights=False)[
            0
        ]
        c = self.read_cup(self.cup.expand(len(e), -1, -1), x, x, need_weights=False)[0]
        disc = d + self.update_disc(d, c, c, need_weights=False)[0]
        cup = c + self.update_cup(c, d, d, need_weights=False)[0]
        tokens = torch.cat((disc, cup), 1)
        z = self.write(x, tokens, tokens, need_weights=False)[0]
        return e + self.out(z.transpose(1, 2).reshape(len(e), -1, *e.shape[-2:]))


class UBR(nn.Module):
    """C. Gate a learned correction using uncertainty in the native S2 logits."""

    def __init__(self):
        super().__init__()
        self.detail = nn.Conv2d(32, 32, 1)
        self.offset = nn.Conv2d(96, 2, 3, padding=1)
        self.correct = nn.Sequential(
            nn.Conv2d(32, 64, 3, padding=1), nn.GELU(), nn.Conv2d(64, 64, 1)
        )

    @staticmethod
    def uncertainty(s2, size):
        p = resize(s2.float(), size).sigmoid()
        return (4 * p * (1 - p)).amax(1, keepdim=True)

    def forward(self, d1, f1, s2):
        u = self.uncertainty(s2, d1.shape[-2:])
        p = self.detail(f1)
        offset = self.offset(torch.cat((p, d1), 1))
        z = sample(p, offset).squeeze(-1).to(p.dtype)
        return d1 + u.to(d1.dtype) * self.correct(z)


class AnatoDINO(nn.Module):
    def __init__(self, modules="abc", backbone="d1"):
        super().__init__()
        if backbone not in ("d1", *BACKBONES) or (
            backbone not in ("d1", "d6", *D7_VARIANTS) and modules != "none"
        ):
            raise ValueError(
                "Expected D1/D6 or a D2-D5/D7-D9 control with modules=none"
            )
        self.backbone = backbone
        if modules not in VARIANTS:
            raise ValueError(f"Unknown module combination: {modules}")
        if backbone in ("d6", *PLAIN_DECODERS):
            from spatial_backbones import MiTSpatial

            self.encoder = None
            self.spatial = MiTSpatial()
            if backbone in PLAIN_DECODERS:
                self._init_plain_decoder()
                if backbone == "d7_abc":
                    from d7_abc import install

                    install(self, modules)
                elif backbone == "d7_dwim":
                    from d7_dwim import install

                    install(self, modules)
                elif backbone == "d7_abc_v2":
                    from d7_abc_v2 import install

                    install(self, modules)
                elif backbone == "d7_abc_v3":
                    from d7_abc_v3 import install

                    install(self, modules)
                elif backbone == "d7_abc_v9":
                    from d7_abc_v9 import install

                    install(self, modules)
                elif backbone == "d7_abc_v8":
                    from d7_abc_v8 import install

                    install(self, modules)
                elif backbone == "d7_abc_v7":
                    from d7_abc_v7 import install

                    install(self, modules)
                elif backbone == "d7_abc_v6":
                    from d7_abc_v6 import install

                    install(self, modules)
                elif backbone == "d7_abc_v5":
                    from d7_abc_v5 import install

                    install(self, modules)
                elif backbone == "d7_abc_v4":
                    from d7_abc_v4 import install

                    install(self, modules)
                return
            self.fuse = nn.ModuleList(
                Fusion(out, spatial_only=cin)
                for cin, out in zip(self.spatial.channels, (64, 128, 256, 512))
            )
            self._init_decoder()
            self.b = nn.Identity()
            self.c = None
            self.mdc = self.rca = self.nssm = None
            if modules != "none":
                from d6_abc import MDC, NSSM, RCA

                # Use the same initial weights for each module across ablations.
                with torch.random.fork_rng(devices=[]):
                    a = nn.ModuleList(MDC(ch) for ch in (64, 128, 256, 512))
                    b, c = RCA(), NSSM()
                if "a" in modules:
                    self.mdc = a
                if "b" in modules:
                    self.rca = b
                if "c" in modules:
                    self.nssm = c
            return
        self.encoder = DinoB14().requires_grad_(False).eval()
        self.register_buffer(
            "mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        )
        self.register_buffer(
            "std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        )
        self.stem = conv(3, 32, 2)
        self.stages = nn.ModuleList(
            nn.Sequential(conv(cin, cout, 2), conv(cout, cout))
            for cin, cout in zip((32, 32, 64, 128), (32, 64, 128, 256))
        )
        dims = (64, 128, 256, 512)
        self.fuse = nn.ModuleList(Fusion(c) for c in dims)
        self._init_decoder()
        # Keep the initialization of shared layers and each optional block
        # identical for a given seed, independent of the other switches.
        adapters = [AGFA(c) for c in dims]
        b, c = DCRM(), UBR()
        if "a" in modules:
            for fuse, adapter in zip(self.fuse, adapters):
                fuse.adapter = adapter
        self.b = b if "b" in modules else nn.Identity()
        self.c = c if "c" in modules else None

        # Configure after the common layers to preserve D1 decoder initialization.
        self.spatial = None
        if backbone == "d2":
            self.encoder.enable_lora()
        elif backbone == "d3":
            for block in self.encoder.blocks[-3:]:
                block.requires_grad_(True)
        elif backbone in ("d4", "d5"):
            from spatial_backbones import MiTSpatial, ResNet18

            del self.stem, self.stages
            self.spatial = ResNet18() if backbone == "d4" else MiTSpatial()
            for fusion, cin, cout in zip(self.fuse, self.spatial.channels, dims):
                fusion.spatial = nn.Conv2d(cin, cout, 1)
        self.train()

    def _init_plain_decoder(self):
        """D7 through D9 share all four decoder blocks and auxiliary heads."""
        widths = (64, 128, 256, 512)
        self.supervised_heads = len(widths)
        channels = self.spatial.channels
        self.up = nn.ModuleList(
            nn.Conv2d(deep, shallow, 1)
            for deep, shallow in zip(widths[1:], widths[:-1])
        )
        self.decoders = nn.ModuleList()
        for i, width in enumerate(widths):
            # Direct encoder skips, including the original 320-channel F3.
            cin = channels[i] + (width if i < 3 else 0)
            self.decoders.append(nn.Sequential(conv(cin, width), conv(width, width)))
        self.heads = nn.ModuleList(nn.Conv2d(width, 2, 1) for width in widths)

        if self.backbone in ("d8", "d9"):
            # Preserve the D7 initialization of shared layers, including S2-S4.
            # Replace the 1/4 head rather than adding a fifth supervision term.
            self.refine = nn.Sequential(conv(64, 32), conv(32, 32))
            self.heads[0] = nn.Conv2d(32, 2, 1)
        if self.backbone == "d9":
            # Match D8 at the same seed, including the 64 decoder input channels.
            # The new RGB path and its 16 kernel slices start independently.
            self.stem = nn.Sequential(conv(3, 16, stride=2), conv(16, 16))
            wide = nn.Conv2d(80, 32, 3, padding=1, bias=False)
            with torch.no_grad():
                wide.weight[:, :64].copy_(self.refine[0][0].weight)
            self.refine[0][0] = wide

    def _forward_plain_decoder(self, x, return_aux=False):
        features = self.spatial(x)
        normals, scale = [], None
        bridge = features[3]
        if hasattr(self, "as_ssm"):
            bridge, scale = self.as_ssm(bridge)
        d = self.decoders[3](bridge)
        levels = [d]
        for i in (2, 1, 0):
            skip = features[i]
            if hasattr(self, "bod"):
                skip, field = self.bod[i](skip)
                normals.append(field)
            if hasattr(self, "asim"):
                skip = self.asim[i](skip)
            elif hasattr(self, "dwim"):
                skip = self.dwim[i](skip)
            if hasattr(self, "reassembly"):
                # D7's existing pointwise projection supplies the coarse values.
                # In V4 and V6, localization uses the raw encoder feature.
                raw_query = self.backbone in ("d7_abc_v4", "d7_abc_v6") or getattr(
                    self, "raw_query", False
                )
                query_input = features[i] if raw_query else skip
                up = self.reassembly[i](query_input, d, self.up[i](d))
                if hasattr(self, "blend"):
                    # Same D7 projection on both paths. Match the original order
                    # (resize then project) on the bilinear path even under AMP.
                    bilinear = self.up[i](resize(d, skip.shape[-2:]))
                    up = self.blend[i](bilinear, up)
            else:
                up = self.up[i](resize(d, skip.shape[-2:]))
            fused = (
                self.adaptive_fusion[i](skip, up)
                if hasattr(self, "adaptive_fusion")
                else torch.cat((skip, up), dim=1)
            )
            d = self.decoders[i](fused)
            levels.append(d)
        size = x.shape[-2:]
        if self.backbone in ("d8", "d9"):
            half = tuple((n + 1) // 2 for n in size)
            up = resize(d, half)
            if self.backbone == "d9":
                # Use the exact same augmented RGB tensor as the MiT branch.
                up = torch.cat((up, self.stem(x)), dim=1)
            levels[-1] = self.refine(up)
        if not self.training:
            return resize(self.heads[0](levels[-1]), size)
        logits = tuple(
            self.heads[i](levels[-1 - i])
            if i and getattr(self, "native_aux", False)
            else resize(self.heads[i](levels[-1 - i]), size)
            for i in range(self.supervised_heads)
        )
        if return_aux:
            return logits, {"normals": normals, "scale": scale}
        return logits

    def _init_decoder(self):
        self.decoders = nn.ModuleList(conv(c, 64) for c in (128, 192, 320, 512))
        self.heads = nn.ModuleList(nn.Conv2d(64, 2, 1) for _ in range(4))

    def train(self, mode=True):
        super().train(mode)
        if self.encoder is None:
            return self
        self.encoder.eval()
        if self.backbone == "d3":
            for block in self.encoder.blocks[-3:]:
                block.train(mode)
        elif self.backbone == "d2":
            for block in self.encoder.blocks:
                block.attn.lora.train(mode)
        return self

    def load_pretrained(self, weights):
        if self.encoder is not None:
            self.encoder.load_pretrained(weights)
        elif weights != "imagenet":
            raise ValueError("D6/D7/D8/D9 use the same ImageNet MiT-B2 as D0/D5")
        if self.spatial is not None:
            self.spatial.load_imagenet()

    def spatial_features(self, x):
        if self.spatial is not None:
            if self.backbone == "d4":
                x = ((x + 1) * 0.5 - self.mean) / self.std
            return self.spatial(x)
        f = self.stem(x)
        features = []
        for stage in self.stages:
            f = stage(f)
            features.append(f)
        return features

    def forward(self, x, *, return_aux=False):
        if self.backbone in PLAIN_DECODERS:
            return self._forward_plain_decoder(x, return_aux)
        size = x.shape[-2:]
        tokens = [None] * 4
        if self.encoder is not None:
            # Both views see the same augmented ROI. Plan B supplies [-1,1].
            view = resize((x + 1) * 0.5, (280, 280))
            tokens = self.encoder((view - self.mean) / self.std)
        features = self.spatial_features(x)
        fused = [fuse(f, t) for fuse, f, t in zip(self.fuse, features, tokens)]

        raw_f1 = fused[0]
        if self.backbone == "d6" and self.mdc is not None:
            fused = [module(f) for module, f in zip(self.mdc, fused)]
        d = self.decoders[3](self.b(fused[3]))
        levels = [d]
        s2 = None
        for i in (2, 1, 0):
            skip = fused[i]
            if (
                i == 0
                and self.backbone == "d6"
                and (self.rca is not None or self.nssm is not None)
            ):
                # Use the original D2 and its head in parallel, including at inference.
                s2 = self.heads[1](d)
                if self.rca is not None:
                    skip = skip + self.rca(raw_f1, d, s2)
                if self.nssm is not None:
                    d = self.nssm(d, s2)
            d = self.decoders[i](torch.cat((skip, resize(d, skip.shape[-2:])), 1))
            levels.append(d)
        d1, d2, d3, d4 = reversed(levels)
        # S2 remains a feature input to C at inference; S3/S4 are training-only.
        if s2 is None and (self.training or self.c is not None):
            s2 = self.heads[1](d2)
        if self.c is not None:
            d1 = self.c(d1, features[0], s2)
        s1 = resize(self.heads[0](d1), size)
        if not self.training:
            return s1
        return (
            s1,
            resize(s2, size),
            resize(self.heads[2](d3), size),
            resize(self.heads[3](d4), size),
        )

"""D7 V6: parallel spectral skips and raw-query upsampling with adaptive fusion."""

import torch
from torch import nn

import d7_abc_v2 as v2

VERSION = "asim_raw_query_fusion_amsp_v1"
HIDDEN = 16


def adaptation(variant):
    info = v2.adaptation(variant)
    if "b" in variant:
        info["version"] = VERSION
        info["upsample"].update(
            query="raw_encoder",
            fusion="pointwise_gelu_pointwise_2softmax_concat",
            hidden=HIDDEN,
            initial_gains=[1.0, 1.0],
        )
    return info


class AdaptiveFusion(nn.Module):
    """Keep both channel banks, even at F3 where their widths differ (320/256)."""

    def __init__(self, skip_channels, up_channels):
        super().__init__()
        self.logits = nn.Sequential(
            nn.Conv2d(skip_channels + up_channels, HIDDEN, 1),
            nn.GELU(),
            nn.Conv2d(HIDDEN, 2, 1),
        )
        # Equal initial gains preserve the scale of ordinary concatenation.
        nn.init.zeros_(self.logits[-1].weight)
        nn.init.zeros_(self.logits[-1].bias)

    def forward(self, skip, up):
        logits = self.logits(torch.cat((skip, up), dim=1))
        gains = 2 * logits.float().softmax(dim=1)
        return torch.cat(
            (skip * gains[:, :1].to(skip.dtype), up * gains[:, 1:].to(up.dtype)),
            dim=1,
        )


def install(net, variant):
    # All original V2 layers retain their seeds. Only B owns the new fusion.
    v2.install(net, variant)
    if "b" in variant:
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(
                (torch.initial_seed() + 4) % 2**64
            )
            net.adaptive_fusion = nn.ModuleList(
                AdaptiveFusion(c, up.out_channels)
                for c, up in zip(net.spatial.channels[:3], net.up, strict=True)
            )

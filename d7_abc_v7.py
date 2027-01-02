"""D7 V7 changes only the scale selection in V2's bottleneck."""

import torch
from torch import nn

import d7_abc_v2 as v2

GROUPS = 8
VERSION = "asim_up_grouped_amsp_g8_v1"


def adaptation(variant):
    info = v2.adaptation(variant)
    if "c" in variant:
        info.update(version=VERSION, decoder="grouped_amsp_512_double_conv_256_128_64")
        info["bridge"].update(
            name="grouped_amsp",
            groups=GROUPS,
            channels_per_group=info["bridge"]["width"] // GROUPS,
            normalization="per_pixel_per_group_over_scales",
            gate_init="repeat_v2",
        )
    return info


class GroupedAMSP(v2.AMSP):
    """Give each channel group its own four-way spatial scale distribution."""

    def __init__(self, channels=512, width=128, groups=GROUPS):
        if groups < 1 or width % groups:
            raise ValueError("groups must be positive and divide the bridge width")
        super().__init__(channels, width)
        self.groups = groups
        # Keep the four paths, projection and residual exactly as initialized by V2.
        # Repeated rows start equal but have independent gradients after training.
        base = self.mix[2]
        scales = base.out_channels
        head = nn.Conv2d(width, groups * scales, 1)
        with torch.no_grad():
            head.weight.copy_(base.weight.repeat(groups, 1, 1, 1))
            head.bias.copy_(base.bias.repeat(groups))
        self.mix = nn.Sequential(
            self.mix[0],
            self.mix[1],
            head,
            nn.Unflatten(1, (groups, scales)),
            nn.Softmax(dim=2),
        )

    def fuse(self, paths):
        # [N,G,S,H,W] weights act only on S, never on groups or coordinates.
        weights = self.mix(torch.cat(paths, dim=1))
        features = torch.stack(paths, dim=2).unflatten(1, (self.groups, -1))
        # [N,G,C/G,S,H,W] -> [N,C,H,W]
        return (features * weights.unsqueeze(2)).sum(dim=3).flatten(1, 2)


def install(net, variant):
    v2.install(net, variant, bridge=GroupedAMSP)

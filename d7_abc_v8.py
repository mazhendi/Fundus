"""D7 V8: keep V2 until the second convolution block of D1."""

from copy import deepcopy

import torch
from torch import nn

import d7_abc_v2 as v2

VERSION = "v2_d1_split_conv2_v1"


def adaptation(variant):
    info = v2.adaptation(variant)
    info.update(
        version=VERSION,
        d1={
            "shared": "conv1",
            "task_specific": "conv2_groupnorm_silu",
            "tasks": ["oc", "od"],
            "init": "duplicate_v2_conv2",
            "s1": "grouped_1x1",
        },
    )
    return info


class SplitConv2(nn.Module):
    """Same initial function, independent OC and OD filters and norm parameters."""

    def __init__(self, block):
        super().__init__()
        self.oc = block
        self.od = deepcopy(block)

    def forward(self, x):
        return torch.cat((self.oc(x), self.od(x)), dim=1)


def install(net, variant):
    v2.install(net, variant)
    net.decoders[0][1] = SplitConv2(net.decoders[0][1])

    # S1 still has the original two 1x1 filters. Route each to its own
    # 64-channel slice without a cross-task projection or extra parameters.
    head = net.heads[0]
    with torch.random.fork_rng(devices=[]):
        grouped = nn.Conv2d(2 * head.in_channels, 2, 1, groups=2)
    grouped.load_state_dict(head.state_dict())
    net.heads[0] = grouped

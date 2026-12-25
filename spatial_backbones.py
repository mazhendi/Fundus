"""Spatial branches for D4/D5, returning four strides (4, 8, 16, 32)."""

import hashlib
from pathlib import Path

import torch
from torch import nn

RESNET_SHA = "f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec"
RESNET_URL = "https://download.pytorch.org/models/resnet18-f37072fd.pth"


def resnet_weights():
    path = Path(torch.hub.get_dir()) / "checkpoints" / RESNET_URL.split("/")[-1]
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.hub.download_url_to_file(RESNET_URL, str(path), hash_prefix=RESNET_SHA)
    if hashlib.sha256(path.read_bytes()).hexdigest() != RESNET_SHA:
        raise ValueError(f"Invalid ResNet-18 weights: {path}")
    return path


class BasicBlock(nn.Module):
    def __init__(self, cin, cout, stride):
        super().__init__()
        self.conv1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(cout)
        self.conv2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(cout)
        self.downsample = (
            nn.Identity()
            if stride == 1
            else nn.Sequential(
                nn.Conv2d(cin, cout, 1, stride, bias=False), nn.BatchNorm2d(cout)
            )
        )

    def forward(self, x):
        h = self.bn1(self.conv1(x)).relu()
        return (self.bn2(self.conv2(h)) + self.downsample(x)).relu()


class ResNet18(nn.Module):
    """ImageNet ResNet-18 without pooling/classification head or torchvision dependency."""

    channels = (64, 128, 256, 512)

    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 64, 7, 2, 3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.pool = nn.MaxPool2d(3, 2, 1)
        cin = 64
        for i, cout in enumerate(self.channels, 1):
            stage = nn.Sequential(
                BasicBlock(cin, cout, 1 if i == 1 else 2), BasicBlock(cout, cout, 1)
            )
            setattr(self, f"layer{i}", stage)
            cin = cout

    def load_imagenet(self):
        state = torch.load(resnet_weights(), map_location="cpu", weights_only=True)
        del state["fc.weight"], state["fc.bias"]
        self.load_state_dict(state, strict=True)

    def forward(self, x):
        x = self.pool(self.bn1(self.conv1(x)).relu())
        features = []
        for stage in (self.layer1, self.layer2, self.layer3, self.layer4):
            x = stage(x)
            features.append(x)
        return features


class MiTSpatial(nn.Module):
    channels = (64, 128, 320, 512)

    def __init__(self):
        super().__init__()
        from segbone import mit_b2

        self.encoder = mit_b2(pretrained=False)

    def load_imagenet(self):
        # Use exactly the same source and checksum as historical D0.
        from model import initialize

        initialize(self, "imagenet")

    def forward(self, x):
        return self.encoder(x)

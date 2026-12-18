"""Fundus ROI adapter for the authors' unmodified SegDINO-S DPT."""

import hashlib
import sys
from pathlib import Path

import torch
from torch import nn

from setup_segdino import VENDOR, WEIGHTS, check_sources


class SegDinoS(nn.Module):
    def __init__(self):
        super().__init__()
        check_sources()
        # DINOv3 uses absolute imports inside its own package.
        if str(VENDOR) not in sys.path:
            sys.path.insert(0, str(VENDOR))
        import dinov3

        if Path(dinov3.__file__).resolve().parent != VENDOR / "dinov3":
            raise ImportError("Another dinov3 package is already loaded")
        from dinov3.hub.backbones import dinov3_vits16

        from _segdino_vendor.dpt import DPT

        self.net = DPT(
            encoder_size="small",
            backbone=dinov3_vits16(pretrained=False),
            patch_size=16,
            decoder_channels=256,
            use_bn=False,
            nclass=2,
        )
        for name, values in [
            ("mean", (0.485, 0.456, 0.406)),
            ("std", (0.229, 0.224, 0.225)),
        ]:
            self.register_buffer(
                name, torch.tensor(values).view(1, 3, 1, 1), persistent=False
            )

    def load_pretrained(self, weights):
        path = Path(weights)
        if not path.is_file():
            raise FileNotFoundError(
                f"Missing {path}. Request the official DINOv3 ViT-S/16 LVD-1689M "
                f"weights from https://github.com/facebookresearch/dinov3 and save as {WEIGHTS}"
            )
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if not digest.startswith("08c60483"):
            raise ValueError(
                f"Expected official ViT-S/16 SHA256 prefix 08c60483, got {digest}"
            )
        state = torch.load(path, weights_only=True, map_location="cpu")
        self.net.backbone.load_state_dict(state, strict=True)
        print("Loaded DINOv3 ViT-S/16, SHA256", digest, flush=True)

    def forward(self, x):
        if any(side % 16 for side in x.shape[-2:]):
            raise ValueError("SegDINO-S requires dimensions divisible by 16")
        # ROI and strong augmentation operate on [-1, 1]. Normalize exactly once.
        return self.net(((x + 1) * 0.5 - self.mean) / self.std)

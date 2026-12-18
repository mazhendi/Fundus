"""Fundus ROI adapter for the authors' unmodified SegDINO-S DPT."""

import hashlib
import io
import sys
from pathlib import Path

import torch
from torch import nn

from setup_segdino import VENDOR, check_sources

# facebook/dinov3-vits16-pretrain-lvd1689m, revision
# 114c1379950215c8b35dfcd4e90a5c251dde0d32, model.safetensors (LFS SHA-256).
HF_SHA256 = "4610ad75edef83e75afdebf162d148dc628045ea6cbb83d67d4708c709c4f91d"


def from_huggingface(tensors, backbone):
    """Map the official ViT-S/16 export back to Meta's original module names."""
    source = dict(tensors)
    state = {
        "cls_token": source.pop("embeddings.cls_token"),
        "mask_token": source.pop("embeddings.mask_token").squeeze(1),
        "storage_tokens": source.pop("embeddings.register_tokens"),
        # Transformers regenerates RoPE frequencies. Meta persists these buffers.
        "rope_embed.periods": backbone.rope_embed.periods,
    }
    for suffix in ("weight", "bias"):
        state["patch_embed.proj." + suffix] = source.pop(
            "embeddings.patch_embeddings." + suffix
        )
        state["norm." + suffix] = source.pop("norm." + suffix)
    for i, block in enumerate(backbone.blocks):
        src, dst = f"layer.{i}.", f"blocks.{i}."
        for old, new in (
            ("norm1", "norm1"),
            ("norm2", "norm2"),
            ("attention.o_proj", "attn.proj"),
            ("mlp.up_proj", "mlp.fc1"),
            ("mlp.down_proj", "mlp.fc2"),
        ):
            for suffix in (".weight", ".bias"):
                state[dst + new + suffix] = source.pop(src + old + suffix)
        for j in (1, 2):
            state[dst + f"ls{j}.gamma"] = source.pop(src + f"layer_scale{j}.lambda1")
        attention = src + "attention."
        fused = dst + "attn.qkv."
        state[fused + "weight"] = torch.cat(
            [source.pop(attention + part + "_proj.weight") for part in "qkv"]
        )
        # Meta masks the K bias permanently. HF omits it altogether.
        q = source.pop(attention + "q_proj.bias")
        v = source.pop(attention + "v_proj.bias")
        state[fused + "bias"] = torch.cat([q, torch.zeros_like(q), v])
        state[fused + "bias_mask"] = block.attn.qkv.bias_mask
    if source:
        raise ValueError(f"Unexpected DINOv3 tensors: {sorted(source)}")
    return state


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
            source = (
                "https://huggingface.co/facebook/dinov3-vits16-pretrain-lvd1689m"
                if path.suffix == ".safetensors"
                else "https://github.com/facebookresearch/dinov3"
            )
            raise FileNotFoundError(
                f"Missing {path}. Request official DINOv3 ViT-S/16 LVD-1689M weights from {source}"
            )
        data = path.read_bytes()
        digest = hashlib.sha256(data).hexdigest()
        if path.suffix == ".safetensors":
            if digest != HF_SHA256:
                raise ValueError(f"Official HF ViT-S/16 SHA256 mismatch: {digest}")
            from safetensors.torch import load

            state = from_huggingface(load(data), self.net.backbone)
        else:
            if not digest.startswith("08c60483"):
                raise ValueError(
                    f"Expected official ViT-S/16 SHA256 prefix 08c60483, got {digest}"
                )
            state = torch.load(io.BytesIO(data), weights_only=True, map_location="cpu")
        self.net.backbone.load_state_dict(state, strict=True)
        print("Loaded DINOv3 ViT-S/16, SHA256", digest, flush=True)

    def forward(self, x):
        if any(side % 16 for side in x.shape[-2:]):
            raise ValueError("SegDINO-S requires dimensions divisible by 16")
        # ROI and strong augmentation operate on [-1, 1]. Normalize exactly once.
        return self.net(((x + 1) * 0.5 - self.mean) / self.std)

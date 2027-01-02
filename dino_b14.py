"""DINOv2 ViT-B/14 (no registers), using PyTorch SDPA.

State names and interpolation match facebookresearch/dinov2's dinov2_vitb14.
No torch.hub remote code, xFormers, or torchvision needed.
"""

from hashlib import sha256
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

FILENAME = "dinov2_vitb14_pretrain.pth"
URL = "https://dl.fbaipublicfiles.com/dinov2/dinov2_vitb14/" + FILENAME
SHA256 = "0b8b82f85de91b424aded121c7e1dcc2b7bc6d0adeea651bf73a13307fad8c73"


def verified_path(weights="dinov2"):
    if weights == "dinov2":
        path = Path(torch.hub.get_dir()) / "checkpoints" / FILENAME
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            torch.hub.download_url_to_file(URL, str(path), hash_prefix=SHA256)
    else:
        path = Path(weights)
    digest = sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    if digest.hexdigest() != SHA256:
        raise ValueError(f"Invalid DINOv2-B/14 SHA-256: {path}")
    return path


LORA_RANK = 8
LORA_ALPHA = 16


class QVLoRA(nn.Module):
    """Independent low-rank updates to Q and V. Start at zero residual."""

    def __init__(self):
        super().__init__()

        def branch():
            down = nn.Linear(768, LORA_RANK, bias=False)
            up = nn.Linear(LORA_RANK, 768, bias=False)
            nn.init.zeros_(up.weight)
            return nn.Sequential(down, up)

        self.q = branch()
        self.v = branch()

    def forward(self, x):
        scale = LORA_ALPHA / LORA_RANK
        return self.q(x) * scale, self.v(x) * scale


class Attention(nn.Module):
    def __init__(self):
        super().__init__()
        self.qkv = nn.Linear(768, 3 * 768)
        self.proj = nn.Linear(768, 768)
        self.lora = None

    def forward(self, x):
        b, n, c = x.shape
        q, k, v = self.qkv(x).view(b, n, 3, 12, 64).permute(2, 0, 3, 1, 4)
        if self.lora is not None:
            dq, dv = self.lora(x)
            q = q + dq.reshape(b, n, 12, 64).transpose(1, 2)
            v = v + dv.reshape(b, n, 12, 64).transpose(1, 2)
        y = F.scaled_dot_product_attention(q, k, v)
        return self.proj(y.transpose(1, 2).reshape(b, n, c))


class Scale(nn.Module):
    def __init__(self):
        super().__init__()
        self.gamma = nn.Parameter(torch.ones(768))

    def forward(self, x):
        return self.gamma * x


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm1 = nn.LayerNorm(768, eps=1e-6)
        self.attn = Attention()
        self.ls1 = Scale()
        self.norm2 = nn.LayerNorm(768, eps=1e-6)
        self.mlp = nn.Sequential()
        self.mlp.add_module("fc1", nn.Linear(768, 3072))
        self.mlp.add_module("act", nn.GELU())
        self.mlp.add_module("fc2", nn.Linear(3072, 768))
        self.ls2 = Scale()

    def forward(self, x):
        x = x + self.ls1(self.attn(self.norm1(x)))
        return x + self.ls2(self.mlp(self.norm2(x)))


class DinoB14(nn.Module):
    """Return four normalized, class-token-free 20x20 feature maps."""

    def __init__(self):
        super().__init__()
        self.patch_embed = nn.Module()
        self.patch_embed.proj = nn.Conv2d(3, 768, 14, stride=14)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, 768))
        self.mask_token = nn.Parameter(torch.zeros(1, 768))
        self.pos_embed = nn.Parameter(torch.zeros(1, 1370, 768))
        self.blocks = nn.ModuleList(Block() for _ in range(12))
        self.norm = nn.LayerNorm(768, eps=1e-6)
        self.requires_grad_(False).eval()

    def load_pretrained(self, weights):
        state = torch.load(
            verified_path(weights), map_location="cpu", weights_only=True
        )
        # The official checkpoint predates our LoRA branches.
        state = dict(state)
        state.update({k: v for k, v in self.state_dict().items() if ".lora." in k})
        self.load_state_dict(state, strict=True)

    def enable_lora(self):
        for block in self.blocks:
            block.attn.lora = QVLoRA()

    def forward(self, x):
        if x.shape[-2:] != (280, 280):
            raise ValueError("Expected 280 x 280 DINO input")
        patches = self.patch_embed.proj(x).flatten(2).transpose(1, 2)
        # Original 518-pixel grid, including DINOv2's 0.1 interpolation offset.
        pos = self.pos_embed[:, 1:].transpose(1, 2).reshape(1, 768, 37, 37)
        pos = F.interpolate(
            pos.float(), scale_factor=20.1 / 37, mode="bicubic", align_corners=False
        )
        pos = torch.cat((self.pos_embed[:, :1], pos.flatten(2).transpose(1, 2)), 1)
        t = torch.cat((self.cls_token.expand(len(x), -1, -1), patches), 1) + pos
        maps = []
        for i, layer in enumerate(self.blocks, 1):
            t = layer(t)
            if i % 3 == 0:
                maps.append(
                    self.norm(t)[:, 1:].transpose(1, 2).reshape(-1, 768, 20, 20)
                )
        return maps


if __name__ == "__main__":
    print(verified_path(), SHA256)

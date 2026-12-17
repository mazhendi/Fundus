"""Source-only model selection for DoFE four-domain ROI segmentation."""
import argparse
import random
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from segbone import mit_b2


def pairs(root, domain, split):
    base = root / f'Domain{domain}' / split / 'ROIs'
    imgs = sorted((base / 'image').glob('*.png'))
    masks = {x.name: x for x in (base / 'mask').glob('*.png')}
    if not imgs or {x.name for x in imgs} != masks.keys():
        raise ValueError(f'Empty or unmatched images and masks: {base}')
    return [(p, masks[p.name]) for p in imgs]


def source_split(root, target, seed):
    rng = random.Random(seed)
    train, val = [], []
    for domain in range(1, 5):
        if domain == target:
            continue
        rows = pairs(root, domain, 'train')
        rng.shuffle(rows)
        k = max(1, round(len(rows) * .1))
        if k >= len(rows):
            raise ValueError('Insufficient source samples')
        val.extend(rows[:k])
        train.extend(rows[k:])
    return train, val


class ROI(Dataset):
    def __init__(self, rows, size, augment=False):
        self.rows, self.size, self.augment = rows, (size, size), augment

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        image, mask = self.rows[i]
        with Image.open(image) as im, Image.open(mask) as lab:
            if im.size != lab.size:
                raise ValueError(f'Size mismatch: {image}')
            x = im.convert('RGB').resize(self.size, Image.Resampling.BILINEAR)
            y = lab.convert('L').resize(self.size, Image.Resampling.NEAREST)
        x = torch.from_numpy(np.array(x)).permute(2, 0, 1).float() / 127.5 - 1
        y = torch.from_numpy(np.array(y))
        # OC first, then OD including the cup. DoFE grayscale encoding.
        if y.max() <= 2:
            raise ValueError(f'Unexpected class-index mask: {mask}')
        y = torch.stack([y <= 50, y <= 200]).float()
        if self.augment and random.random() < .5:
            x, y = x.flip(-1), y.flip(-1)
        return x, y


class Baseline(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = mit_b2(pretrained=False)
        self.proj = nn.ModuleList(nn.Conv2d(c, 64, 1) for c in (64, 128, 320, 512))
        self.head = nn.Sequential(nn.Conv2d(256, 128, 1), nn.BatchNorm2d(128),
                                  nn.ReLU(), nn.Conv2d(128, 2, 1))

    def forward(self, x):
        features = self.encoder(x)
        z = [F.interpolate(p(f), features[0].shape[-2:], mode='bilinear',
                           align_corners=False) for p, f in zip(self.proj, features)]
        return F.interpolate(self.head(torch.cat(z, 1)), x.shape[-2:],
                             mode='bilinear', align_corners=False)


def dice(p, y):
    dims = (-1, -2)
    return (2 * (p * y).sum(dims) + 1e-6) / ((p + y).sum(dims) + 1e-6)


def loss(z, y):
    return F.binary_cross_entropy_with_logits(z, y) + 1 - dice(z.sigmoid(), y).mean()


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    scores = [dice((model(x.to(device)) >= 0).float(), y.to(device)) for x, y in loader]
    return torch.cat(scores).mean(0).cpu()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('root', type=Path)
    parser.add_argument('--target', type=int, choices=range(1, 5), default=4)
    parser.add_argument('--seed', type=int, default=1337)
    parser.add_argument('--size', type=int, default=256)
    parser.add_argument('--epochs', type=int, default=1)
    parser.add_argument('--batch', type=int, default=4)
    parser.add_argument('--weights', type=Path, help='strict MiT-B2 encoder state dict')
    parser.add_argument('--test', type=Path, help='evaluate a selected checkpoint only')
    parser.add_argument('--out', type=Path, default=Path('runs'))
    a = parser.parse_args()
    random.seed(a.seed)
    torch.manual_seed(a.seed)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = Baseline().to(device)
    if a.test:
        ck = torch.load(a.test, map_location='cpu', weights_only=True)
        if ck['target'] != a.target:
            raise ValueError('Target does not match checkpoint')
        model.load_state_dict(ck['model'])
        test = ROI(pairs(a.root, a.target, 'test'), ck['size'])
        print('Test Dice [OC, OD]', evaluate(model, DataLoader(test, a.batch), device))
        return
    if a.weights:
        model.encoder.load_state_dict(torch.load(a.weights, map_location='cpu', weights_only=True))
    train, val = source_split(a.root, a.target, a.seed)
    print(device, 'train', len(train), 'source val', len(val))
    loader = DataLoader(ROI(train, a.size, True), a.batch, shuffle=True)
    valid = DataLoader(ROI(val, a.size), a.batch)
    optim = torch.optim.AdamW(model.parameters(), lr=1e-4)
    path = a.out / f'd{a.target}-seed{a.seed}'
    path.mkdir(parents=True, exist_ok=False)
    best = -1
    for epoch in range(a.epochs):
        model.train()
        for x, y in loader:
            optim.zero_grad(set_to_none=True)
            objective = loss(model(x.to(device)), y.to(device))
            if not objective.isfinite():
                raise FloatingPointError('Nonfinite loss')
            objective.backward()
            optim.step()
        scores = evaluate(model, valid, device)
        print(epoch + 1, 'Source val Dice [OC, OD]', scores)
        if scores.mean().item() > best:
            best = scores.mean().item()
            torch.save(dict(model=model.state_dict(), epoch=epoch + 1, size=a.size,
                            seed=a.seed, target=a.target), path / 'best.pt')


if __name__ == '__main__':
    main()

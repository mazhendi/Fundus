"""Prepare the 100 labelled GAMMA train pairs from the public Kaggle mirror (v2)."""

import argparse
import csv
import hashlib
import json
import tempfile
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image

from prepare_six import convert
from six_download import BLOCK, digest, request

URL = (
    "https://www.kaggle.com/api/v1/datasets/download/nebuplacid/gamma-challenge-dataset"
)
# Only data/train, mask_DC/train, and the central directory. No OCT or hidden labels.
SEGMENTS = (
    (
        12989683574,
        13048208463,
        "5a8aad946e9fe5dfe6ca7614b5cdcc621dcf766b8af9f6a8b0df9023d071601c",
    ),
    (
        26245077716,
        26245379950,
        "f35707ef029a2754eaf520bcfe0e1581881b84c51e6a1d60d0b2816bc74595ce",
    ),
    (
        26246344576,
        26263052890,
        "331703e1c11b5509a1e594788a04ebe6053a4106eb120acfe598340c3b373a49",
    ),
)
PROTOCOL = "gamma-kaggle-v2-roi1.5D"


def fetch(path):
    chunks = [
        (i, min(i + BLOCK, end))
        for start, end, _ in SEGMENTS
        for i in range(start, end, BLOCK)
    ]

    def get(bounds):
        return request(URL, *bounds)

    with path.open("xb") as f, ThreadPoolExecutor(3) as pool:
        for (start, _), data in zip(chunks, pool.map(get, chunks), strict=True):
            f.seek(start)
            f.write(data)


def load(root):
    info = json.loads((root / "gamma.json").read_text())
    audit = root / "audit.csv"
    if (
        info.get("protocol") != PROTOCOL
        or info.get("audit_sha256") != hashlib.sha256(audit.read_bytes()).hexdigest()
    ):
        raise ValueError("Invalid GAMMA inventory")
    with audit.open(newline="") as f:
        rows = list(csv.DictReader(f))
    if (
        len(rows) != 100
        or {r["id"] for r in rows} != {f"{i:04d}" for i in range(1, 101)}
        or any(
            r["dataset"] != "gamma"
            or r["source_split"] != "train"
            or r["annotation"] != "both"
            or r["status"] != "ok"
            for r in rows
        )
    ):
        raise ValueError("Expected exactly 100 labelled GAMMA training pairs")
    return rows, info


def verify(root):
    rows, _ = load(root)
    for r in rows:
        for key, field in (("image", "roi_hash"), ("mask", "mask_hash")):
            p = root / "gamma" / "ROIs" / key / (r["id"] + ".png")
            with Image.open(p) as im:
                if (
                    im.size != (512, 512)
                    or hashlib.sha256(im.tobytes()).hexdigest() != r[field]
                ):
                    raise ValueError(f"Corrupt GAMMA ROI: {p}")
    print("Verified 100 GAMMA image-mask pairs", root)


def build(archive, root):
    for start, end, expected in SEGMENTS:
        if digest(archive, start, end) != expected:
            raise ValueError(
                "GAMMA source checksum mismatch. Expected the reviewed Kaggle v2 archive."
            )
    for sub in ("image", "mask"):
        (root / "gamma" / "ROIs" / sub).mkdir(parents=True)
    rows = []
    with zipfile.ZipFile(archive) as z:
        for i in range(1, 101):
            key = f"{i:04d}"
            source = (
                "gamma",
                key,
                "train",
                z,
                f"GAMMA/data/train/{key}.jpg",
                f"GAMMA/mask_DC/train/{key}.png",
                None,
            )
            r = convert(source, root, True)
            if r["status"] != "ok":
                raise ValueError(f"Invalid GAMMA pair {key}")
            rows.append(r)
    audit = root / "audit.csv"
    with audit.open("x", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    meta = {
        "protocol": PROTOCOL,
        "url": URL,
        "audit_sha256": hashlib.sha256(audit.read_bytes()).hexdigest(),
        "crop": "annotation-centred 1.5D",
    }
    (root / "gamma.json").write_text(json.dumps(meta, indent=2))
    verify(root)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dest", type=Path, default=Path("datasets/MiHiGamma"))
    p.add_argument("--archive", type=Path, help="Optional unmodified Kaggle v2 ZIP")
    a = p.parse_args()
    if a.dest.exists():
        verify(a.dest)
        return
    a.dest.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=a.dest.parent) as tmp:
        source = a.archive or Path(tmp) / "gamma.partial"
        if not a.archive:
            fetch(source)
        root = Path(tmp) / "prepared"
        build(source, root)
        root.rename(a.dest)


if __name__ == "__main__":
    main()

"""Build an audited, annotation-centred ROI benchmark in a new directory."""

import argparse
import csv
import hashlib
import io
import json
import math
import tempfile
import zipfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image, ImageChops

COUNTS = {
    "rim": 159,
    "drishti": 101,
    "refuge": 1200,
    "origa": 650,
    "g1020": 1020,
    "chaksu": 1345,
}
ENC = [255, 128, 0] + [255] * 253


def index(items, key):
    result = {}
    for p in items:
        i = key(Path(p))
        if i in result:
            raise ValueError(f"Duplicate ID {i}")
        result[i] = p
    return result


def samples(dofe, archives):
    for d, name in [(1, "drishti"), (2, "rim")]:
        for split in ["train", "test"]:
            r = dofe / f"Domain{d}" / split / "ROIs"
            imgs = sorted((r / "image").glob("*.png"))
            if {p.name for p in imgs} != {p.name for p in (r / "mask").glob("*.png")}:
                raise ValueError(f"Mismatch: {r}")
            for x in imgs:
                yield name, x.stem, split, None, x, r / "mask" / x.name, None
    for tag, z in archives.items():
        paths = z.namelist()

        def stem(p):
            return p.stem

        if tag == "og":
            for name in ["ORIGA", "G1020"]:
                for x in paths:
                    if x.startswith(name + "/Images/") and x.endswith(".jpg"):
                        i = Path(x).stem
                        yield (
                            name.lower(),
                            i,
                            "all",
                            z,
                            x,
                            f"{name}/Masks/{i}.png",
                            f"G1020/Images/{i}.json" if name == "G1020" else None,
                        )
        elif tag == "ref":
            for split, im, ms in [
                ("test", "Test400/", "REFUGE-Test-GT/Disc_Cup_Masks/"),
                (
                    "train",
                    "REFUGE-Training400/Training400/",
                    "Annotation-Training400/Disc_Cup_Masks/",
                ),
                (
                    "val",
                    "REFUGE-Validation400/REFUGE-Validation400/",
                    "REFUGE-Validation400-GT/REFUGE-Validation400-GT/Disc_Cup_Masks/",
                ),
            ]:
                images = index(
                    (p for p in paths if p.startswith(im) and p.endswith(".jpg")), stem
                )
                masks = index(
                    (p for p in paths if p.startswith(ms) and p.endswith(".bmp")), stem
                )
                if images.keys() != masks.keys() or len(images) != 400:
                    raise ValueError(split)
                for i, x in images.items():
                    yield "refuge", i, split, z, x, masks[i], None
        else:
            split = {"tr": "Train", "te": "Test"}[tag]

            def key(p):
                return p.parts[2] + "_" + p.stem

            images = index(
                (
                    p
                    for p in paths
                    if p.startswith(split + "/1.0_Original_Fundus_Images/")
                    and p.lower().endswith((".jpg", ".png"))
                ),
                key,
            )
            cups, discs = [
                index(
                    (
                        p
                        for p in paths
                        if p.startswith(split + "/5.0_")
                        and "/" + s + "/STAPLE/" in p
                        and p.endswith(".png")
                    ),
                    key,
                )
                for s in ("Cup", "Disc")
            ]
            if images.keys() != cups.keys() or images.keys() != discs.keys():
                raise ValueError(split)
            for i, x in images.items():
                yield "chaksu", split + "_" + i, split, z, x, discs[i], cups[i]


def convert(row, dest):
    name, i, split, z, x, y, other = row

    def read(p):
        return z.read(p) if z else p.read_bytes()

    raw = read(x)
    info = {
        "dataset": name,
        "id": i,
        "source_split": split,
        "sha256": hashlib.sha256(raw).hexdigest(),
        "status": "ok",
        "outside": 0,
        "box": "",
        "roi_hash": "",
    }

    def skip(reason):
        info["status"] = reason
        return info

    im = Image.open(io.BytesIO(raw))
    lab = Image.open(io.BytesIO(read(y)))
    if im.size != lab.size:
        return skip("dimensions")
    if name == "chaksu":
        cup = Image.open(io.BytesIO(read(other)))
        if cup.size != lab.size:
            return skip("dimensions")
        disc = lab.getchannel(0).point(lambda v: 255 if v > 128 else 0)
        cup = cup.getchannel(0).point(lambda v: 255 if v > 128 else 0)
        extra = ImageChops.subtract(cup, disc).histogram()[255]
        info["outside"] = extra
        if extra > 0.05 * cup.histogram()[255]:
            return skip("cup_outside")
        lab = disc.point(lambda v: 128 if v else 255)
        lab.paste(0, mask=ImageChops.darker(cup, disc))
    elif name in ("g1020", "origa"):
        if name == "g1020":
            tags = sorted(
                s["label"]
                for s in json.loads(read(other))["shapes"]
                if s["label"] != "discLoc"
            )
            if tags != ["cup", "disc"]:
                return skip("json_" + "_".join(tags))
        if lab.mode != "L" or {v for _, v in (lab.getcolors() or [])} != {0, 1, 2}:
            return skip("classes")
        disc = lab
        lab = lab.point(ENC)
    else:
        lab = lab.convert("L")
        disc = lab.point(lambda v: 255 if v <= 200 else 0)
    if z:
        if not disc.getbbox():
            return skip("empty_disc")
        l, t, r, b = disc.getbbox()
        side = 32 * math.ceil(1.5 * max(r - l, b - t) / 32)
        left, top = (l + r - side) // 2, (t + b - side) // 2
        box = (left, top, left + side, top + side)
        info["box"] = ",".join(map(str, box))
        im = im.crop(box).resize((512, 512), Image.Resampling.LANCZOS)
        mask = Image.new("L", (side, side), 255)
        mask.paste(lab, (-left, -top))
        lab = mask.resize(im.size, Image.Resampling.NEAREST)
    if {v for _, v in (lab.getcolors() or [])} != {0, 128, 255}:
        return skip("roi_classes")
    im = im.convert("RGB")
    info["roi_hash"] = hashlib.sha256(im.tobytes()).hexdigest()
    for kind, obj in [("image", im), ("mask", lab)]:
        obj.save(dest / name / "ROIs" / kind / (i + ".png"), compress_level=1)
    return info


def build(dofe, archives, dest, workers):
    rows = list(samples(dofe, archives))
    counts = Counter(row[0] for row in rows)
    print("Input", counts, flush=True)
    if counts != COUNTS or len({(n, i.casefold()) for n, i, *_ in rows}) != len(rows):
        raise ValueError("Check dataset layout / IDs")
    for n in counts:
        for kind in ["image", "mask"]:
            (dest / n / "ROIs" / kind).mkdir(parents=True)
    with ThreadPoolExecutor(workers) as pool:
        reports = []
        for j, info in enumerate(pool.map(lambda row: convert(row, dest), rows), 1):
            reports.append(info)
            if j % 250 == 0:
                print(j, info["dataset"], flush=True)
    seen = set()
    for r in reports:
        if r["status"] != "ok":
            continue
        if r["sha256"] in seen or r["roi_hash"] in seen:
            r["status"] = "duplicate"
            for k in ["image", "mask"]:
                (dest / r["dataset"] / "ROIs" / k / (r["id"] + ".png")).unlink()
        seen.update([r["sha256"], r["roi_hash"]])
    with (dest / "audit.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(reports[0]))
        w.writeheader()
        w.writerows(reports)
    print(Counter((r["dataset"], r["status"]) for r in reports))
    usable = Counter(r["dataset"] for r in reports if r["status"] == "ok")
    (dest / "six.json").write_text(
        json.dumps(
            {
                "input": counts,
                "usable": usable,
                "crop": "DoFE + annotation-centred 1.5D",
            },
            indent=2,
        ),
        encoding="utf-8",
    )


def verify(dest):
    summary = json.loads((dest / "six.json").read_text(encoding="utf-8"))
    if summary["input"] != COUNTS:
        raise ValueError("Input inventory changed")
    with (dest / "audit.csv").open(encoding="utf-8", newline="") as f:
        records = list(csv.DictReader(f))
    if Counter(r["dataset"] for r in records) != COUNTS:
        raise ValueError("Incomplete audit")
    seen = set()
    for name in COUNTS:
        base = dest / name / "ROIs"
        expected = {
            r["id"]: r["roi_hash"]
            for r in records
            if r["dataset"] == name and r["status"] == "ok"
        }
        if not expected or len(expected) != summary["usable"][name]:
            raise ValueError(name)
        for kind in ["image", "mask"]:
            if {p.stem for p in (base / kind).glob("*.png")} != expected.keys():
                raise ValueError(base / kind)
        for i, h in expected.items():
            with (
                Image.open(base / "image" / (i + ".png")) as im,
                Image.open(base / "mask" / (i + ".png")) as lab,
            ):
                if (
                    im.size != lab.size
                    or im.mode != "RGB"
                    or lab.mode != "L"
                    or {c for _, c in (lab.getcolors() or [])} != {0, 128, 255}
                ):
                    raise ValueError(f"Invalid pair: {name}/{i}")
                if hashlib.sha256(im.tobytes()).hexdigest() != h or h in seen:
                    raise ValueError(f"Changed/duplicate: {name}/{i}")
                seen.add(h)
        print(name, len(expected), "pairs OK", flush=True)
    print("Total", len(seen), flush=True)


def main():
    from contextlib import ExitStack

    from six_download import download

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dofe", type=Path, default=Path("datasets/Fundus"))
    p.add_argument("--dest", type=Path, default=Path("datasets/Six"))
    p.add_argument("--cache", type=Path, default=Path("datasets/cache-six"))
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--verify-only", action="store_true")
    a = p.parse_args()
    if a.verify_only or (a.dest / "six.json").is_file():
        verify(a.dest)
        return
    if not 1 <= a.workers <= 16:
        p.error("Use 1 to 16 workers")
    if a.dest.exists():
        p.error("Destination already exists without six.json. Choose another --dest.")
    if not all((a.dofe / f"Domain{d}").is_dir() for d in [1, 2]):
        p.error("Run prepare_data.py first or specify --dofe")
    sources = download(a.cache, a.workers)
    a.dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=a.dest.parent) as tmp, ExitStack() as stack:
        archives = {
            k: stack.enter_context(zipfile.ZipFile(path)) for k, path in sources.items()
        }
        stage = Path(tmp) / "Six"
        build(a.dofe, archives, stage, a.workers)
        verify(stage)
        stage.rename(a.dest)
    print("Ready", a.dest)


if __name__ == "__main__":
    main()

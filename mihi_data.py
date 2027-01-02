"""Reconstruct MiHi-Unet train pools and test quotas, with nested validation."""

import json
from dataclasses import dataclass

from plan_data import S11, exact_partition, grouped_ids
from prepare_mihi_gamma import load as load_gamma
from prepare_six import full_audit

SIZES = {
    "drishti": (45, 5, 51),
    "rim": (89, 10, 60),
    "refuge": (324, 36, 40),
    "origa": (468, 52, 130),
    "gamma": (45, 5, 50),
}
SPLIT_SEED = 1337
KEYS = ("train", "validation", "test")


@dataclass
class Split:
    dataset: str
    repeat: int
    parts: tuple
    overlap: dict

    def manifest(self):
        return dict(zip(KEYS, self.parts, strict=True))


def inventory(root, gamma=False):
    if gamma:
        records, info = load_gamma(root)
    else:
        info = json.loads((root / "six.json").read_text())
        if info.get("protocol") != "full4475":
            raise ValueError("Expected the full Six4475 audit")
        records = full_audit(root, info)
    return records, info, grouped_ids(records, None)


def partitions(records, groups, ds, *, refuge_repeats=5):
    if refuge_repeats not in (1, 5):
        raise ValueError("Use the first REFUGE split or the original five draws")
    cohort = {
        f"{ds}/ROIs/image/{r['id']}.png": r for r in records if r["dataset"] == ds
    }
    if any(
        r["annotation"] != "both" or not r["roi_hash"] or not r["sha256"]
        for r in cohort.values()
    ):
        raise ValueError("Missing paired annotations or hashes")
    names = sorted(cohort)
    sizes = SIZES[ds]
    historical = (
        {}
        if ds == "gamma"
        else dict(
            zip(
                KEYS,
                exact_partition(
                    names, groups.__getitem__, f"{SPLIT_SEED}:{ds}", S11[ds]
                ),
                strict=True,
            )
        )
    )
    source = [p for p in names if cohort[p]["source_split"] == "train"]
    held = [p for p in names if cohort[p]["source_split"] == "test"]
    if ds == "refuge":
        g = [p for p in source if cohort[p]["id"].startswith("g")]
        n = [p for p in source if cohort[p]["id"].startswith("n")]
        for strata, prefix, count in ((g, "g", 40), (n, "n", 360)):
            if {cohort[p]["id"] for p in strata} != {
                f"{prefix}{i:04d}" for i in range(1, count + 1)
            }:
                raise ValueError("Unexpected REFUGE Zeiss diagnosis IDs")
        if len(source) != 400:
            raise ValueError("Unexpected REFUGE training cohort")
    out = []
    repeats = refuge_repeats if ds == "refuge" else 1
    for repeat in range(1, repeats + 1):

        def draw(paths, quota, tag, repeat=repeat):
            return exact_partition(
                paths,
                groups.__getitem__,
                f"mihi:{SPLIT_SEED}:{ds}:{repeat}:{tag}",
                quota,
            )

        if ds in ("rim", "drishti"):
            tr, va, _ = draw(source, (*sizes[:2], 0), "source")
            parts = (tr, va, held)
        elif ds == "refuge":
            # The four model/optimizer combinations per LR use these same IDs.
            parts = tuple(
                a + b
                for a, b in zip(
                    draw(g, (27, 3, 10), "glaucoma"),
                    draw(n, (297, 33, 30), "normal"),
                    strict=True,
                )
            )
        else:
            parts = draw(names, sizes, "all")
        if tuple(map(len, parts)) != sizes:
            raise ValueError(f"Wrong partition sizes for {ds}")
        seen = set()
        for part in parts:
            keys = {groups[p] for p in part}
            if seen & keys:
                raise ValueError(f"Duplicate crosses partitions for {ds}")
            seen.update(keys)
        if any(set(s.parts[2]) == set(parts[2]) for s in out):
            raise ValueError("Repeated identical REFUGE test selection")
        overlap = {
            key: len(set(old) & set(parts[2])) for key, old in historical.items()
        }
        out.append(Split(ds, repeat, parts, overlap))
    return out


def pairs(root, split):
    def pair(name):
        image = root / name
        mask = image.parent.parent / "mask" / image.name
        if not image.is_file() or not mask.is_file():
            raise FileNotFoundError(f"Missing ROI pair: {image}")
        return image, mask

    return tuple([pair(name) for name in part] for part in split.parts)

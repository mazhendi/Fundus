"""Per-image measurements on the resized ROI grid. OC first, OD second."""

import numpy as np
from PIL import Image
from scipy.ndimage import binary_erosion, distance_transform_edt


def boundary(mask):
    return mask & ~binary_erosion(mask)


def region(p, y):
    intersection = np.count_nonzero(p & y)
    union = np.count_nonzero(p | y)
    if not union:
        return {"dice": 1.0, "iou": 1.0, "hd95": 0.0, "assd": 0.0}
    a, b = boundary(p), boundary(y)
    if a.any() and b.any():
        ab = distance_transform_edt(~b)[a]
        ba = distance_transform_edt(~a)[b]
        hd = max(np.percentile(ab, 95), np.percentile(ba, 95))
        assd = (ab.mean() + ba.mean()) / 2
    else:
        hd = assd = np.hypot(*np.subtract(p.shape, 1))
    return {
        "dice": 2 * intersection / (union + intersection),
        "iou": intersection / union,
        "hd95": float(hd),
        "assd": float(assd),
    }


def height(mask):
    rows = np.flatnonzero(mask.any(axis=1))
    return int(rows[-1] - rows[0] + 1) if rows.size else 0


def measure(pred, truth):
    result = {}
    for name, p, y in zip(("oc", "od"), pred, truth):
        result.update({f"{name}_{k}": v for k, v in region(p, y).items()})
    pc, pd = map(height, pred)
    tc, td = map(height, truth)
    result.update(
        gt_oc_height=tc,
        gt_od_height=td,
        pred_oc_height=pc,
        pred_od_height=pd,
        vcdr_bias=pc / pd - tc / td if pd and td else None,
    )
    result["empty_od"] = int(pd == 0)
    result["empty_oc"] = int(pc == 0)
    result["vcdr_mae"] = abs(pc / pd - tc / td) if pd and td else None
    result["outside_fraction"] = float(
        (pred[0] & ~pred[1]).sum() / max(1, pred[0].sum())
    )
    return result


def summarize(records):
    if not records:
        raise ValueError("No evaluation records")
    means = {}
    for key in records[0]:
        if key == "image":
            continue
        values = [r[key] for r in records if r[key] is not None]
        means[key] = float(np.mean(values)) if values else None
    means["n"] = len(records)
    means["vcdr_valid"] = sum(r["vcdr_mae"] is not None for r in records)
    means["mean_dice"] = (means["oc_dice"] + means["od_dice"]) / 2
    return means


def overlay(x, pred, truth, path):
    image = np.clip((x.transpose(1, 2, 0) + 1) * 127.5, 0, 255).astype("uint8")
    panels = [image]
    for masks in (truth, pred):
        panel = image.copy()
        for mask, color in zip(masks, [(255, 200, 0), (0, 235, 255)]):
            panel[boundary(mask)] = color
        panels.append(panel)
    Image.fromarray(np.concatenate(panels, axis=1)).save(path)


def scale_groups(records):
    ordered = sorted(records, key=lambda r: (r["gt_oc_height"], r["image"]))
    k = len(ordered) // 4
    if not k:
        return {}
    return {
        name: dict(
            summarize(rows),
            min_height=rows[0]["gt_oc_height"],
            max_height=rows[-1]["gt_oc_height"],
        )
        for name, rows in (
            ("small", ordered[:k]),
            ("middle", ordered[k:-k]),
            ("large", ordered[-k:]),
        )
    }

"""Extract and save OC/OD raw and TTA probability maps for the 620 OC-valid
validation samples of the five source-dataset single-library models.

Outputs (git-ignored, local only):
  analysis_v3/private/prob_maps/anon_XXXX.npz  (raw_prob, tta_prob: 2x256x256 float32)
  analysis_v3/private/sample_index.csv         (anonymous id, experiment, relative image, duplicate group, validity)
No test data are accessed.
"""
import csv
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
from common import DATA, EXPERIMENTS, RUNS, assign_group_ids, load_validity  # noqa: E402
from evaluate import on_grid  # noqa: E402
from fundus_data import ROI  # noqa: E402
from model import Baseline  # noqa: E402

PRIVATE = HERE / "private"
PROBS = PRIVATE / "prob_maps"


def main():
    PRIVATE.mkdir(parents=True, exist_ok=True)
    PROBS.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    validity = load_validity()
    group_ids = assign_group_ids()
    records = []
    anon = 0
    for exp, rel in EXPERIMENTS:
        run_dir = RUNS / rel
        ck = torch.load(run_dir / "best.pt", map_location="cpu", weights_only=True)
        grid = ck.get("eval_size", ck["size"])
        run_json = __import__("json").loads((run_dir / "run.json").read_text(encoding="utf-8"))
        val_paths = run_json["manifest"]["validation"]
        rows = [(DATA / p, DATA / p.replace("/ROIs/image/", "/ROIs/mask/")) for p in val_paths]
        model = Baseline()
        model.load_state_dict(ck["model"])
        model.to(device).eval()
        ds = ROI(rows, ck["size"], mask_size=grid, validity=validity)
        loader = DataLoader(ds, batch_size=16, shuffle=False, num_workers=4)
        idx = 0
        n_valid = 0
        with torch.inference_mode():
            for x, y, *flags in loader:
                xd = x.to(device, non_blocking=True)
                raw_prob = on_grid(model(xd), grid).sigmoid().cpu()
                tta_prob = raw_prob.clone()
                for dim in (-1, -2):
                    lf = model(x.flip(dim).to(device, non_blocking=True))
                    tta_prob += on_grid(lf, grid).sigmoid().cpu().flip(dim)
                tta_prob /= 3.0
                v_all = flags[0].tolist() if flags else [[True, True]] * len(x)
                for b in range(len(x)):
                    relpath = val_paths[idx]
                    idx += 1
                    if not v_all[b][0]:
                        continue
                    aid = f"anon_{anon:04d}"
                    np.savez(
                        PROBS / f"{aid}.npz",
                        raw_prob=raw_prob[b].numpy().astype(np.float32),
                        tta_prob=tta_prob[b].numpy().astype(np.float32),
                    )
                    records.append({
                        "anon_id": aid,
                        "experiment": exp,
                        "image": relpath,
                        "group_id": group_ids[relpath],
                        "oc_valid": int(v_all[b][0]),
                        "od_valid": int(v_all[b][1]),
                        "size": int(ck["size"]),
                        "grid": int(grid),
                        "ckpt_epoch": int(ck["epoch"]),
                    })
                    anon += 1
                    n_valid += 1
        assert idx == len(val_paths), (exp, idx, len(val_paths))
        print(f"{exp}: validation={len(val_paths)} oc_valid_saved={n_valid}", flush=True)
    with (PRIVATE / "sample_index.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(records[0].keys()))
        w.writeheader()
        w.writerows(records)
    assert anon == 620, anon
    print("Saved", anon, "probability-map pairs to", PROBS, flush=True)


if __name__ == "__main__":
    main()

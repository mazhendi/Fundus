"""Check split overlaps for the seven Plan B experiments (6 intra + zero-shot).

Reads only run.json manifests and audit.csv hashes. No image pixels or labels
are accessed. Writes aggregate overlap matrices to analysis_v2/.
"""
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent
DATA = ROOT / "datasets/Six4475"
RUNS = ROOT / "runs/plan_b/six4475"

SINGLE = [
    ("rim", "intra-rim/split1337-seed292"),
    ("drishti", "intra-drishti/split1337-seed292"),
    ("origa", "intra-origa/split1337-seed292"),
    ("refuge", "intra-refuge/split1337-seed292"),
    ("g1020", "intra-g1020/split1337-seed292"),
    ("chaksu", "intra-chaksu/split1337-seed292"),
]
ZERO = ("zero_drishti", "zero-drishti/split1337-seed292")
SPLITS = ("train", "validation", "test")


def load_audit():
    out = {}
    with (DATA / "audit.csv").open(encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            key = f"{r['dataset']}/ROIs/image/{r['id']}.png"
            out[key] = (r["sha256"], r["roi_hash"], r["dataset"])
    return out


def manifest(rel):
    cfg = json.loads((RUNS / rel / "run.json").read_text(encoding="utf-8"))
    return cfg["manifest"]


def sets_for(paths, audit):
    missing = [p for p in paths if p not in audit]
    if missing:
        raise KeyError(missing[:5])
    return {
        "path": set(paths),
        "sha256": {audit[p][0] for p in paths},
        "roi_hash": {audit[p][1] for p in paths},
    }


def main():
    audit = load_audit()
    zero_m = manifest(ZERO[1])
    zero_sets = {
        "zero_train": sets_for(zero_m["train"], audit),
        "zero_val": sets_for(zero_m["validation"], audit),
    }
    all_sets = {}
    for name, rel in SINGLE:
        m = manifest(rel)
        for sp in SPLITS:
            all_sets[f"intra_{name}_{sp}"] = sets_for(m[sp], audit)
    for name in ("zero_train", "zero_val"):
        all_sets[name] = zero_sets[name]
    for name, s in zero_sets.items():
        all_sets[name] = s
    if "zero_test" not in all_sets:
        all_sets["zero_test"] = sets_for(zero_m["test"], audit)
    # Internal overlap check for every experiment
    internal = []
    for label, rel in SINGLE + [ZERO]:
        m = manifest(rel)
        ss = {sp: sets_for(m[sp], audit) for sp in SPLITS}
        for a, b in (("train", "validation"), ("train", "test"), ("validation", "test")):
            internal.append({
                "experiment": label,
                "split_a": a,
                "split_b": b,
                "n_a": len(m[a]),
                "n_b": len(m[b]),
                "overlap_path": len(ss[a]["path"] & ss[b]["path"]),
                "overlap_sha256": len(ss[a]["sha256"] & ss[b]["sha256"]),
                "overlap_roi_hash": len(ss[a]["roi_hash"] & ss[b]["roi_hash"]),
            })
    with (OUT / "split_internal_overlap.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(internal[0].keys()))
        w.writeheader()
        w.writerows(internal)

    # Overlap matrix: single-experiment splits vs zero-shot pooled train/val
    rows = []
    for name, rel in SINGLE:
        m = manifest(rel)
        for sp in SPLITS:
            s = sets_for(m[sp], audit)
            row = {
                "single_experiment": name,
                "single_split": sp,
                "single_n": len(m[sp]),
            }
            for zname, zrel in (("zero_train", "train"), ("zero_validation", "validation")):
                zs = zero_sets["zero_train" if zrel == "train" else "zero_val"]
                z_n = len(zero_m[zrel])
                row[f"{zname}_n"] = z_n
                for key in ("path", "sha256", "roi_hash"):
                    inter = len(s[key] & zs[key])
                    row[f"{zname}_{key}_overlap"] = inter
                    row[f"{zname}_{key}_frac_of_single"] = round(inter / len(s[key]), 6) if s[key] else 0.0
                    row[f"{zname}_{key}_frac_of_zero"] = round(inter / len(zs[key]), 6) if zs[key] else 0.0
            rows.append(row)
    with (OUT / "overlap_matrix.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    # Pairwise ROI-hash overlap count matrix across all sets (including zero test)
    names = list(all_sets.keys())
    with (OUT / "overlap_pairwise_roi_hash.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["set"] + names)
        for a in names:
            w.writerow([a] + [len(all_sets[a]["roi_hash"] & all_sets[b]["roi_hash"]) for b in names])

    # Compact summary for report
    print("Internal split overlaps (nonzero only):")
    nz = [r for r in internal if r["overlap_path"] or r["overlap_sha256"] or r["overlap_roi_hash"]]
    print(nz if nz else "  none (all zero by path/sha256/roi_hash)")
    print("\nSingle split -> zero_train/zero_val overlaps (roi_hash):")
    for r in rows:
        print(
            r["single_experiment"], r["single_split"], "n=", r["single_n"],
            "| zero_train:", r["zero_train_roi_hash_overlap"],
            f"({r['zero_train_roi_hash_frac_of_single']:.3f} of single)",
            "| zero_val:", r["zero_validation_roi_hash_overlap"],
            f"({r['zero_validation_roi_hash_frac_of_single']:.3f} of single)",
        )
    print("\nWrote overlap_matrix.csv, split_internal_overlap.csv, overlap_pairwise_roi_hash.csv to", OUT)


if __name__ == "__main__":
    main()

#!/usr/bin/env python
"""Phase 1 -- content-level verification of the 181 um bags.

Checks, per the ablation runbook:
  1. NaN / Inf rows per embed file            (expect 0)
  2. all-zero rows                            (expect 0)
  3. spread of embed L2 norms, outlier slides flagged
  4. coords unique within each slide
  5. 3 random slides: mpp-x from the SVS -> round(128 / mpp) == logged read_px
  6. 5 slides with the fewest tiles: sampled coords overlaid on the thumbnail

Slides are loaded and released one at a time -- loading all 335 at once has
killed the SSH session before.

Coordinate convention (from extract_tiles_sampled.py): coords are stored in
0.5-mpp tile-grid pixel space, i.e. grid_index * 256. To place them on a
level-0 thumbnail: level0_px = (coord / 256) * read_px.
"""
import argparse
import csv
import json
import random
from pathlib import Path

import numpy as np
import torch

TILE_PX = 256
TARGET_MPP = 0.5
TILE_UM = TILE_PX * TARGET_MPP  # 128 um


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bag-dir", default="data/processed/tile_embeddings_181um")
    ap.add_argument("--diag", default="logs/reextraction_181um_diag.csv")
    ap.add_argument("--manifest", default="data/manifests/reextraction_181um.csv")
    ap.add_argument("--wsi-dir", default="data/raw/tcga_luad_wsi")
    ap.add_argument("--out-dir", default="logs/phase1_verify")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    bag_dir = Path(args.bag_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    diag = {r["patient_id"]: r for r in csv.DictReader(open(args.diag))}
    manifest = {r["patient_id"]: r for r in csv.DictReader(open(args.manifest))}

    pids = sorted(p.name[: -len("_tile_embeds.pt")]
                  for p in bag_dir.glob("*_tile_embeds.pt"))
    print(f"found {len(pids)} embed files in {bag_dir}", flush=True)

    rows = []
    for i, pid in enumerate(pids, 1):
        e = torch.load(bag_dir / f"{pid}_tile_embeds.pt", map_location="cpu")
        c = torch.load(bag_dir / f"{pid}_coords.pt", map_location="cpu")

        ef = e.float()
        finite = torch.isfinite(ef)
        n_nan = int(torch.isnan(ef).any(dim=1).sum())
        n_inf = int(torch.isinf(ef).any(dim=1).sum())
        n_nonfinite_rows = int((~finite.all(dim=1)).sum())
        n_zero = int((ef.abs().sum(dim=1) == 0).sum())

        norms = ef.norm(dim=1)
        # coords uniqueness
        cu = torch.unique(c, dim=0)
        n_dup = int(c.shape[0] - cu.shape[0])

        d = diag.get(pid, {})
        rows.append({
            "patient_id": pid,
            "n_tiles_file": int(e.shape[0]),
            "n_tiles_diag": int(d["n_tiles"]) if d.get("n_tiles") else -1,
            "dim": int(e.shape[1]),
            "coords_rows": int(c.shape[0]),
            "shape_match": int(e.shape[0] == c.shape[0]),
            "n_nan_rows": n_nan,
            "n_inf_rows": n_inf,
            "n_nonfinite_rows": n_nonfinite_rows,
            "n_zero_rows": n_zero,
            "n_dup_coords": n_dup,
            "norm_mean": round(float(norms.mean()), 4),
            "norm_std": round(float(norms.std()), 4),
            "norm_min": round(float(norms.min()), 4),
            "norm_max": round(float(norms.max()), 4),
            "dtype": str(e.dtype),
            "mpp": d.get("mpp", ""),
            "read_px": d.get("read_px", ""),
        })
        del e, c, ef, finite, norms, cu
        if i % 50 == 0:
            print(f"  ...{i}/{len(pids)}", flush=True)

    csv_path = out_dir / "phase1_per_slide.csv"
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {csv_path}", flush=True)

    # ---------- summary ----------
    def total(k):
        return sum(r[k] for r in rows)

    means = np.array([r["norm_mean"] for r in rows])
    med = float(np.median(means))
    mad = float(np.median(np.abs(means - med))) or 1e-9
    rz = 0.6745 * (means - med) / mad
    outliers = [(rows[i]["patient_id"], rows[i]["norm_mean"], round(float(rz[i]), 2))
                for i in np.argsort(-np.abs(rz))[:10] if abs(rz[i]) > 3.5]

    summary = {
        "n_slides": len(rows),
        "check1_nonfinite_rows_total": total("n_nonfinite_rows"),
        "check1_nan_rows_total": total("n_nan_rows"),
        "check1_inf_rows_total": total("n_inf_rows"),
        "check2_zero_rows_total": total("n_zero_rows"),
        "check4_duplicate_coord_rows_total": total("n_dup_coords"),
        "shape_mismatch_slides": sum(1 for r in rows if not r["shape_match"]),
        "tiles_diag_mismatch_slides": sum(
            1 for r in rows if r["n_tiles_diag"] != -1 and r["n_tiles_file"] != r["n_tiles_diag"]),
        "dims_seen": sorted({r["dim"] for r in rows}),
        "dtypes_seen": sorted({r["dtype"] for r in rows}),
        "norm_mean_median_across_slides": round(med, 4),
        "norm_mean_min": round(float(means.min()), 4),
        "norm_mean_max": round(float(means.max()), 4),
        "norm_outlier_slides_robust_z_gt_3.5": outliers,
    }

    # ---------- check 5: mpp -> read_px on 3 random slides ----------
    import openslide
    random.seed(args.seed)
    check5 = []
    for pid in random.sample(pids, 3):
        fn = manifest[pid]["filename"]
        s = openslide.OpenSlide(str(Path(args.wsi_dir) / fn))
        mppx = float(s.properties.get("openslide.mpp-x"))
        expected = int(round(TILE_UM / mppx))
        if expected < TILE_PX:
            expected = TILE_PX
        logged = int(diag[pid]["read_px"])
        check5.append({"patient_id": pid, "mpp_x": mppx,
                       "computed_read_px": expected, "logged_read_px": logged,
                       "match": expected == logged,
                       "tile_um": round(logged * mppx, 2)})
        s.close()
    summary["check5_mpp_to_read_px"] = check5

    # ---------- check 6: overlays for the 5 smallest bags ----------
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    smallest = sorted(rows, key=lambda r: r["n_tiles_file"])[:5]
    ov_dir = out_dir / "overlays"
    ov_dir.mkdir(exist_ok=True)
    overlays = []
    for r in smallest:
        pid = r["patient_id"]
        fn = manifest[pid]["filename"]
        s = openslide.OpenSlide(str(Path(args.wsi_dir) / fn))
        w0, h0 = s.level_dimensions[0]
        read_px = int(diag[pid]["read_px"])
        thumb_w = 1400
        scale = thumb_w / w0
        thumb = s.get_thumbnail((thumb_w, int(h0 * scale)))
        c = torch.load(bag_dir / f"{pid}_coords.pt", map_location="cpu").numpy()
        # tile-grid space -> level-0 px -> thumbnail px (mark tile centre)
        gx = c[:, 0] / TILE_PX
        gy = c[:, 1] / TILE_PX
        px = (gx * read_px + read_px / 2) * scale
        py = (gy * read_px + read_px / 2) * scale

        fig, ax = plt.subplots(figsize=(11, 11 * thumb.size[1] / thumb.size[0]))
        ax.imshow(thumb)
        ax.scatter(px, py, s=5, c="red", alpha=0.55, linewidths=0)
        ax.set_title(f"{pid} -- {r['n_tiles_file']} tiles, "
                     f"mpp={diag[pid]['mpp']}, read_px={read_px}", fontsize=10)
        ax.axis("off")
        p = ov_dir / f"{pid}_coords_overlay.png"
        fig.savefig(p, dpi=110, bbox_inches="tight")
        plt.close(fig)
        s.close()
        overlays.append({"patient_id": pid, "n_tiles": r["n_tiles_file"],
                         "png": str(p),
                         "coord_frac_inside_slide": round(float(
                             ((px >= 0) & (px <= thumb.size[0]) &
                              (py >= 0) & (py <= thumb.size[1])).mean()), 4)})
        print(f"overlay {pid} ({r['n_tiles_file']} tiles) -> {p}", flush=True)
    summary["check6_overlays"] = overlays

    with open(out_dir / "phase1_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2), flush=True)
    print("PHASE1_DONE", flush=True)


if __name__ == "__main__":
    main()

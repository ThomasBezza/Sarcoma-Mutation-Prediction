"""Cohort-wide tissue survey: tile counts per slide at a given physical density.

GPU-free. Reads only each slide's thumbnail and metadata, so it prices the full
re-extraction without embedding anything. Run this before committing GPU time:
the cap must sit above the COHORT maximum for sampling density to be uniform,
and a 12-slide pilot cannot establish that maximum.

Emits one row per slide: resolution and where it came from, level-0 dimensions,
and tissue tile counts at 128 um. Counts at other densities scale as
(128 / stride)^2, so one pass prices every candidate stride.

Slides with no resolution metadata are reported explicitly rather than skipped,
so the fallback can be decided once for all of them instead of per-slide at
runtime.
"""

import argparse
import csv
import re
import time
from pathlib import Path

import numpy as np

TARGET_MPP = 0.5
TILE_PX = 256
TILE_UM = TILE_PX * TARGET_MPP   # 128 um


def slide_mpp(slide):
    m = slide.properties.get("openslide.mpp-x")
    if m:
        try:
            v = float(m)
            if v > 0:
                return v, "openslide.mpp-x"
        except ValueError:
            pass
    mag = slide.properties.get("aperio.AppMag")
    if mag in ("40", "40.0"):
        return 0.25, "aperio.AppMag=40"
    if mag in ("20", "20.0"):
        return 0.50, "aperio.AppMag=20"
    return None, "MISSING"


def survey_one(path, assume_mpp=None):
    import openslide

    t0 = time.time()
    slide = openslide.OpenSlide(str(path))
    try:
        mpp, src = slide_mpp(slide)
        if mpp is None:
            if assume_mpp is None:
                return {"error": "no_mpp", "mpp_src": src,
                        "level0_w": slide.level_dimensions[0][0],
                        "level0_h": slide.level_dimensions[0][1],
                        "sec": round(time.time() - t0, 1)}
            mpp, src = assume_mpp, f"assumed={assume_mpp}"

        read_px = max(TILE_PX, int(round(TILE_PX * TARGET_MPP / mpp)))
        w, h = slide.level_dimensions[0]
        gw, gh = w // read_px, h // read_px
        if gw <= 0 or gh <= 0:
            return {"error": "slide_smaller_than_tile", "mpp": mpp, "mpp_src": src,
                    "level0_w": w, "level0_h": h, "sec": round(time.time() - t0, 1)}

        thumb = slide.get_thumbnail((min(gw, 4096), min(gh, 4096)))
        arr = np.asarray(thumb.convert("RGB"))
        yi = (np.arange(gh) * arr.shape[0] // max(gh, 1)).clip(0, arr.shape[0] - 1)
        xi = (np.arange(gw) * arr.shape[1] // max(gw, 1)).clip(0, arr.shape[1] - 1)
        mask = arr[np.ix_(yi, xi)].mean(axis=2) < 225.0

        return {"mpp": round(mpp, 4), "mpp_src": src, "read_px": read_px,
                "level0_w": w, "level0_h": h, "grid_w": gw, "grid_h": gh,
                "tiles_128um": int(mask.sum()),
                "tissue_frac": round(float(mask.mean()), 4),
                "sec": round(time.time() - t0, 1)}
    finally:
        slide.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--wsi-dir", default="data/raw/tcga_luad_wsi")
    p.add_argument("--out", default="logs/cohort_tissue_survey.csv")
    p.add_argument("--assume-mpp", type=float, default=None,
                   help="resolution for slides with no metadata; omit to report them as errors")
    args = p.parse_args()

    svs = sorted(Path(args.wsi_dir).rglob("*.svs"))
    print(f"{len(svs)} slides under {args.wsi_dir}")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    cols = ["patient_id", "filename", "mpp", "mpp_src", "read_px", "level0_w", "level0_h",
            "grid_w", "grid_h", "tiles_128um", "tissue_frac", "sec", "error"]

    with open(args.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for i, f in enumerate(svs, 1):
            m = re.match(r"(TCGA-[0-9A-Z]{2}-[0-9A-Z]{4})", f.name)
            row = {"patient_id": m.group(1) if m else "", "filename": f.name}
            try:
                row.update(survey_one(f, args.assume_mpp))
            except Exception as e:  # noqa: BLE001
                row["error"] = str(e)[:200]
            w.writerow(row)
            fh.flush()
            if i % 25 == 0 or row.get("error"):
                print(f"[{i}/{len(svs)}] {row['patient_id']} "
                      f"{row.get('tiles_128um', row.get('error'))}", flush=True)
    print(f"survey -> {args.out}")


if __name__ == "__main__":
    main()

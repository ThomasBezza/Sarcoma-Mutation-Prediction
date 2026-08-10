"""Tile extraction at Prov-GigaPath's native resolution with representative sampling.

DRAFT — pilot only. Fixes two independent defects in the previous extractors.

1. RESOLUTION. Prov-GigaPath standardises WSIs to 0.5 um/px (20x) before
   cropping 256x256 tiles (Nature 2024, s41586-024-07441-w). This cohort is
   ~0.25 um/px at level 0 and every pyramid is (1, 4, 16, ...), so level mpps
   are 0.25 / 1.0 / 4.0 -- there is NO ~0.5 mpp level. extract_tiles_simple.py
   hardcodes level 0; the LongNet-era script called a nearest-level helper that
   resolves to level 0 for 141/141 slides checked. Both therefore fed the
   encoder 256px tiles covering ~64um instead of the ~128um it was trained on.
   The only correct path on this cohort is to read a larger region at level 0
   and downscale: read round(256 * 0.5 / native_mpp) px, resize to 256.

2. SPATIAL COVERAGE. extract_tiles_simple.py kept the first 2048 tissue tiles
   in raster order, reducing 440/452 slides to a contiguous top band. Sampling
   here is fixed-DENSITY (constant stride in microns) so one tile and one
   attention segment mean the same physical area on every slide, with the tile
   count allowed to vary. A --max-tiles memory cap may coarsen the stride on
   the largest slides; that is benign because the sample stays spatially
   representative, unlike a cap on top of raster order.

Cost is decoupled from slide size: a thumbnail-derived tissue mask covers the
whole slide cheaply, then only selected positions are read at full resolution.
Enumerating every tissue tile first would read each slide in full, which is what
hung the slides in logs/task3/*_deferred_note.txt.

COORDS ARE EMITTED IN 0.5-MPP TILE-GRID PIXELS, i.e. grid_index * 256. LongNet's
coords_to_pos() floors coords by tile_size and indexes a precomputed 2-D
positional table, so coords must live in the resized space. Emitting level-0
coords would double every grid index and can overflow the pos-embed table.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torchvision import transforms

TARGET_MPP = 0.5      # Prov-GigaPath training resolution
TILE_PX = 256         # tile grid pitch in target-mpp pixels (defines the coord grid)
TILE_UM = TILE_PX * TARGET_MPP   # 128 um of tissue per tile

# The tile encoder's own pretrained_cfg is input_size [3, 224, 224],
# fixed_input_size=True, crop_pct=1.0, interpolation=bicubic. So the 128um
# region is resized straight to 224 with no crop. extract_tiles_simple.py used
# Resize(256) + CenterCrop(224), i.e. crop_pct 0.875, which silently discarded
# the outer 12.5% of every tile; crop_pct 1.0 keeps the full field of view.
ENCODER_PX = 224

SAMPLING_METHODS = ("grid-stride", "random", "raster-prefix")


def load_tile_encoder():
    """Load Prov-GigaPath tile weights without touching the gated safetensors path.

    timm's pretrained=True issues a HEAD for model.safetensors, which the repo
    does not publish; on the gated repo that returns 401 rather than 404, so it
    fails even though pytorch_model.bin is already cached. Downloading the .bin
    explicitly mirrors third_party_patches/prov-gigapath-lambda-local-edits.patch
    and resolves from cache when present.
    """
    import timm
    from huggingface_hub import hf_hub_download

    model = timm.create_model("hf_hub:prov-gigapath/prov-gigapath", pretrained=False)
    ckpt = hf_hub_download(repo_id="prov-gigapath/prov-gigapath",
                           filename="pytorch_model.bin")
    model.load_state_dict(torch.load(ckpt, map_location="cpu"), strict=True)
    return model


def native_mpp(slide, path):
    """Microns per pixel at level 0, with an explicit fallback chain."""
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
    return None, "unknown"


def tissue_mask(slide, grid_w, grid_h, read_px):
    """Tile-granularity boolean tissue mask from a low-res thumbnail.

    Permissive by design: thumbnail pixels average away the texture the
    full-resolution std test keys on, so this pass only rejects obvious
    background. The exact criterion is applied later, per tile.
    """
    if grid_w <= 0 or grid_h <= 0:
        return np.zeros((0, 0), dtype=bool)
    thumb = slide.get_thumbnail((min(grid_w, 4096), min(grid_h, 4096)))
    arr = np.asarray(thumb.convert("RGB"))
    if arr.size == 0:
        return np.zeros((grid_h, grid_w), dtype=bool)
    yi = (np.arange(grid_h) * arr.shape[0] // max(grid_h, 1)).clip(0, arr.shape[0] - 1)
    xi = (np.arange(grid_w) * arr.shape[1] // max(grid_w, 1)).clip(0, arr.shape[1] - 1)
    return arr[np.ix_(yi, xi)].mean(axis=2) < 225.0


def select(mask, method, step, max_tiles, rng):
    """Grid positions to read, in mask index space.

    `step` is the sampling pitch in TILE UNITS and may be fractional: a 181 um
    stride over 128 um tiles is a step of 1.414. Slicing with `mask[::k, ::k]`
    would force k to an integer, so only multiples of 128 um would be reachable
    and any stride between 128 and 192 would silently collapse to 128 -- giving
    a denser, non-uniform sample than requested. Building an explicit lattice
    and rounding to the nearest tile keeps the requested density.
    """
    gh, gw = mask.shape
    ys_lat = np.unique(np.round(np.arange(0, gh, step)).astype(int))
    xs_lat = np.unique(np.round(np.arange(0, gw, step)).astype(int))
    ys_lat = ys_lat[ys_lat < gh]
    xs_lat = xs_lat[xs_lat < gw]
    if len(ys_lat) == 0 or len(xs_lat) == 0:
        return np.empty((0, 2), dtype=int), 1.0

    sub = mask[np.ix_(ys_lat, xs_lat)]
    r, c = np.nonzero(sub)          # row-major => raster order
    cand = np.stack([xs_lat[c], ys_lat[r]], axis=1)
    n = len(cand)
    if n == 0 or method == "raster-prefix":
        return cand[:max_tiles], 1.0
    if n <= max_tiles:
        return cand, 1.0

    coarsen = n / max_tiles
    if method == "random":
        idx = np.sort(rng.choice(n, size=max_tiles, replace=False))
    else:  # grid-stride
        idx = np.unique(np.linspace(0, n - 1, num=max_tiles).round().astype(int))
    return cand[idx], coarsen


def extract_one(path, encoder, tf, args, device):
    import openslide

    t0 = time.time()
    slide = openslide.OpenSlide(str(path))
    try:
        mpp, mpp_src = native_mpp(slide, path)
        if mpp is None:
            return None, {"error": "no_mpp"}

        # Region read at level 0 that downscales exactly to one 256px tile at 0.5 mpp.
        read_px = int(round(TILE_PX * TARGET_MPP / mpp))
        if read_px < TILE_PX:
            read_px = TILE_PX  # slide already coarser than target; no upsampling

        w0, h0 = slide.level_dimensions[0]
        grid_w, grid_h = w0 // read_px, h0 // read_px

        step = max(1.0, args.stride_um / TILE_UM)   # fractional tile pitch
        mask = tissue_mask(slide, grid_w, grid_h, read_px)
        if not mask.any():
            return None, {"error": "no_tissue_in_mask"}

        rng = np.random.default_rng(args.seed)
        target = int(args.max_tiles * args.oversample)
        positions, coarsen = select(mask, args.sampling, step, target, rng)

        tiles, coords = [], []
        for gx, gy in positions:
            region = slide.read_region(
                (int(gx) * read_px, int(gy) * read_px), 0, (read_px, read_px)
            ).convert("RGB")
            region = region.resize((ENCODER_PX, ENCODER_PX), Image.BICUBIC)
            arr = np.asarray(region)
            if arr.mean() > 220 or arr.std() < 15:
                continue
            tiles.append(tf(region))
            # 0.5-mpp tile-grid pixel space, so coords_to_pos recovers the index.
            coords.append([int(gx) * TILE_PX, int(gy) * TILE_PX])

        if not tiles:
            return None, {"error": "no_tissue_tiles"}

        # Apply the memory cap AFTER filtering, by subsampling uniformly across
        # everything that survived. Breaking out of the read loop instead would
        # drop whatever the raster scan had not reached yet -- i.e. the bottom of
        # the slide -- reintroducing exactly the top-band bias this extractor
        # exists to remove. Milder than the 2048 prefix bug, same defect.
        n_kept = len(tiles)
        capped = n_kept > args.max_tiles
        if capped:
            keep = np.unique(
                np.linspace(0, n_kept - 1, num=args.max_tiles).round().astype(int)
            )
            tiles = [tiles[i] for i in keep]
            coords = [coords[i] for i in keep]

        batch = torch.stack(tiles)
        out = []
        with torch.no_grad():
            for b in range(0, len(batch), args.batch_size):
                chunk = batch[b:b + args.batch_size].to(device)
                out.append(encoder(chunk).cpu())
                del chunk
                if device == "cuda":
                    torch.cuda.empty_cache()

        # Total density reduction relative to the requested stride: coarsening
        # applied at selection, plus any applied by the cap. Stride scales as
        # the square root of the areal tile-density ratio.
        total_coarsen = max(1.0, coarsen) * max(1.0, n_kept / len(tiles))
        eff_stride = args.stride_um * total_coarsen ** 0.5
        diag = {
            "mpp": round(mpp, 4), "mpp_src": mpp_src, "read_px": read_px,
            "level0": [w0, h0], "downsamples": [round(x) for x in slide.level_downsamples],
            "grid": [grid_w, grid_h], "mask_tissue": int(mask.sum()),
            "stride_um_requested": args.stride_um,
            "effective_stride_um": round(eff_stride, 1),
            "coarsened": round(total_coarsen, 2),
            "capped": bool(capped), "n_passed_filter": n_kept,
            "n_tiles": len(tiles), "sec": round(time.time() - t0, 1),
        }
        return (torch.cat(out, dim=0), torch.tensor(coords)), diag
    finally:
        slide.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", required=True)
    p.add_argument("--wsi-dir", default="data/raw/tcga_luad_wsi")
    p.add_argument("--out-dir", default="data/processed/tile_embeddings_mpp05")
    p.add_argument("--sampling", choices=SAMPLING_METHODS, default="grid-stride")
    p.add_argument("--stride-um", type=float, default=TILE_UM,
                   help="physical spacing between tile centres; %g = contiguous" % TILE_UM)
    p.add_argument("--max-tiles", type=int, default=4096, help="memory cap, not a target")
    p.add_argument("--oversample", type=float, default=1.25)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--resume", action="store_true", help="skip slides already written")
    p.add_argument("--diag-out", default=None)
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "extraction_config.json").write_text(json.dumps(vars(args), indent=2))

    device = "cuda" if torch.cuda.is_available() else "cpu"
    encoder = load_tile_encoder().eval().to(device)

    tf = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    df = pd.read_csv(args.manifest)
    diags, done, failed, skipped = [], 0, 0, 0

    for _, row in df.iterrows():
        pid = row["patient_id"]
        emb_path = out_dir / f"{pid}_tile_embeds.pt"
        if args.resume and emb_path.exists():
            skipped += 1
            continue

        svs = Path(args.wsi_dir) / row["filename"]
        if not svs.exists():
            hits = list(Path(args.wsi_dir).rglob(Path(row["filename"]).name))
            if not hits:
                print(f"[SKIP] {pid}: SVS not found")
                skipped += 1
                continue
            svs = hits[0]

        print(f"{pid} ...", end=" ", flush=True)
        try:
            result, diag = extract_one(svs, encoder, tf, args, device)
            if result is None:
                print(diag.get("error"))
                failed += 1
                diags.append({"patient_id": pid, **diag})
                continue
            embeds, coords = result
            # Order matters for --resume. The embed file is the completion
            # marker, so it must be written LAST: a crash between the two writes
            # then leaves coords with no embeds, and the slide is redone. Writing
            # embeds first would leave a slide that resume skips but that has no
            # coords -- silently corrupt.
            torch.save(coords, out_dir / f"{pid}_coords.pt")
            torch.save(embeds, emb_path)
            diags.append({"patient_id": pid, **diag})
            print(f"{diag['n_tiles']} tiles  mpp={diag['mpp']} read={diag['read_px']}px  "
                  f"stride={diag['effective_stride_um']}um  {diag['sec']}s")
            done += 1
        except Exception as e:  # noqa: BLE001
            print(f"FAILED: {e}")
            diags.append({"patient_id": pid, "error": str(e)})
            failed += 1

    if args.diag_out:
        pd.DataFrame(diags).to_csv(args.diag_out, index=False)
        print(f"diagnostics -> {args.diag_out}")
    print(f"\nDone: {done} | Skipped: {skipped} | Failed: {failed}")


if __name__ == "__main__":
    main()

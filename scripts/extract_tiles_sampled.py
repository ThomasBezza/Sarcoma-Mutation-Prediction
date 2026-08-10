"""Tile extraction with spatially representative sampling.

DRAFT — not yet run. Replaces the raster-prefix truncation in
extract_tiles_simple.py, which kept the first 2048 tissue tiles in top-to-bottom
scan order and so reduced 440/452 slides (97.3%) to a contiguous top band.
See docs/longnet_coord_shuffle_scoping.md section 5.

Design constraint: the old extractor was fast because it early-exited at 2048
tiles and never read the rest of the slide. Enumerating every tissue tile before
sampling would read each slide in full, which is precisely what hung the slides
in logs/task3/*_deferred_note.txt. So sampling here is mask-guided:

  Pass 1  build a tissue mask from a low-resolution thumbnail (cheap, whole
          slide, no level-0 reads)
  Pass 2  select ~n_tiles positions from that mask, then read ONLY those
          positions at level 0

Cost is therefore ~n_tiles level-0 reads per slide regardless of slide size —
comparable to the old extractor, and it does not reintroduce the deferral
problem.

The tissue criterion applied at level 0 is byte-identical to the old extractor
(mean > 220 or std < 15 => background), so bags differ only in WHICH tiles are
chosen, not in what counts as tissue.

Writes to a new directory; the old truncated artifacts are left untouched.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torchvision import transforms


# --- sampling methods -------------------------------------------------------
# This choice is a Methods-section commitment, not an implementation detail:
# it determines what spatial structure survives into the bag, and the paper's
# thesis is about spatial structure. See the decision memo before changing it.
#
#   grid-stride  deterministic, evenly spaced over the tissue mask in raster
#                order. Preserves whole-slide coverage AND keeps local
#                neighbourhoods intact at a coarser pitch. Reproducible without
#                a seed. DEFAULT.
#   random       uniform random over tissue tiles without replacement. Same
#                coverage in expectation, but thins local neighbourhoods, which
#                is the signal LongNet's dilated attention reads. Seeded.
#   raster-prefix  legacy behaviour of extract_tiles_simple.py. Retained only to
#                reproduce the superseded results.
SAMPLING_METHODS = ("grid-stride", "random", "raster-prefix")


def tissue_mask_from_thumbnail(slide, tile_size, level0_dims):
    """Tile-granularity boolean tissue mask, built from a low-res thumbnail.

    Permissive on purpose: thumbnail pixels average away the texture that the
    level-0 std test keys on, so this pass only rejects obvious background. The
    exact level-0 criterion is applied later, in pass 2.
    """
    w0, h0 = level0_dims
    nx, ny = w0 // tile_size, h0 // tile_size
    if nx == 0 or ny == 0:
        return np.zeros((0, 0), dtype=bool)

    # One thumbnail pixel per tile, capped so huge slides stay cheap.
    thumb = slide.get_thumbnail((min(nx, 4096), min(ny, 4096)))
    arr = np.asarray(thumb.convert("RGB"))
    if arr.size == 0:
        return np.zeros((ny, nx), dtype=bool)

    # Resample to exactly (ny, nx) by nearest-neighbour indexing.
    yi = (np.arange(ny) * arr.shape[0] // max(ny, 1)).clip(0, arr.shape[0] - 1)
    xi = (np.arange(nx) * arr.shape[1] // max(nx, 1)).clip(0, arr.shape[1] - 1)
    cell = arr[np.ix_(yi, xi)]

    return cell.mean(axis=2) < 225.0


def select_positions(mask, n_tiles, method, rng):
    """Return list of (x_idx, y_idx) tile-grid positions to read at level 0."""
    ys, xs = np.nonzero(mask)
    cand = np.stack([xs, ys], axis=1)  # raster order: y outer, x inner
    n_cand = len(cand)
    if n_cand == 0:
        return cand

    if method == "raster-prefix":
        return cand[:n_tiles]

    if n_cand <= n_tiles:
        return cand

    if method == "grid-stride":
        # Evenly spaced over the raster-ordered tissue list. Deterministic.
        idx = np.linspace(0, n_cand - 1, num=n_tiles).round().astype(int)
        return cand[np.unique(idx)]

    if method == "random":
        idx = rng.choice(n_cand, size=n_tiles, replace=False)
        return cand[np.sort(idx)]  # keep raster order for sequence stability

    raise ValueError(f"unknown sampling method: {method}")


def extract_one(slide_path, encoder, transform, args, device):
    import openslide

    slide = openslide.OpenSlide(str(slide_path))
    try:
        level = 0
        w, h = slide.level_dimensions[level]
        ts = args.tile_size

        mask = tissue_mask_from_thumbnail(slide, ts, (w, h))
        if not mask.any():
            return None, "no_tissue_in_mask"

        rng = np.random.default_rng(args.seed)
        # Over-select: some candidates will fail the exact level-0 test below.
        target = int(args.n_tiles * args.oversample)
        positions = select_positions(mask, target, args.sampling, rng)

        tiles, coords = [], []
        for xi, yi in positions:
            x, y = int(xi) * ts, int(yi) * ts
            tile = slide.read_region((x, y), level, (ts, ts)).convert("RGB")
            arr = np.asarray(tile)
            # Identical criterion to extract_tiles_simple.py.
            if arr.mean() > 220 or arr.std() < 15:
                continue
            tiles.append(transform(tile))
            coords.append([x, y])
            if len(tiles) >= args.n_tiles:
                break

        if not tiles:
            return None, "no_tissue_tiles"

        batch_in = torch.stack(tiles)
        out = []
        with torch.no_grad():
            for b in range(0, len(batch_in), args.batch_size):
                chunk = batch_in[b:b + args.batch_size].to(device)
                out.append(encoder(chunk).cpu())
                del chunk
                if device == "cuda":
                    torch.cuda.empty_cache()

        return (torch.cat(out, dim=0), torch.tensor(coords)), None
    finally:
        slide.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", default="data/raw/tcga_luad_wsi/manifest.csv")
    p.add_argument("--wsi-dir", default="data/raw/tcga_luad_wsi")
    p.add_argument("--out-dir", default="data/processed/tile_embeddings_sampled")
    p.add_argument("--sampling", choices=SAMPLING_METHODS, default="grid-stride")
    p.add_argument("--n-tiles", type=int, default=2048)
    p.add_argument("--tile-size", type=int, default=256)
    p.add_argument("--oversample", type=float, default=1.25,
                   help="select this multiple of --n-tiles candidates, since "
                        "some fail the exact level-0 tissue test")
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--seed", type=int, default=0, help="only used by --sampling random")
    p.add_argument("--skip-existing", action="store_true")
    p.add_argument("--limit", type=int, default=None)
    args = p.parse_args()

    import timm

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Provenance: which sampling produced these bags. Without this, re-extracted
    # artifacts are indistinguishable from the truncated ones.
    (out_dir / "extraction_config.json").write_text(json.dumps(vars(args), indent=2))

    device = "cuda" if torch.cuda.is_available() else "cpu"
    encoder = timm.create_model("hf_hub:prov-gigapath/prov-gigapath", pretrained=True)
    encoder = encoder.eval().to(device)

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    df = pd.read_csv(args.manifest)
    if args.limit:
        df = df.head(args.limit)

    done = skipped = failed = 0
    for i, row in df.iterrows():
        pid = row["patient_id"]
        emb_path = out_dir / f"{pid}_tile_embeds.pt"
        if args.skip_existing and emb_path.exists():
            skipped += 1
            continue

        svs = Path(args.wsi_dir) / row["filename"]
        if not svs.exists():
            print(f"[SKIP] {pid}: SVS not found")
            skipped += 1
            continue

        print(f"[{done + failed + 1}] {pid}...", end=" ", flush=True)
        try:
            result, err = extract_one(svs, encoder, transform, args, device)
            if result is None:
                print(err)
                failed += 1
                continue
            embeds, coords = result
            torch.save(embeds, emb_path)
            torch.save(coords, out_dir / f"{pid}_coords.pt")
            print(f"{embeds.shape[0]} tiles {tuple(embeds.shape)}")
            done += 1
        except Exception as e:  # noqa: BLE001 - one bad slide must not stop the run
            print(f"FAILED: {e}")
            failed += 1

    print(f"\nDone: {done} | Skipped: {skipped} | Failed: {failed}")


if __name__ == "__main__":
    main()

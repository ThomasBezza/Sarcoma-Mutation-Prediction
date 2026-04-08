#!/usr/bin/env python3
"""Tile TCGA-LUAD whole slide images and extract 768-dim slide embeddings using
Prov-GigaPath's tile encoder (ViT-Giant) and slide encoder (LongNet)."""

import argparse
import logging
import os
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from typing import Optional

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
log = logging.getLogger(__name__)


def find_level_for_mpp(slide_path: str, target_mpp: float = 0.5) -> int:
    import openslide

    slide = openslide.OpenSlide(slide_path)
    try:
        native_mpp = float(slide.properties.get(openslide.PROPERTY_NAME_MPP_X, 0))
    except (ValueError, TypeError):
        native_mpp = 0

    if native_mpp <= 0:
        log.warning("Could not read MPP from %s; defaulting to level 0", slide_path)
        slide.close()
        return 0

    best_level = 0
    best_diff = float("inf")
    for level in range(slide.level_count):
        downsample = slide.level_downsamples[level]
        level_mpp = native_mpp * downsample
        diff = abs(level_mpp - target_mpp)
        if diff < best_diff:
            best_diff = diff
            best_level = level

    log.info(
        "  Slide native MPP=%.4f, selected level %d (effective MPP=%.4f)",
        native_mpp,
        best_level,
        native_mpp * slide.level_downsamples[best_level],
    )
    slide.close()
    return best_level


def tile_slide(slide_path: str, tile_dir: Path, level: int) -> list[str]:
    from gigapath.pipeline import tile_one_slide

    slide_name = os.path.basename(slide_path)
    save_dir = str(tile_dir)
    tile_one_slide(slide_path, save_dir=save_dir, level=level, tile_size=256)

    output_dir = tile_dir / "output" / slide_name
    if not output_dir.exists():
        log.error("Tiling produced no output for %s", slide_path)
        return []

    image_paths = sorted(
        str(p) for p in output_dir.iterdir() if p.suffix == ".png"
    )
    log.info("  Tiled into %d patches", len(image_paths))
    return image_paths


def extract_slide_embedding(
    image_paths: list[str],
    tile_encoder: torch.nn.Module,
    slide_encoder: torch.nn.Module,
    batch_size: int,
) -> Optional[np.ndarray]:
    from gigapath.pipeline import run_inference_with_tile_encoder

    if not image_paths:
        return None

    tile_out = run_inference_with_tile_encoder(
        image_paths,
        tile_encoder,
        batch_size=batch_size,
    )

    tile_embeds = tile_out["tile_embeds"]  # shape: [num_tiles, embed_dim]

    if tile_embeds is None or len(tile_embeds) == 0:
        return None

    embedding = tile_embeds.mean(dim=0).cpu().numpy()
    return embedding

def main():
    parser = argparse.ArgumentParser(description="Extract Prov-GigaPath slide embeddings for TCGA-LUAD WSIs")
    parser.add_argument("--wsi-dir", default="data/raw/tcga_luad_wsi")
    parser.add_argument("--manifest", default="data/raw/tcga_luad_wsi/manifest.csv")
    parser.add_argument("--tile-dir", default="data/processed/tiles")
    parser.add_argument("--output-dir", default="data/processed/embeddings")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--keep-tiles", action="store_true")
    parser.add_argument("--max-slides", type=int, default=None)
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--max-tiles", type=int, default=2048)
    args = parser.parse_args()

    assert "HF_TOKEN" in os.environ, (
        "Set the HF_TOKEN environment variable. "
        "Request access at https://huggingface.co/prov-gigapath/prov-gigapath"
    )

    wsi_dir = Path(args.wsi_dir)
    tile_dir = Path(args.tile_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    tile_dir.mkdir(parents=True, exist_ok=True)

    manifest = pd.read_csv(args.manifest, sep=None, engine="python")
    log.info("Manifest path: %s", args.manifest)
    log.info("Manifest columns: %s", list(manifest.columns))

    required_cols = ["patient_id", "filename", "id"]
    missing_cols = [c for c in required_cols if c not in manifest.columns]
    if missing_cols:
        raise ValueError(
            f"Manifest missing required columns {missing_cols}. "
            f"Parsed columns were: {list(manifest.columns)}"
        )
    log.info("Loaded manifest with %d slides", len(manifest))

    if args.max_slides is not None:
        manifest = manifest.head(args.max_slides)

    log.info("Loading Prov-GigaPath tile and slide encoders...")
    from gigapath.pipeline import load_tile_slide_encoder

    tile_encoder, slide_encoder = load_tile_slide_encoder(global_pool=True)

    all_embeddings = []
    all_patient_ids = []

    for idx, row in manifest.iterrows():
        patient_id = row["patient_id"]
        file_name = row["filename"]
        gdc_id = row["id"]
        slide_path = str(wsi_dir / gdc_id / file_name)

        emb_path = output_dir / f"{patient_id}_embedding.csv"
        if args.skip_existing and emb_path.exists():
            log.info("[%d/%d] Skipping %s (embedding exists)", idx + 1, len(manifest), patient_id)
            existing = pd.read_csv(emb_path, header=None).values.flatten()
            all_embeddings.append(existing)
            all_patient_ids.append(patient_id)
            continue

        if not os.path.exists(slide_path):
            log.warning("[%d/%d] SVS file not found: %s — skipping", idx + 1, len(manifest), slide_path)
            continue

        log.info("[%d/%d] Processing %s (%s)...", idx + 1, len(manifest), patient_id, file_name)

        level = find_level_for_mpp(slide_path, target_mpp=0.5)

        patient_tile_dir = tile_dir / patient_id
        image_paths = tile_slide(slide_path, patient_tile_dir, level)

        if not image_paths:
            log.warning("  No tiles produced for %s — skipping", patient_id)
            continue

        if args.max_tiles is not None and len(image_paths) > args.max_tiles:
            log.info("  Capping tiles from %d to %d for %s", len(image_paths), args.max_tiles, patient_id)
            image_paths = image_paths[:args.max_tiles]

        embedding = extract_slide_embedding(image_paths, tile_encoder, slide_encoder, args.batch_size)
        if embedding is None:
            log.warning("  Embedding extraction failed for %s", patient_id)
            continue

        pd.DataFrame([embedding]).to_csv(emb_path, index=False, header=False)
        log.info("  Saved embedding (%d dims) to %s", embedding.shape[0], emb_path)

        all_embeddings.append(embedding)
        all_patient_ids.append(patient_id)

        if not args.keep_tiles and patient_tile_dir.exists():
            shutil.rmtree(patient_tile_dir)

    if all_embeddings:
        dim = all_embeddings[0].shape[0]
        combined = pd.DataFrame(all_embeddings, columns=[f"dim_{i}" for i in range(dim)])
        combined.insert(0, "patient_id", all_patient_ids)
        combined_path = output_dir / "all_slide_embeddings.csv"
        combined.to_csv(combined_path, index=False)
        log.info("Consolidated embeddings for %d slides saved to %s", len(combined), combined_path)
    else:
        log.warning("No embeddings were extracted.")


if __name__ == "__main__":
    main()

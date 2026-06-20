#!/usr/bin/env python3
"""Tile TCGA-LUAD whole slide images and extract 768-dim slide-level embeddings
using Prov-GigaPath's tile encoder (ViT-Giant, 1536-dim per tile) followed by the
LongNet slide encoder, which aggregates tile embeddings with spatial coordinates."""

import argparse
import logging
import os
import shutil
import signal
import gc
from pathlib import Path
from datetime import datetime
from contextlib import contextmanager
from typing import Optional

import numpy as np
import pandas as pd
import torch
from PIL import ImageFile
import timm

ImageFile.LOAD_TRUNCATED_IMAGES = True  # don't crash on partial/truncated PNG tiles

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
log = logging.getLogger(__name__)

# Known problematic slides that cause hangs (pre-identified)
KNOWN_BLOCKERS = {
    'TCGA-38-6178',  # excessive tissue area, hangs during ROI processing
    'TCGA-49-4488',  # large tissue area (71949 x 109364 px)
    'TCGA-49-4490',  # large tissue area (84764 x 146801 px)
    'TCGA-50-5931',  # large tissue area (87221 x 115131 px)
    'TCGA-50-6591',  # large tissue area (80969 x 145297 px)
    'TCGA-53-A4EZ',  # very large tissue area (89988 x 133702 px)
    'TCGA-55-1596',  # large tissue area (70559 x 146818 px)
    'TCGA-55-7727',  # large tissue area (90260 x 134302 px)
    'TCGA-62-A46O',  # tiling failed
    'TCGA-62-A471',  # tiling failed (AttributeError: '_idat' object has no attribute 'fileno')
    'TCGA-69-7978',  # large tissue area, hangs during tiling
    'TCGA-69-7980',  # hangs during tiling
    'TCGA-73-4670',  # large tissue area (78670 x 134425 px), hangs during tiling
    'TCGA-73-4676',  # very large tissue area (85022 x 175550 px), hangs during ROI processing
    'TCGA-78-7147',  # tiling timeout (45 min)
    'TCGA-78-7149',  # tiling timeout (105083 x 77556 px)
    'TCGA-78-7150',  # tiling stuck (109349 x 84228 px)
    'TCGA-78-7154',  # tiling timeout (119923 x 84557 px)
    'TCGA-78-7220',  # tiling timeout (large tissue area)
    'TCGA-78-7535',  # tiling interrupted (110520 x 79505 px)
    'TCGA-78-8640',  # tiling timeout (128527 x 92875 px)
    'TCGA-86-8279',  # OOM-killed (90376 x 148686 px)
    'TCGA-86-8280',  # OOM-killed (87768 x 148713 px, 13.06 Gpx)
    'TCGA-NJ-A4YF',  # 86398 x 191231 px (16.52 Gpx)
    'TCGA-MN-A4N1',  # 92649 x 133463 px (12.37 Gpx)
    'TCGA-97-8179',  # 67948 x 173263 px (11.77 Gpx)
    'TCGA-93-A4JN',  # 92501 x 125495 px (11.61 Gpx)
    'TCGA-97-8175',  # 85460 x 132328 px (11.31 Gpx)
    'TCGA-L9-A8F4',  # 94093 x 119519 px (11.25 Gpx)
    'TCGA-97-7554',  # 92684 x 119952 px (11.12 Gpx)
    'TCGA-L9-A444',  # 84297 x 130424 px (10.99 Gpx)
    'TCGA-MN-A4N4',  # 90765 x 119519 px (10.85 Gpx)
    'TCGA-97-8172',  # 88444 x 122571 px (10.84 Gpx)
    'TCGA-86-8673',  # auto-detected
    'TCGA-95-7039',  # auto-detected
    'TCGA-95-7562',  # auto-detected
    'TCGA-97-7937',  # auto-detected
}

newly_discovered_blockers = []  # Track blockers found during this run


class TimeoutException(Exception):
    """Raised when operation exceeds timeout."""
    pass


@contextmanager
def timeout(max_seconds: int, operation_name: str = "operation"):
    """Context manager for timing out long-running operations.

    Args:
        max_seconds: Maximum time allowed in seconds
        operation_name: Description of what's being timed
    """
    def timeout_handler(signum, frame):
        raise TimeoutException(f"{operation_name} exceeded {max_seconds}s timeout")

    # Set signal handler and a alarm
    signal.signal(signal.SIGALRM, timeout_handler)
    signal.alarm(max_seconds)
    try:
        yield
    except TimeoutException as e:
        log.warning(f"  ⏱ {e}")
        raise
    finally:
        signal.alarm(0)  # Disable the alarm


def optimize_memory(patient_id: str = None):
    """Emergency memory cleanup for handling large tissue areas."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    if patient_id:
        log.debug(f"  Memory optimized for {patient_id}")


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


def tile_slide(slide_path: str, tile_dir: Path, level: int, timeout_minutes: int = 30, patient_id: str = None) -> list[str]:
    """Tile a WSI with timeout protection for large tissue areas.

    Args:
        slide_path: Path to SVS file
        tile_dir: Output directory for tiles
        level: Pyramid level to tile
        timeout_minutes: Max time for tiling operation (default 30 min)
        patient_id: Patient ID for blocker tracking

    Returns:
        List of tiled image paths, or empty list on timeout/error
    """
    from gigapath.pipeline import tile_one_slide

    slide_name = os.path.basename(slide_path)
    save_dir = str(tile_dir)

    try:
        # Add timeout for tiling operation which can hang on large tissue areas
        with timeout(timeout_minutes * 60, f"Tiling {patient_id or slide_name}"):
            tile_one_slide(slide_path, save_dir=save_dir, level=level, tile_size=256)
    except TimeoutException as e:
        log.error(f"  BLOCKER DETECTED: {patient_id} tiling timeout - {e}")
        if patient_id and patient_id not in KNOWN_BLOCKERS:
            newly_discovered_blockers.append(patient_id)
        return []
    except Exception as e:
        log.error(f"  Tiling failed for {patient_id}: {e}")
        return []

    # Clean memory after tiling to prepare for extraction
    optimize_memory(patient_id)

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
    from gigapath.pipeline import run_inference_with_tile_encoder, run_inference_with_slide_encoder

    if not image_paths:
        return None

    with torch.no_grad():
        tile_out = run_inference_with_tile_encoder(
            image_paths,
            tile_encoder,
            batch_size=batch_size,
        )

        tile_embeds = tile_out["tile_embeds"]
        coords = tile_out["coords"]

        if tile_embeds is None or len(tile_embeds) == 0:
            return None

        slide_out = run_inference_with_slide_encoder(
            slide_encoder_model=slide_encoder,
            tile_embeds=tile_embeds,
            coords=coords,
        )

        embedding = slide_out["last_layer_embed"].squeeze(0).cpu().numpy()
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
    parser.add_argument("--timeout-minutes", type=int, default=30, help="Timeout for ROI/tiling operations (default 30 min)")
    parser.add_argument("--skip-known-blockers", action="store_true", help="Skip known problematic slides")
    parser.add_argument("--blocker-log", type=str, default=None, help="Path to log newly discovered blockers")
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

    # Filter known blockers if requested
    original_count = len(manifest)
    if args.skip_known_blockers:
        manifest = manifest[~manifest['patient_id'].isin(KNOWN_BLOCKERS)]
        skipped_count = original_count - len(manifest)
        if skipped_count > 0:
            log.info(f"Skipped {skipped_count} known blocker slides")

    if args.max_slides is not None:
        manifest = manifest.head(args.max_slides)

    log.info("Loading Prov-GigaPath tile and slide encoders...")
    from gigapath.pipeline import load_tile_slide_encoder

    tile_encoder = timm.create_model("hf_hub:prov-gigapath/prov-gigapath", pretrained=True)
    tile_encoder = tile_encoder.eval().cuda()
    slide_encoder = None  # Not needed for AbMIL
    log.info("Loaded tile encoder only (skipped LongNet slide encoder)")

    all_embeddings = []
    all_patient_ids = []
    skipped_slides = []

    for idx, row in manifest.iterrows():
        patient_id = row["patient_id"]
        file_name = row["filename"]
        gdc_id = row["id"]
        slide_path = str(wsi_dir / file_name)

        # Check if slide is a known blocker
        if patient_id in KNOWN_BLOCKERS:
            log.info("[%d/%d] Skipping %s (known blocker)", idx + 1, len(manifest), patient_id)
            skipped_slides.append((patient_id, "known_blocker"))
            continue

        emb_path = output_dir / f"{patient_id}_embedding.csv"
        if args.skip_existing and emb_path.exists():
            log.info("[%d/%d] Skipping %s (embedding exists)", idx + 1, len(manifest), patient_id)
            existing = pd.read_csv(emb_path, header=None).values.flatten()
            all_embeddings.append(existing)
            all_patient_ids.append(patient_id)
            continue

        if not os.path.exists(slide_path):
            log.warning("[%d/%d] SVS file not found: %s — skipping", idx + 1, len(manifest), slide_path)
            skipped_slides.append((patient_id, "file_not_found"))
            continue

        log.info("[%d/%d] Processing %s (%s)...", idx + 1, len(manifest), patient_id, file_name)

        try:
            # Timeout protection for find_level_for_mpp
            with timeout(5 * 60, f"Level detection for {patient_id}"):
                level = find_level_for_mpp(slide_path, target_mpp=0.5)
        except TimeoutException as e:
            log.error(f"  BLOCKER DETECTED: {patient_id} level detection timeout - {e}")
            newly_discovered_blockers.append(patient_id)
            skipped_slides.append((patient_id, "level_detection_timeout"))
            continue

        patient_tile_dir = tile_dir / patient_id
        existing_tile_output = patient_tile_dir / "output" / file_name
        pre_tiled = list(existing_tile_output.glob("*.png")) if existing_tile_output.exists() else []

        # Skip re-tiling if tiles already exist on disk
        if pre_tiled:
            log.info("  Using %d existing tiles for %s", len(pre_tiled), patient_id)
            image_paths = sorted(str(p) for p in pre_tiled)
        else:
            # Tile with timeout protection
            try:
                image_paths = tile_slide(slide_path, patient_tile_dir, level, args.timeout_minutes, patient_id)
            except Exception as e:
                log.error(f"  Unexpected error during tiling: {e}")
                skipped_slides.append((patient_id, "tiling_error"))
                continue

        if not image_paths:
            log.warning("  No tiles produced or tiling timed out for %s — skipping", patient_id)
            skipped_slides.append((patient_id, "no_tiles_or_timeout"))
            continue

        if args.max_tiles is not None and len(image_paths) > args.max_tiles:
            log.info("  Capping tiles from %d to %d for %s", len(image_paths), args.max_tiles, patient_id)
            image_paths = image_paths[:args.max_tiles]
            optimize_memory(patient_id)

        try:
            from gigapath.pipeline import run_inference_with_tile_encoder
            with torch.no_grad():
                tile_out = run_inference_with_tile_encoder(
                    image_paths,
                    tile_encoder,
                    batch_size=args.batch_size,
                )
                tile_embeds = tile_out["tile_embeds"]
                coords = tile_out["coords"]

                if tile_embeds is None or len(tile_embeds) == 0:
                    log.warning("  No tile embeddings for %s", patient_id)
                    skipped_slides.append((patient_id, "no_tile_embeddings"))
                    continue

                tile_emb_path = output_dir / f"{patient_id}_tile_embeds.pt"
                coord_path = output_dir / f"{patient_id}_coords.pt"
                torch.save(tile_embeds.cpu(), tile_emb_path)
                torch.save(coords.cpu(), coord_path)
                log.info("  Saved %d tile embeddings (%d dim) to %s",
                         tile_embeds.shape[0], tile_embeds.shape[1], tile_emb_path)
                embedding = tile_embeds.mean(dim=0).cpu().numpy()
        except (torch.cuda.OutOfMemoryError, RuntimeError) as e:
            log.error(f"  GPU error for {patient_id}: {e}")
            skipped_slides.append((patient_id, "gpu_error"))
            optimize_memory(patient_id)
            continue
        if embedding is None:
            log.warning("  Embedding extraction failed for %s", patient_id)
            skipped_slides.append((patient_id, "embedding_extraction_failed"))
            continue

        pd.DataFrame([embedding]).to_csv(emb_path, index=False, header=False)
        log.info("  Saved embedding (%d dims) to %s", embedding.shape[0], emb_path)

        all_embeddings.append(embedding)
        all_patient_ids.append(patient_id)

        if not args.keep_tiles and patient_tile_dir.exists():
            shutil.rmtree(patient_tile_dir)

        # Periodic memory cleanup
        if len(all_patient_ids) % 10 == 0:
            optimize_memory()

    # Log newly discovered blockers
    if newly_discovered_blockers:
        log.warning(f"\n{'='*60}")
        log.warning(f"NEWLY DISCOVERED BLOCKERS ({len(newly_discovered_blockers)}):")
        log.warning(f"{'='*60}")
        for blocker in newly_discovered_blockers:
            log.warning(f"  - {blocker}")

        # Write to blocker log if specified
        if args.blocker_log:
            blocker_log_path = Path(args.blocker_log)
            blocker_log_path.parent.mkdir(parents=True, exist_ok=True)
            with open(blocker_log_path, 'a') as f:
                timestamp = datetime.now().isoformat()
                for blocker in newly_discovered_blockers:
                    f.write(f"{timestamp} {blocker}\n")
            log.info(f"Blocker log written to {blocker_log_path}")

    if all_embeddings:
        dim = all_embeddings[0].shape[0]
        combined = pd.DataFrame(all_embeddings, columns=[f"dim_{i}" for i in range(dim)])
        combined.insert(0, "patient_id", all_patient_ids)
        combined_path = output_dir / "all_slide_embeddings.csv"
        combined.to_csv(combined_path, index=False)
        log.info("Consolidated embeddings for %d slides saved to %s", len(combined), combined_path)
    else:
        log.warning("No embeddings were extracted.")

    # Final summary
    log.info(f"\n{'='*60}")
    log.info(f"EXTRACTION SUMMARY:")
    log.info(f"{'='*60}")
    log.info(f"✓ Completed: {len(all_patient_ids)}")
    log.info(f"✗ Skipped:   {len(skipped_slides)}")
    log.info(f"⚠ New blockers detected: {len(newly_discovered_blockers)}")
    if newly_discovered_blockers:
        log.info(f"  Blockers: {', '.join(newly_discovered_blockers)}")



if __name__ == "__main__":
    main()

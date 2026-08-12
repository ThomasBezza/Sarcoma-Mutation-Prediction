#!/usr/bin/env python3
"""Create shared Prov-GigaPath tile bags and both slide vectors.

Each patient is tiled once at a 0.5-MPP target grid. An Otsu thumbnail mask is
used to identify tissue, and an exact deterministic spatial sample of at most
2,048 coordinates is chosen before any full-resolution tile is loaded. The
same saved 1,536-d tile embeddings and coordinates feed LongNet, mean pooling,
and all MIL baselines.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import importlib.metadata
import inspect
import json
import logging
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from PIL import ImageFile

from tiles import (
    candidate_tile_coordinates,
    read_target_tile,
    slide_geometry,
    spatially_stratified_sample,
    tissue_mask_from_rgb,
    validate_bag_payload,
)
from validation import (
    GIGAPATH_COMMIT,
    GIGAPATH_PATCH,
    atomic_write_csv,
    atomic_write_json,
    git_state,
    load_cohort,
    require_extraction_dir,
    require_clean_code_state,
    sha256_file,
    utc_now,
)


ImageFile.LOAD_TRUNCATED_IMAGES = False
TILE_MODEL_REPO = "prov-gigapath/prov-gigapath"

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s"
)
log = logging.getLogger(__name__)

def tensor_state_hash(module: torch.nn.Module) -> str:
    """Hash names, shapes, dtypes, and exact model tensor bytes."""
    digest = hashlib.sha256()
    for name, tensor in sorted(module.state_dict().items()):
        value = tensor.detach().cpu().contiguous()
        digest.update(name.encode("utf-8"))
        digest.update(str(value.dtype).encode("ascii"))
        digest.update(np.asarray(value.shape, dtype=np.int64).tobytes())
        digest.update(value.numpy().tobytes())
        del value
    return digest.hexdigest()


def package_provenance(package_name: str) -> dict[str, Any]:
    try:
        version = importlib.metadata.version(package_name)
    except importlib.metadata.PackageNotFoundError:
        version = "unknown"
    try:
        module = __import__(package_name)
        package_dir = Path(inspect.getfile(module)).resolve().parent
        commit = subprocess.check_output(
            ["git", "-C", str(package_dir), "rev-parse", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        status = subprocess.check_output(
            ["git", "-C", str(package_dir), "status", "--porcelain"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        diff = subprocess.check_output(
            ["git", "-C", str(package_dir), "diff", "--binary", "HEAD"],
            stderr=subprocess.DEVNULL,
        )
        diff_sha256 = hashlib.sha256(diff).hexdigest()
    except (ImportError, OSError, subprocess.CalledProcessError, TypeError):
        package_dir = None
        commit = "unknown"
        status = "unknown"
        diff_sha256 = "unknown"
    return {
        "version": version,
        "path": str(package_dir) if package_dir else None,
        "git_commit": commit,
        "git_dirty": bool(status and status != "unknown"),
        "git_diff_sha256": diff_sha256,
    }


def huggingface_revision(repo_id: str, token: str | None) -> str:
    try:
        from huggingface_hub import HfApi

        return str(HfApi().model_info(repo_id, token=token).sha)
    except Exception as exc:
        raise RuntimeError(
            f"Could not resolve immutable Hugging Face revision for {repo_id}: {exc}"
        ) from exc


def load_models(
    device: torch.device,
    *,
    hash_weights: bool,
) -> tuple[torch.nn.Module, torch.nn.Module, Any, dict[str, Any]]:
    try:
        import timm
        from gigapath.pipeline import load_tile_slide_encoder
        from timm.data import create_transform, resolve_model_data_config
    except ImportError as exc:
        raise RuntimeError(
            "Prov-GigaPath extraction dependencies are unavailable. Install the "
            "GPU environment in environment.gigapath.lambda.lock.yml."
        ) from exc

    token = os.environ.get("HF_TOKEN")
    if not token:
        raise RuntimeError(
            "HF_TOKEN is required for the gated Prov-GigaPath model repository"
        )
    hf_revision = huggingface_revision(TILE_MODEL_REPO, token)
    log.info("Resolved %s revision %s", TILE_MODEL_REPO, hf_revision)
    gigapath_provenance = package_provenance("gigapath")
    patch_path = Path(__file__).resolve().parents[1] / GIGAPATH_PATCH
    if gigapath_provenance["git_commit"] != GIGAPATH_COMMIT:
        raise RuntimeError(
            "Prov-GigaPath must be an editable checkout at commit "
            f"{GIGAPATH_COMMIT}; see README.md"
        )
    if (
        gigapath_provenance["git_diff_sha256"]
        != sha256_file(patch_path)
    ):
        raise RuntimeError(
            "Prov-GigaPath checkout does not contain exactly the validated "
            f"compatibility patch {GIGAPATH_PATCH}"
        )
    tile_encoder, slide_encoder = load_tile_slide_encoder(global_pool=True)
    tile_encoder = tile_encoder.eval().to(device)
    slide_encoder = slide_encoder.eval().to(device)
    transform = create_transform(
        **resolve_model_data_config(tile_encoder), is_training=False
    )
    tile_hash = tensor_state_hash(tile_encoder) if hash_weights else "not-computed"
    slide_hash = tensor_state_hash(slide_encoder) if hash_weights else "not-computed"
    provenance = {
        "tile_model_repo": TILE_MODEL_REPO,
        "tile_model_hf_revision": hf_revision,
        "tile_model_sha256": tile_hash,
        "slide_model_sha256": slide_hash,
        "gigapath": {
            **gigapath_provenance,
            "required_commit": GIGAPATH_COMMIT,
            "required_patch": str(GIGAPATH_PATCH),
            "required_patch_sha256": sha256_file(patch_path),
        },
        "timm_version": getattr(timm, "__version__", "unknown"),
        "torch_version": torch.__version__,
        "device": str(device),
    }
    return tile_encoder, slide_encoder, transform, provenance


def actual_slide_md5(path: Path) -> str:
    digest = hashlib.md5()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def preflight_slides(
    cohort: pd.DataFrame,
    slides_dir: Path,
    *,
    verify_md5: bool,
) -> list[dict[str, str]]:
    failures: list[dict[str, str]] = []
    for row in cohort.itertuples(index=False):
        path = slides_dir / row.filename
        if not path.is_file():
            failures.append(
                {
                    "patient_id": row.patient_id,
                    "reason": "slide_file_missing",
                    "path": str(path),
                }
            )
            continue
        if int(path.stat().st_size) != int(row.size):
            failures.append(
                {
                    "patient_id": row.patient_id,
                    "reason": "slide_size_mismatch",
                    "path": str(path),
                }
            )
            continue
        if verify_md5 and actual_slide_md5(path).lower() != str(row.md5).lower():
            failures.append(
                {
                    "patient_id": row.patient_id,
                    "reason": "slide_md5_mismatch",
                    "path": str(path),
                }
            )
    return failures


def atomic_torch_save(value: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        temporary = Path(handle.name)
    try:
        torch.save(value, temporary)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def extract_tile_embeddings(
    slide: Any,
    coordinates: np.ndarray,
    geometry: Any,
    *,
    tile_encoder: torch.nn.Module,
    transform: Any,
    batch_size: int,
    device: torch.device,
) -> torch.Tensor:
    outputs: list[torch.Tensor] = []
    for start in range(0, len(coordinates), batch_size):
        images = [
            transform(read_target_tile(slide, coord, geometry))
            for coord in coordinates[start : start + batch_size]
        ]
        batch = torch.stack(images).to(device, non_blocking=True)
        with torch.inference_mode():
            embeddings = tile_encoder(batch)
        if isinstance(embeddings, (tuple, list)):
            embeddings = embeddings[0]
        if isinstance(embeddings, dict):
            if "x_norm_clstoken" in embeddings:
                embeddings = embeddings["x_norm_clstoken"]
            elif "last_hidden_state" in embeddings:
                embeddings = embeddings["last_hidden_state"]
            else:
                raise RuntimeError(
                    f"Unsupported tile encoder output keys: {sorted(embeddings)}"
                )
        if not isinstance(embeddings, torch.Tensor):
            raise RuntimeError("Tile encoder returned an unsupported output")
        if embeddings.ndim > 2:
            embeddings = embeddings[:, 0]
        outputs.append(embeddings.detach().float().cpu())
        del images, batch, embeddings
    result = torch.cat(outputs, dim=0)
    if result.shape != (len(coordinates), 1536):
        raise RuntimeError(
            f"Expected tile embeddings [{len(coordinates)},1536], got {result.shape}"
        )
    return result


def aggregate_vectors(
    tile_embeds: torch.Tensor,
    coords: torch.Tensor,
    slide_encoder: torch.nn.Module,
) -> tuple[np.ndarray, np.ndarray]:
    try:
        from gigapath.pipeline import run_inference_with_slide_encoder
    except ImportError as exc:
        raise RuntimeError("gigapath slide inference helper is unavailable") from exc

    with torch.inference_mode():
        output = run_inference_with_slide_encoder(
            slide_encoder_model=slide_encoder,
            tile_embeds=tile_embeds,
            coords=coords,
        )
    longnet = output["last_layer_embed"].squeeze(0).detach().float().cpu().numpy()
    mean_pool = tile_embeds.float().mean(dim=0).cpu().numpy()
    if longnet.shape != (768,):
        raise RuntimeError(f"Expected 768-d LongNet vector, got {longnet.shape}")
    if mean_pool.shape != (1536,):
        raise RuntimeError(f"Expected 1536-d mean-pool vector, got {mean_pool.shape}")
    return longnet, mean_pool


def resolve_device(value: str) -> torch.device:
    if value == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(value)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    return device


def metadata_matches_resume(
    payload: dict[str, Any],
    *,
    row: Any,
    extraction_id: str,
    max_tiles: int,
    model: dict[str, Any],
) -> None:
    validate_bag_payload(
        payload,
        patient_id=row.patient_id,
        slide_uuid=row.slide_uuid,
        slide_md5=row.md5,
        extraction_id=extraction_id,
        max_tiles=max_tiles,
    )
    metadata = payload["metadata"]
    expected = {
        "tile_model_hf_revision": model["tile_model_hf_revision"],
        "tile_model_sha256": model["tile_model_sha256"],
        "slide_model_sha256": model["slide_model_sha256"],
    }
    mismatches = {
        key: (metadata.get(key), value)
        for key, value in expected.items()
        if metadata.get(key) != value
    }
    if mismatches:
        raise RuntimeError(f"Existing bag model provenance mismatch: {mismatches}")


def process_slide(
    row: Any,
    *,
    slides_dir: Path,
    bag_path: Path,
    extraction_id: str,
    cohort_id: str,
    max_tiles: int,
    target_mpp: float,
    tile_size: int,
    min_tissue_fraction: float,
    thumbnail_size: int,
    batch_size: int,
    tile_encoder: torch.nn.Module,
    slide_encoder: torch.nn.Module,
    transform: Any,
    device: torch.device,
    model_provenance: dict[str, Any],
    resume: bool,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    if bag_path.exists():
        if not resume:
            raise RuntimeError(
                f"Tile bag already exists; pass --resume after validation: {bag_path}"
            )
        payload = torch.load(bag_path, map_location="cpu", weights_only=True)
        metadata_matches_resume(
            payload,
            row=row,
            extraction_id=extraction_id,
            max_tiles=max_tiles,
            model=model_provenance,
        )
        longnet, mean_pool = aggregate_vectors(
            payload["tile_embeds"], payload["coords"], slide_encoder
        )
        return longnet, mean_pool, payload["metadata"]

    try:
        import openslide
    except ImportError as exc:
        raise RuntimeError("openslide-python is required for WSI extraction") from exc

    slide_path = slides_dir / row.filename
    slide = openslide.OpenSlide(str(slide_path))
    started = time.time()
    try:
        geometry = slide_geometry(
            slide, target_mpp=target_mpp, tile_size=tile_size
        )
        thumbnail = slide.get_thumbnail(
            (thumbnail_size, thumbnail_size)
        ).convert("RGB")
        mask, threshold = tissue_mask_from_rgb(thumbnail)
        candidates, tissue_fractions = candidate_tile_coordinates(
            mask,
            target_width=geometry.target_width,
            target_height=geometry.target_height,
            tile_size=tile_size,
            min_tissue_fraction=min_tissue_fraction,
        )
        if len(candidates) == 0:
            raise RuntimeError("Otsu tissue mask produced no eligible tiles")
        selected = spatially_stratified_sample(candidates, max_tiles)
        selected_lookup = {tuple(coord): index for index, coord in enumerate(candidates)}
        selected_fractions = np.asarray(
            [tissue_fractions[selected_lookup[tuple(coord)]] for coord in selected],
            dtype=np.float32,
        )
        tile_embeds = extract_tile_embeddings(
            slide,
            selected,
            geometry,
            tile_encoder=tile_encoder,
            transform=transform,
            batch_size=batch_size,
            device=device,
        )
    finally:
        slide.close()

    coords = torch.as_tensor(selected, dtype=torch.int64)
    metadata = {
        "schema_version": 1,
        "created_at": utc_now(),
        "patient_id": row.patient_id,
        "slide_uuid": row.slide_uuid,
        "filename": row.filename,
        "slide_md5": row.md5,
        "cohort_id": cohort_id,
        "extraction_id": extraction_id,
        "target_mpp": target_mpp,
        "tile_size": tile_size,
        "max_tiles": max_tiles,
        "min_tissue_fraction": min_tissue_fraction,
        "candidate_tile_count": int(len(candidates)),
        "selected_tile_count": int(len(selected)),
        "otsu_threshold": threshold,
        "selected_tissue_fraction_min": float(selected_fractions.min()),
        "selected_tissue_fraction_mean": float(selected_fractions.mean()),
        "geometry": geometry.to_dict(),
        "elapsed_seconds": round(time.time() - started, 3),
        **model_provenance,
    }
    payload = {
        "tile_embeds": tile_embeds,
        "coords": coords,
        "metadata": metadata,
    }
    validate_bag_payload(
        payload,
        patient_id=row.patient_id,
        slide_uuid=row.slide_uuid,
        slide_md5=row.md5,
        extraction_id=extraction_id,
        max_tiles=max_tiles,
    )
    atomic_torch_save(payload, bag_path)
    longnet, mean_pool = aggregate_vectors(tile_embeds, coords, slide_encoder)
    return longnet, mean_pool, metadata


def vector_frame(
    patient_ids: list[str],
    vectors: list[np.ndarray],
    *,
    method: str,
    extraction_id: str,
    cohort_id: str,
) -> pd.DataFrame:
    if not vectors:
        return pd.DataFrame()
    matrix = np.stack(vectors)
    expected_dim = 768 if method == "LongNet" else 1536
    if matrix.shape != (len(patient_ids), expected_dim):
        raise RuntimeError(f"Invalid {method} matrix shape: {matrix.shape}")
    frame = pd.DataFrame(
        matrix, columns=[f"feature_{index}" for index in range(expected_dim)]
    )
    frame.insert(0, "cohort_id", cohort_id)
    frame.insert(0, "extraction_id", extraction_id)
    frame.insert(0, "method", method)
    frame.insert(0, "patient_id", patient_ids)
    return frame


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cohort",
        default="data/cohorts/cohort_343.csv",
    )
    parser.add_argument("--slides", default="data/slides")
    parser.add_argument(
        "--output-dir",
        default="data/processed/cohort_343",
    )
    parser.add_argument("--target-mpp", type=float, default=0.5)
    parser.add_argument("--tile-size", type=int, default=256)
    parser.add_argument("--max-tiles", type=int, default=2048)
    parser.add_argument("--min-tissue-fraction", type=float, default=0.10)
    parser.add_argument("--thumbnail-size", type=int, default=2048)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--device", default="auto")
    parser.add_argument(
        "--patient-ids",
        help="Optional comma-separated diagnostic subset; never publishable as complete",
    )
    parser.add_argument("--max-slides", type=int)
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Reuse only bags that pass complete source/model/config validation",
    )
    parser.add_argument(
        "--preflight",
        action="store_true",
        help="Check local slide coverage and integrity without loading models",
    )
    parser.add_argument(
        "--skip-slide-md5",
        action="store_true",
        help="Skip expensive local MD5 verification (recorded; not publication-safe)",
    )
    parser.add_argument(
        "--skip-model-weight-hash",
        action="store_true",
        help="Skip exact state hashes (recorded; not publication-safe)",
    )
    args = parser.parse_args()

    if args.target_mpp != 0.5 or args.tile_size != 256 or args.max_tiles != 2048:
        raise SystemExit(
            "Extraction requires --target-mpp 0.5 --tile-size 256 "
            "--max-tiles 2048"
        )
    output_dir = require_extraction_dir(args.output_dir)
    extraction_id = output_dir.name
    cohort, cohort_id = load_cohort(args.cohort)
    if args.patient_ids:
        requested = {
            item.strip() for item in args.patient_ids.split(",") if item.strip()
        }
        unknown = requested - set(cohort["patient_id"])
        if unknown:
            raise SystemExit(f"Unknown requested patient IDs: {sorted(unknown)}")
        cohort = cohort[cohort["patient_id"].isin(requested)].copy()
    if args.max_slides:
        cohort = cohort.head(args.max_slides).copy()

    slides_dir = Path(args.slides)
    failures = preflight_slides(
        cohort, slides_dir, verify_md5=not args.skip_slide_md5
    )
    if failures:
        output_dir.mkdir(parents=True, exist_ok=True)
        atomic_write_csv(output_dir / "preflight_failures.csv", pd.DataFrame(failures))
        raise SystemExit(
            f"EXTERNAL DATA BLOCKER: {len(failures)}/{len(cohort)} required "
            f"slides are missing or invalid; see {output_dir / 'preflight_failures.csv'}"
        )
    if args.preflight:
        print(
            f"Preflight passed for {len(cohort)} patients "
            f"(cohort_id={cohort_id}, extraction_id={extraction_id})"
        )
        return

    repo_root = Path(__file__).resolve().parents[1]
    repo = git_state(repo_root)
    require_clean_code_state(repo, label="Extraction code")
    if output_dir.exists() and not args.resume:
        raise SystemExit(
            f"Output directory exists: {output_dir}. Use a new extraction ID or "
            "--resume for strictly validated continuation."
        )
    output_dir.mkdir(parents=True, exist_ok=True)
    bags_dir = output_dir / "bags"
    bags_dir.mkdir(exist_ok=True)

    device = resolve_device(args.device)
    tile_encoder, slide_encoder, transform, model_provenance = load_models(
        device, hash_weights=not args.skip_model_weight_hash
    )
    extraction_config = {
        "schema_version": 1,
        "created_at": utc_now(),
        "extraction_id": extraction_id,
        "cohort_id": cohort_id,
        "cohort_path": str(args.cohort),
        "cohort_sha256": sha256_file(args.cohort),
        "target_mpp": args.target_mpp,
        "tile_size": args.tile_size,
        "max_tiles": args.max_tiles,
        "min_tissue_fraction": args.min_tissue_fraction,
        "thumbnail_size": args.thumbnail_size,
        "slide_md5_verified": not args.skip_slide_md5,
        "model_weight_hashes_computed": not args.skip_model_weight_hash,
        "code": repo,
        "model": model_provenance,
    }
    provenance_path = output_dir / "extraction.provenance.json"
    if provenance_path.exists():
        observed = json.loads(provenance_path.read_text(encoding="utf-8"))
        comparable_keys = [
            "extraction_id",
            "cohort_id",
            "cohort_sha256",
            "target_mpp",
            "tile_size",
            "max_tiles",
            "min_tissue_fraction",
            "thumbnail_size",
            "model",
        ]
        mismatch = {
            key: (observed.get(key), extraction_config.get(key))
            for key in comparable_keys
            if observed.get(key) != extraction_config.get(key)
        }
        if mismatch:
            raise SystemExit(f"Resume provenance mismatch: {mismatch}")
    else:
        atomic_write_json(provenance_path, extraction_config)

    completed_ids: list[str] = []
    longnet_vectors: list[np.ndarray] = []
    mean_vectors: list[np.ndarray] = []
    manifest_rows: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []
    for index, row in enumerate(cohort.itertuples(index=False), start=1):
        log.info("[%d/%d] %s", index, len(cohort), row.patient_id)
        bag_path = bags_dir / f"{row.patient_id}.pt"
        try:
            longnet, mean_pool, metadata = process_slide(
                row,
                slides_dir=slides_dir,
                bag_path=bag_path,
                extraction_id=extraction_id,
                cohort_id=cohort_id,
                max_tiles=args.max_tiles,
                target_mpp=args.target_mpp,
                tile_size=args.tile_size,
                min_tissue_fraction=args.min_tissue_fraction,
                thumbnail_size=args.thumbnail_size,
                batch_size=args.batch_size,
                tile_encoder=tile_encoder,
                slide_encoder=slide_encoder,
                transform=transform,
                device=device,
                model_provenance=model_provenance,
                resume=args.resume,
            )
            completed_ids.append(row.patient_id)
            longnet_vectors.append(longnet)
            mean_vectors.append(mean_pool)
            manifest_rows.append(
                {
                    "patient_id": row.patient_id,
                    "slide_uuid": row.slide_uuid,
                    "slide_md5": row.md5,
                    "bag_path": str(bag_path),
                    "bag_sha256": sha256_file(bag_path),
                    "candidate_tile_count": metadata["candidate_tile_count"],
                    "selected_tile_count": metadata["selected_tile_count"],
                    "status": "complete",
                }
            )
        except Exception as exc:
            log.exception("Extraction failed for %s", row.patient_id)
            errors.append(
                {"patient_id": row.patient_id, "reason": type(exc).__name__, "detail": str(exc)}
            )
        finally:
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    atomic_write_csv(
        output_dir / "extraction_manifest.csv", pd.DataFrame(manifest_rows)
    )
    if errors:
        atomic_write_csv(output_dir / "extraction_errors.csv", pd.DataFrame(errors))
        raise SystemExit(
            f"Extraction failed for {len(errors)} patients; incomplete outputs were "
            "saved for validated --resume but no slide-vector table was promoted"
        )
    if len(completed_ids) != len(cohort):
        raise RuntimeError("Extraction completed without full cohort coverage")

    longnet_frame = vector_frame(
        completed_ids,
        longnet_vectors,
        method="LongNet",
        extraction_id=extraction_id,
        cohort_id=cohort_id,
    )
    mean_frame = vector_frame(
        completed_ids,
        mean_vectors,
        method="MeanPool",
        extraction_id=extraction_id,
        cohort_id=cohort_id,
    )
    atomic_write_csv(output_dir / "LongNet_embeddings.csv", longnet_frame)
    atomic_write_csv(output_dir / "MeanPool_embeddings.csv", mean_frame)
    extraction_config["completed_at"] = utc_now()
    extraction_config["n_patients"] = len(completed_ids)
    extraction_config["artifacts"] = {
        "manifest_sha256": sha256_file(output_dir / "extraction_manifest.csv"),
        "longnet_sha256": sha256_file(output_dir / "LongNet_embeddings.csv"),
        "meanpool_sha256": sha256_file(output_dir / "MeanPool_embeddings.csv"),
    }
    atomic_write_json(provenance_path, extraction_config)
    log.info(
        "Canonical extraction complete for %d patients at %s",
        len(completed_ids),
        output_dir,
    )


if __name__ == "__main__":
    main()

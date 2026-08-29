"""Tile-selection helpers for WSI extraction."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any, Sequence

import numpy as np
from PIL import Image


@dataclass(frozen=True)
class SlideGeometry:
    native_mpp_x: float
    native_mpp_y: float
    target_mpp: float
    tile_size: int
    level: int
    level_downsample: float
    effective_mpp_x: float
    effective_mpp_y: float
    read_width: int
    read_height: int
    target_width: int
    target_height: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def otsu_threshold(gray: np.ndarray) -> float:
    """Return Otsu's threshold with deterministic plateau tie handling."""
    values = np.asarray(gray)
    if values.size == 0:
        raise ValueError("Cannot threshold an empty image")
    if values.dtype != np.uint8:
        values = np.clip(values, 0, 255).astype(np.uint8)
    histogram = np.bincount(values.ravel(), minlength=256).astype(np.float64)
    total = histogram.sum()
    bins = np.arange(256, dtype=np.float64)
    background_weight = np.cumsum(histogram)
    foreground_weight = total - background_weight
    cumulative = np.cumsum(histogram * bins)
    background_mean = np.divide(
        cumulative,
        background_weight,
        out=np.zeros_like(cumulative),
        where=background_weight > 0,
    )
    foreground_mean = np.divide(
        cumulative[-1] - cumulative,
        foreground_weight,
        out=np.zeros_like(cumulative),
        where=foreground_weight > 0,
    )
    between = (
        background_weight
        * foreground_weight
        * np.square(background_mean - foreground_mean)
    )
    maxima = np.flatnonzero(between == between.max())
    return float(maxima.mean())


def tissue_mask_from_rgb(image: Image.Image) -> tuple[np.ndarray, float]:
    gray = np.asarray(image.convert("L"), dtype=np.uint8)
    threshold = otsu_threshold(gray)
    return gray <= threshold, threshold


def _region_fraction(
    integral: np.ndarray, x0: int, y0: int, x1: int, y1: int
) -> float:
    total = (
        integral[y1, x1]
        - integral[y0, x1]
        - integral[y1, x0]
        + integral[y0, x0]
    )
    area = max(1, (x1 - x0) * (y1 - y0))
    return float(total / area)


def candidate_tile_coordinates(
    tissue_mask: np.ndarray,
    *,
    target_width: int,
    target_height: int,
    tile_size: int = 256,
    stride: int | None = None,
    min_tissue_fraction: float = 0.10,
) -> tuple[np.ndarray, np.ndarray]:
    """Enumerate lattice tile origins whose thumbnail footprint is tissue.

    Origins lie on a fixed ``stride``-spaced lattice in target-MPP pixel
    space (default: contiguous, ``stride == tile_size``), so the physical
    spacing between tiles is identical on every slide regardless of its
    tissue area. Tiles keep the ``tile_size`` footprint.
    """
    mask = np.asarray(tissue_mask, dtype=np.uint8)
    if mask.ndim != 2 or mask.size == 0:
        raise ValueError("Tissue mask must be a non-empty 2-D array")
    if stride is None:
        stride = tile_size
    if stride < 1:
        raise ValueError("stride must be a positive pixel count")
    if target_width < tile_size or target_height < tile_size:
        return np.empty((0, 2), dtype=np.int64), np.empty(0, dtype=np.float32)
    if not 0 <= min_tissue_fraction <= 1:
        raise ValueError("min_tissue_fraction must be in [0, 1]")

    integral = (
        np.pad(mask, ((1, 0), (1, 0)))
        .astype(np.int64)
        .cumsum(0)
        .cumsum(1)
    )
    mask_height, mask_width = mask.shape
    coordinates: list[tuple[int, int]] = []
    fractions: list[float] = []
    for y in range(0, target_height - tile_size + 1, stride):
        y0 = min(mask_height - 1, int(math.floor(y * mask_height / target_height)))
        y1 = min(
            mask_height,
            max(y0 + 1, int(math.ceil((y + tile_size) * mask_height / target_height))),
        )
        for x in range(0, target_width - tile_size + 1, stride):
            x0 = min(mask_width - 1, int(math.floor(x * mask_width / target_width)))
            x1 = min(
                mask_width,
                max(x0 + 1, int(math.ceil((x + tile_size) * mask_width / target_width))),
            )
            fraction = _region_fraction(integral, x0, y0, x1, y1)
            if fraction >= min_tissue_fraction:
                coordinates.append((x, y))
                fractions.append(fraction)
    return (
        np.asarray(coordinates, dtype=np.int64).reshape(-1, 2),
        np.asarray(fractions, dtype=np.float32),
    )


def slide_geometry(
    slide: Any,
    *,
    target_mpp: float = 0.5,
    tile_size: int = 256,
    mpp_tolerance: float = 0.05,
) -> SlideGeometry:
    """Resolve a pyramid level and read size for an exact physical tile field."""
    try:
        native_x = float(slide.properties["openslide.mpp-x"])
        native_y = float(slide.properties["openslide.mpp-y"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("Slide is missing valid openslide.mpp-x/y metadata") from exc
    if native_x <= 0 or native_y <= 0:
        raise ValueError("Slide MPP values must be positive")
    relative_difference = abs(native_x - native_y) / max(native_x, native_y)
    if relative_difference > mpp_tolerance:
        raise ValueError(
            f"Anisotropic MPP exceeds tolerance: x={native_x}, y={native_y}"
        )

    downsample_values = np.asarray(slide.level_downsamples, dtype=np.float64)
    effective = ((native_x + native_y) / 2.0) * downsample_values
    level = int(np.argmin(np.abs(np.log(effective / target_mpp))))
    downsample = float(downsample_values[level])
    effective_x = native_x * downsample
    effective_y = native_y * downsample
    physical_size = target_mpp * tile_size
    read_width = max(1, int(round(physical_size / effective_x)))
    read_height = max(1, int(round(physical_size / effective_y)))
    level0_width, level0_height = map(int, slide.level_dimensions[0])
    target_width = int(math.floor(level0_width * native_x / target_mpp))
    target_height = int(math.floor(level0_height * native_y / target_mpp))
    return SlideGeometry(
        native_mpp_x=native_x,
        native_mpp_y=native_y,
        target_mpp=target_mpp,
        tile_size=tile_size,
        level=level,
        level_downsample=downsample,
        effective_mpp_x=effective_x,
        effective_mpp_y=effective_y,
        read_width=read_width,
        read_height=read_height,
        target_width=target_width,
        target_height=target_height,
    )


def read_target_tile(
    slide: Any, coordinate: Sequence[int], geometry: SlideGeometry
) -> Image.Image:
    x_target, y_target = map(int, coordinate)
    x_level0 = int(round(x_target * geometry.target_mpp / geometry.native_mpp_x))
    y_level0 = int(round(y_target * geometry.target_mpp / geometry.native_mpp_y))
    tile = slide.read_region(
        (x_level0, y_level0),
        geometry.level,
        (geometry.read_width, geometry.read_height),
    ).convert("RGB")
    if tile.size != (geometry.tile_size, geometry.tile_size):
        tile = tile.resize(
            (geometry.tile_size, geometry.tile_size),
            resample=Image.Resampling.BICUBIC,
        )
    return tile


def _as_numpy(value: Any) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach().cpu()
    return np.asarray(value)


def validate_bag_payload(
    payload: dict[str, Any],
    *,
    patient_id: str,
    slide_uuid: str,
    slide_md5: str,
    extraction_id: str,
    stride: int,
    max_bag_tiles: int,
) -> None:
    required = {"tile_embeds", "coords", "tissue_fractions", "tile_stats", "metadata"}
    missing = required - set(payload)
    if missing:
        raise ValueError(f"Tile bag missing keys: {sorted(missing)}")
    embeds = payload["tile_embeds"]
    coords = payload["coords"]
    metadata = payload["metadata"]
    if getattr(embeds, "ndim", None) != 2 or embeds.shape[1] != 1536:
        raise ValueError("Tile embeddings must have shape [n, 1536]")
    if getattr(coords, "ndim", None) != 2 or coords.shape[1] != 2:
        raise ValueError("Coordinates must have shape [n, 2]")
    if len(embeds) != len(coords) or not 1 <= len(embeds) <= max_bag_tiles:
        raise ValueError("Tile embedding and coordinate counts are invalid")
    coords_np = _as_numpy(coords).astype(np.int64)
    if (coords_np < 0).any() or (coords_np % stride != 0).any():
        raise ValueError(
            f"Coordinates must lie on the non-negative {stride}-px lattice"
        )
    if len(np.unique(coords_np, axis=0)) != len(coords_np):
        raise ValueError("Coordinates contain duplicate lattice positions")
    stable_order = np.lexsort((coords_np[:, 0], coords_np[:, 1]))
    if not np.array_equal(stable_order, np.arange(len(coords_np))):
        raise ValueError("Coordinates are not in stable (y, x) lattice order")
    if metadata.get("candidate_tile_count") != len(embeds):
        raise ValueError(
            "Bag must contain every lattice tissue tile "
            "(candidate_tile_count != bag size)"
        )
    fractions = _as_numpy(payload["tissue_fractions"])
    if fractions.shape != (len(embeds),):
        raise ValueError("Per-tile tissue fractions must have shape [n]")
    if not np.isfinite(fractions).all() or ((fractions < 0) | (fractions > 1)).any():
        raise ValueError("Per-tile tissue fractions must be finite in [0, 1]")
    stats = _as_numpy(payload["tile_stats"])
    if stats.shape != (len(embeds), 6):
        raise ValueError(
            "Per-tile stain statistics must have shape [n, 6] "
            "(mean r,g,b then std r,g,b)"
        )
    if not np.isfinite(stats).all() or ((stats < 0) | (stats > 255)).any():
        raise ValueError("Per-tile stain statistics must be finite in [0, 255]")
    expected = {
        "patient_id": patient_id,
        "slide_uuid": slide_uuid,
        "slide_md5": slide_md5,
        "extraction_id": extraction_id,
        "stride": stride,
        "target_mpp": 0.5,
        "tile_size": 256,
    }
    mismatches = {
        key: (metadata.get(key), value)
        for key, value in expected.items()
        if metadata.get(key) != value
    }
    if mismatches:
        raise ValueError(f"Tile bag metadata mismatch: {mismatches}")

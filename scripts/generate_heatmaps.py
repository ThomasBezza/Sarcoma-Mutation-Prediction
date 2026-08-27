#!/usr/bin/env python3
"""Render only genuine held-out MIL attention saved during nested evaluation."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
import torch

from validation import (
    ValidationError,
    load_run_manifest,
    sha256_file,
)


ATTENTION_METHODS = ("AbMIL", "CLAM_SB")


def plot_attention(
    coords: np.ndarray,
    weights: np.ndarray,
    *,
    title: str,
    output: Path,
    corner_label: str = "",
) -> None:
    if coords.shape != (len(weights), 2):
        raise ValueError("Coordinate and attention shapes differ")
    if not np.isfinite(weights).all():
        raise ValueError("Attention contains non-finite values")
    minimum = float(weights.min())
    maximum = float(weights.max())
    normalized = (
        (weights - minimum) / (maximum - minimum)
        if maximum > minimum
        else np.full_like(weights, 0.5)
    )
    origin = coords.min(axis=0)
    extent = coords.max(axis=0)
    height = 6.0
    width = max(
        6.0,
        float(extent[0] - origin[0])
        / max(float(extent[1] - origin[1]), 1.0)
        * height,
    )
    figure, axis = plt.subplots(figsize=(width, height))
    color_map = plt.get_cmap("inferno")
    for index, (x_coord, y_coord) in enumerate(coords):
        axis.add_patch(
            patches.Rectangle(
                ((x_coord - origin[0]) / 256, (y_coord - origin[1]) / 256),
                1,
                1,
                facecolor=color_map(normalized[index]),
                edgecolor="none",
            )
        )
    axis.set_xlim(0, (extent[0] - origin[0]) / 256 + 1)
    axis.set_ylim((extent[1] - origin[1]) / 256 + 1, 0)
    axis.set_aspect("equal")
    axis.axis("off")
    axis.set_title(title)
    if corner_label:
        # Keep the gene/method identity inside the axes so cropped panels
        # (e.g. poster figures) still carry it.
        axis.annotate(
            corner_label,
            xy=(0.02, 0.98),
            xycoords="axes fraction",
            ha="left",
            va="top",
            fontsize=10,
            fontweight="bold",
            color="white",
            bbox={
                "boxstyle": "round,pad=0.25",
                "facecolor": "black",
                "alpha": 0.55,
                "edgecolor": "none",
            },
        )
    scalar = plt.cm.ScalarMappable(
        cmap=color_map, norm=plt.Normalize(vmin=minimum, vmax=maximum)
    )
    figure.colorbar(
        scalar,
        ax=axis,
        fraction=0.046,
        pad=0.04,
        label="Held-out model attention weight",
    )
    figure.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=200, bbox_inches="tight")
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--gene", required=True, choices=("TP53", "PIK3CA", "NTRK3"))
    parser.add_argument("--method", required=True, choices=ATTENTION_METHODS)
    parser.add_argument(
        "--patients",
        default="",
        help="Optional comma-separated patient IDs; default renders all",
    )
    parser.add_argument("--output-dir")
    args = parser.parse_args()

    run_dir, manifest = load_run_manifest(args.run_dir)
    logical_name = f"attention:{args.gene}:{args.method}"
    record = manifest.get("artifacts", {}).get(logical_name)
    if not record:
        raise SystemExit(
            f"No registered held-out attention artifact: {logical_name}. "
            "Embedding norms are not used as a fallback."
        )
    attention_path = run_dir / record["path"]
    if sha256_file(attention_path) != record["sha256"]:
        raise ValidationError("Attention artifact checksum mismatch")
    payload = torch.load(attention_path, map_location="cpu", weights_only=True)
    expected = {
        "run_id": run_dir.name,
        "cohort_id": manifest["cohort_id"],
        "gene": args.gene,
        "method": args.method,
        "attention_kind": "held_out_model_attention",
    }
    mismatches = {
        key: (payload.get(key), value)
        for key, value in expected.items()
        if payload.get(key) != value
    }
    if mismatches:
        raise ValidationError(f"Attention metadata mismatch: {mismatches}")
    records = payload["records"]
    requested = {
        item.strip() for item in args.patients.split(",") if item.strip()
    }
    if requested:
        unknown = sorted(requested - set(records))
        if unknown:
            raise SystemExit(f"Patients lack held-out attention: {unknown}")
        patient_ids = sorted(requested)
    else:
        patient_ids = sorted(records)
    output_dir = (
        Path(args.output_dir)
        if args.output_dir
        else run_dir / "figures" / "attention"
    )
    for patient_id in patient_ids:
        values = records[patient_id]
        plot_attention(
            values["coords"].numpy(),
            values["weights"].numpy(),
            title=(
                f"{args.method} held-out attention — {patient_id} "
                f"({args.gene}, fold {values['fold']})"
            ),
            corner_label=f"{args.gene} — {args.method}",
            output=output_dir
            / f"{args.gene}_{args.method}_{patient_id}_attention.png",
        )
    print(f"Rendered {len(patient_ids)} genuine held-out attention maps")


if __name__ == "__main__":
    main()

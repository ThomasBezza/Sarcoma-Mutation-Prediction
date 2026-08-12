#!/usr/bin/env python3
"""Render tile-embedding norms as diagnostics, never as attention or saliency."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from validation import require_extraction_dir
from generate_heatmaps import plot_attention


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extraction-dir", required=True)
    parser.add_argument("--patients", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[1]
    extraction_dir = require_extraction_dir(args.extraction_dir, repo_root)
    patient_ids = [
        item.strip() for item in args.patients.split(",") if item.strip()
    ]
    output_dir = Path(args.output_dir)
    for patient_id in patient_ids:
        bag_path = extraction_dir / "bags" / f"{patient_id}.pt"
        if not bag_path.exists():
            raise SystemExit(f"Bag missing: {bag_path}")
        payload = torch.load(bag_path, map_location="cpu", weights_only=True)
        norms = torch.linalg.vector_norm(
            payload["tile_embeds"].float(), dim=1
        ).numpy()
        plot_attention(
            payload["coords"].numpy(),
            norms,
            title=(
                f"Embedding-norm diagnostic — {patient_id}\n"
                "Not attention, attribution, or model importance"
            ),
            output=output_dir / f"{patient_id}_embedding_norm_DIAGNOSTIC.png",
        )
    print(
        f"Rendered {len(patient_ids)} embedding-norm diagnostics; "
        "these are not interpretability evidence."
    )


if __name__ == "__main__":
    main()

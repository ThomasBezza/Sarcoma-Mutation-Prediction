#!/usr/bin/env python3
"""Aggregate the multi-seed nested-CV sweep into one variance report.

Each sweep run repeats the full nested cross-validation with a different
``--seed`` (fold assignment, inner splits, and model selection all move
with it) in its own run directory. Every run is integrity-validated with
the same machinery as the primary run, only relaxing the required seed.
The report gives per-gene, per-method spread of pooled out-of-fold AUC
across seeds, which captures fold-assignment and model-selection variance
that patient-level bootstraps cannot.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from validation import (
    GENES,
    METHODS,
    ValidationError,
    atomic_write_csv,
    atomic_write_json,
    sha256_file,
    utc_now,
    validate_run,
)


def collect_run(
    run_dir: Path, methods: tuple[str, ...]
) -> tuple[int, list[dict[str, Any]]]:
    report = validate_run(
        run_dir,
        required_methods=methods,
        allow_draft=True,
        expected_seed=None,
    )
    manifest = json.loads((run_dir / "manifest.json").read_text())
    seeds = {
        int(profile["seed"])
        for name, profile in manifest.get("evaluations", {}).items()
        if name in methods
    }
    if len(seeds) != 1:
        raise ValidationError(f"{run_dir} mixes CV seeds: {sorted(seeds)}")
    seed = next(iter(seeds))
    rows: list[dict[str, Any]] = []
    for gene in GENES:
        for method in methods:
            frame = pd.read_csv(run_dir / "oof" / f"{gene}_{method}_oof.csv")
            labels = frame["true_label"].to_numpy(dtype=int)
            probabilities = frame["pred_prob"].to_numpy(dtype=float)
            fold_values = []
            for fold in sorted(frame["fold"].unique()):
                subset = frame[frame["fold"] == fold]
                fold_values.append(
                    float(
                        roc_auc_score(
                            subset["true_label"].to_numpy(dtype=int),
                            subset["pred_prob"].to_numpy(dtype=float),
                        )
                    )
                )
            rows.append(
                {
                    "run_id": run_dir.name,
                    "seed": seed,
                    "gene": gene,
                    "method": method,
                    "pooled_oof_auc": float(
                        roc_auc_score(labels, probabilities)
                    ),
                    "fold_auc_sd": float(np.std(fold_values, ddof=1)),
                    "extraction_id": str(frame["extraction_id"].iloc[0]),
                    "status": report["status"],
                }
            )
    return seed, rows


def summarize(per_seed: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for (gene, method), group in per_seed.groupby(["gene", "method"]):
        values = group["pooled_oof_auc"].to_numpy(dtype=float)
        rows.append(
            {
                "gene": gene,
                "method": method,
                "n_seeds": len(values),
                "auc_mean": float(values.mean()),
                "auc_sd": float(values.std(ddof=1)) if len(values) > 1 else 0.0,
                "auc_min": float(values.min()),
                "auc_max": float(values.max()),
                "auc_range": float(values.max() - values.min()),
                "mean_fold_auc_sd": float(group["fold_auc_sd"].mean()),
                "seeds": json.dumps(sorted(group["seed"].tolist())),
            }
        )
    return pd.DataFrame(rows).sort_values(["gene", "method"]).reset_index(
        drop=True
    )


def make_figure(per_seed: pd.DataFrame, output: Path) -> None:
    genes = sorted(per_seed["gene"].unique())
    methods = sorted(per_seed["method"].unique())
    figure, axes = plt.subplots(
        1, len(genes), figsize=(4.8 * len(genes), 4.6), squeeze=False
    )
    for axis, gene in zip(axes[0], genes):
        subset = per_seed[per_seed["gene"] == gene]
        positions = np.arange(len(methods))
        for index, method in enumerate(methods):
            values = subset[subset["method"] == method][
                "pooled_oof_auc"
            ].to_numpy(dtype=float)
            jitter = (np.arange(len(values)) - (len(values) - 1) / 2) * 0.04
            axis.scatter(
                np.full(len(values), positions[index]) + jitter,
                values,
                s=22,
                alpha=0.85,
            )
            axis.hlines(
                values.mean(),
                positions[index] - 0.22,
                positions[index] + 0.22,
                color="black",
                linewidth=1.4,
            )
        axis.set_xticks(positions)
        axis.set_xticklabels(methods, rotation=45, ha="right", fontsize=8)
        axis.set_title(f"{gene}: pooled OOF AUC across CV seeds")
        axis.set_ylabel("Pooled out-of-fold ROC-AUC")
        axis.grid(axis="y", alpha=0.25)
    figure.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=300, bbox_inches="tight")
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run-dirs",
        nargs="+",
        required=True,
        help="Sweep run directories, one per seed (include the seed-42 run)",
    )
    parser.add_argument(
        "--output-dir",
        required=True,
        help="Summary directory, e.g. results/seed_sweep_summary",
    )
    parser.add_argument("--methods", default=",".join(METHODS))
    args = parser.parse_args()

    methods = tuple(
        item.strip() for item in args.methods.split(",") if item.strip()
    )
    unknown = sorted(set(methods) - set(METHODS))
    if unknown:
        raise SystemExit(f"Unknown methods: {unknown}")
    if len(args.run_dirs) < 2:
        raise SystemExit("Provide at least two sweep runs")

    all_rows: list[dict[str, Any]] = []
    seeds: list[int] = []
    for run_dir in args.run_dirs:
        try:
            seed, rows = collect_run(Path(run_dir), methods)
        except ValidationError as exc:
            raise SystemExit(f"INVALID SWEEP RUN {run_dir}: {exc}") from exc
        seeds.append(seed)
        all_rows.extend(rows)
    if len(set(seeds)) != len(seeds):
        raise SystemExit(f"Sweep runs repeat seeds: {sorted(seeds)}")
    extraction_ids = {row["extraction_id"] for row in all_rows}
    if len(extraction_ids) != 1:
        raise SystemExit(
            f"Sweep runs mix extraction IDs: {sorted(extraction_ids)}"
        )

    per_seed = pd.DataFrame(all_rows)
    summary = summarize(per_seed)
    output_dir = Path(args.output_dir)
    per_seed_path = output_dir / "seed_spread_per_seed.csv"
    summary_path = output_dir / "seed_spread_summary.csv"
    figure_path = output_dir / "seed_spread.png"
    atomic_write_csv(per_seed_path, per_seed)
    atomic_write_csv(summary_path, summary)
    make_figure(per_seed, figure_path)
    atomic_write_json(
        output_dir / "provenance.json",
        {
            "schema_version": 1,
            "created_at": utc_now(),
            "runs": [
                {
                    "run_dir": str(run_dir),
                    "manifest_sha256": sha256_file(
                        Path(run_dir) / "manifest.json"
                    ),
                }
                for run_dir in args.run_dirs
            ],
            "seeds": sorted(seeds),
            "methods": list(methods),
            "extraction_id": next(iter(extraction_ids)),
            "outputs": {
                "per_seed_sha256": sha256_file(per_seed_path),
                "summary_sha256": sha256_file(summary_path),
            },
        },
    )
    print(summary.to_string(index=False))
    print(f"\nSaved seed-sweep report to {output_dir}")


if __name__ == "__main__":
    main()

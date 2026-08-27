#!/usr/bin/env python3
"""Aggregate positive-subsampling learning-curve diagnostics for one run.

Scans every diagnostic evaluation whose training positives were capped
(``--train-positives`` in the training scripts), computes pooled and
per-fold out-of-fold AUCs per (gene, method, cap, subsample seed), adds
the uncapped primary result as the rightmost reference point, and writes
a table plus a figure under ``<run>/diagnostics/learning_curves``.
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
    atomic_write_csv,
    load_run_manifest,
    register_artifact,
    require_current_code_state,
)


def pooled_and_fold_aucs(frame: pd.DataFrame) -> tuple[float, list[float]]:
    labels = frame["true_label"].to_numpy(dtype=int)
    probabilities = frame["pred_prob"].to_numpy(dtype=float)
    pooled = float(roc_auc_score(labels, probabilities))
    fold_values = []
    for fold in sorted(frame["fold"].unique()):
        subset = frame[frame["fold"] == fold]
        fold_labels = subset["true_label"].to_numpy(dtype=int)
        if len(np.unique(fold_labels)) != 2:
            raise SystemExit(f"Fold {fold} lacks both classes")
        fold_values.append(
            float(
                roc_auc_score(
                    fold_labels, subset["pred_prob"].to_numpy(dtype=float)
                )
            )
        )
    return pooled, fold_values


def effective_positives(
    selection_path: Path, gene: str, method: str
) -> float | None:
    if not selection_path.exists():
        return None
    selection = pd.read_csv(selection_path)
    subset = selection[
        (selection["gene"] == gene) & (selection["method"] == method)
    ]
    if subset.empty or "n_train_positive" not in subset.columns:
        return None
    return float(subset["n_train_positive"].mean())


def collect_rows(run_dir: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for oof_path in sorted(run_dir.glob("diagnostics/*/oof/*_oof.csv")):
        frame = pd.read_csv(oof_path)
        if "train_positives_cap" not in frame.columns:
            continue
        caps = frame["train_positives_cap"].dropna().unique()
        if len(caps) != 1:
            continue
        if str(frame.get("fold_scheme", pd.Series(["random"])).iloc[0]) != "random":
            continue
        gene = str(frame["gene"].iloc[0])
        method = str(frame["method"].iloc[0])
        cap = int(caps[0])
        seeds = frame["subsample_seed"].dropna().unique()
        subsample_seed = int(seeds[0]) if len(seeds) == 1 else None
        pooled, fold_values = pooled_and_fold_aucs(frame)
        rows.append(
            {
                "gene": gene,
                "method": method,
                "train_positives_cap": cap,
                "subsample_seed": subsample_seed,
                "mean_effective_train_positives": effective_positives(
                    oof_path.parents[1] / "models" / f"{method}_selection.csv",
                    gene,
                    method,
                ),
                "pooled_oof_auc": pooled,
                "fold_auc_mean": float(np.mean(fold_values)),
                "fold_auc_sd": float(np.std(fold_values, ddof=1)),
                "fold_aucs": json.dumps(
                    [round(value, 6) for value in fold_values]
                ),
                "source": str(oof_path.relative_to(run_dir)),
            }
        )
    return rows


def reference_rows(
    run_dir: Path, curve: pd.DataFrame
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for (gene, method), _ in curve.groupby(["gene", "method"]):
        primary_path = run_dir / "oof" / f"{gene}_{method}_oof.csv"
        if not primary_path.exists():
            continue
        frame = pd.read_csv(primary_path)
        pooled, fold_values = pooled_and_fold_aucs(frame)
        rows.append(
            {
                "gene": gene,
                "method": method,
                "train_positives_cap": None,
                "subsample_seed": None,
                "mean_effective_train_positives": effective_positives(
                    run_dir / "models" / f"{method}_selection.csv",
                    gene,
                    method,
                ),
                "pooled_oof_auc": pooled,
                "fold_auc_mean": float(np.mean(fold_values)),
                "fold_auc_sd": float(np.std(fold_values, ddof=1)),
                "fold_aucs": json.dumps(
                    [round(value, 6) for value in fold_values]
                ),
                "source": str(primary_path.relative_to(run_dir)),
            }
        )
    return rows


def make_figure(curve: pd.DataFrame, output: Path) -> None:
    genes = sorted(curve["gene"].unique())
    figure, axes = plt.subplots(
        1, len(genes), figsize=(5.4 * len(genes), 4.6), squeeze=False
    )
    for axis, gene in zip(axes[0], genes):
        subset = curve[curve["gene"] == gene]
        for method in sorted(subset["method"].unique()):
            points = subset[subset["method"] == method].copy()
            capped = points[points["train_positives_cap"].notna()]
            summary = (
                capped.groupby("train_positives_cap")["pooled_oof_auc"]
                .agg(["mean", "std", "count"])
                .reset_index()
                .sort_values("train_positives_cap")
            )
            axis.errorbar(
                summary["train_positives_cap"],
                summary["mean"],
                yerr=summary["std"].fillna(0.0),
                marker="o",
                capsize=3,
                label=method,
            )
            reference = points[points["train_positives_cap"].isna()]
            if not reference.empty:
                axis.axhline(
                    float(reference["pooled_oof_auc"].iloc[0]),
                    linestyle=":",
                    linewidth=1,
                    color=axis.lines[-1].get_color(),
                )
        axis.set_title(f"{gene}: AUC vs. training positives per fold")
        axis.set_xlabel("Positive-sample cap per outer-training partition")
        axis.set_ylabel("Pooled out-of-fold ROC-AUC")
        axis.grid(alpha=0.25)
        axis.legend(fontsize=8)
    figure.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=300, bbox_inches="tight")
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True)
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[1]
    run_dir, manifest = load_run_manifest(args.run_dir)
    require_current_code_state(
        manifest.get("code", {}), repo_root=repo_root, label="Run code"
    )
    rows = collect_rows(run_dir)
    if not rows:
        raise SystemExit(
            "No capped-positive diagnostics found; run the training scripts "
            "with --train-positives first"
        )
    curve = pd.DataFrame(rows)
    curve = pd.concat(
        [curve, pd.DataFrame(reference_rows(run_dir, curve))],
        ignore_index=True,
    ).sort_values(["gene", "method", "train_positives_cap"])

    output_dir = run_dir / "diagnostics" / "learning_curves"
    table_path = output_dir / "learning_curve.csv"
    figure_path = output_dir / "learning_curve.png"
    atomic_write_csv(table_path, curve)
    make_figure(curve, figure_path)
    register_artifact(run_dir, "diagnostic:learning_curve:table", table_path)
    register_artifact(run_dir, "diagnostic:learning_curve:figure", figure_path)
    print(
        f"Aggregated {len(rows)} capped evaluations into {table_path} "
        f"and {figure_path}"
    )


if __name__ == "__main__":
    main()

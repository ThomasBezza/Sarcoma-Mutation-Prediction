#!/usr/bin/env python3
"""Create paired statistics, figures, and poster values for a validated run."""

from __future__ import annotations

import argparse
import json
import os
import tempfile
import zlib
from pathlib import Path
from typing import Any, Callable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    roc_auc_score,
    roc_curve,
)

from validation import (
    GENES,
    METHODS,
    ValidationError,
    atomic_write_csv,
    atomic_write_json,
    load_cohort,
    load_run_manifest,
    register_artifact,
    require_current_code_state,
    update_run_manifest,
    validate_run,
)


BASELINES = ("MeanPool", "AbMIL", "CLAM_SB", "TransMIL")
METHOD_LABELS = {
    "LongNet": "LongNet",
    "MeanPool": "Mean-pool",
    "AbMIL": "AbMIL",
    "CLAM_SB": "CLAM-SB",
    "TransMIL": "TransMIL",
}
COLORS = {
    "LongNet": "#8C1515",
    "MeanPool": "#6B7C8C",
    "AbMIL": "#B26A6A",
    "CLAM_SB": "#D3A37A",
    "TransMIL": "#7B6D8D",
}


def atomic_write_text(path: str | Path, value: str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", dir=path.parent, delete=False
    ) as handle:
        handle.write(value)
        temporary = Path(handle.name)
    os.replace(temporary, path)


def _compute_midrank(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values)
    sorted_values = values[order]
    ranks = np.zeros(len(values), dtype=float)
    start = 0
    while start < len(values):
        stop = start + 1
        while stop < len(values) and sorted_values[stop] == sorted_values[start]:
            stop += 1
        ranks[start:stop] = 0.5 * (start + stop - 1) + 1
        start = stop
    output = np.empty(len(values), dtype=float)
    output[order] = ranks
    return output


def _fast_delong(
    predictions: np.ndarray, positive_count: int
) -> tuple[np.ndarray, np.ndarray]:
    positives = predictions[:, :positive_count]
    negatives = predictions[:, positive_count:]
    n_models = predictions.shape[0]
    n_positive = positives.shape[1]
    n_negative = negatives.shape[1]
    if n_positive < 2 or n_negative < 2:
        raise ValueError("DeLong requires at least two samples in each class")
    positive_ranks = np.empty_like(positives, dtype=float)
    negative_ranks = np.empty_like(negatives, dtype=float)
    total_ranks = np.empty_like(predictions, dtype=float)
    for index in range(n_models):
        positive_ranks[index] = _compute_midrank(positives[index])
        negative_ranks[index] = _compute_midrank(negatives[index])
        total_ranks[index] = _compute_midrank(predictions[index])
    aucs = (
        total_ranks[:, :n_positive].sum(axis=1)
        / n_positive
        / n_negative
        - (n_positive + 1.0) / (2.0 * n_negative)
    )
    v01 = (
        total_ranks[:, :n_positive] - positive_ranks
    ) / n_negative
    v10 = 1.0 - (
        total_ranks[:, n_positive:] - negative_ranks
    ) / n_positive
    covariance = np.cov(v01) / n_positive + np.cov(v10) / n_negative
    return aucs, np.atleast_2d(covariance)


def delong_pvalue(
    y_true: np.ndarray,
    probability_a: np.ndarray,
    probability_b: np.ndarray,
) -> tuple[float, float, float]:
    labels = np.asarray(y_true, dtype=int)
    if set(np.unique(labels)) != {0, 1}:
        raise ValueError("DeLong requires binary labels with both classes")
    order = (-labels).argsort(kind="mergesort")
    predictions = np.vstack(
        [
            np.asarray(probability_a, dtype=float)[order],
            np.asarray(probability_b, dtype=float)[order],
        ]
    )
    aucs, covariance = _fast_delong(predictions, int(labels.sum()))
    contrast = np.array([[1.0, -1.0]])
    variance = float((contrast @ covariance @ contrast.T)[0, 0])
    if variance <= 0:
        p_value = 1.0 if np.isclose(aucs[0], aucs[1]) else 0.0
    else:
        z_value = float((aucs[0] - aucs[1]) / np.sqrt(variance))
        p_value = float(2.0 * stats.norm.sf(abs(z_value)))
    return float(aucs[0]), float(aucs[1]), p_value


def bh_adjust(p_values: np.ndarray) -> np.ndarray:
    values = np.asarray(p_values, dtype=float)
    order = np.argsort(values)
    adjusted = np.empty(len(values), dtype=float)
    running = 1.0
    for rank in range(len(values) - 1, -1, -1):
        index = order[rank]
        running = min(running, values[index] * len(values) / (rank + 1))
        adjusted[index] = min(running, 1.0)
    return adjusted


def holm_adjust(p_values: np.ndarray) -> np.ndarray:
    values = np.asarray(p_values, dtype=float)
    order = np.argsort(values)
    adjusted = np.empty(len(values), dtype=float)
    running = 0.0
    for rank, index in enumerate(order):
        running = max(running, (len(values) - rank) * values[index])
        adjusted[index] = min(running, 1.0)
    return adjusted


def expected_calibration_error(
    labels: np.ndarray, probabilities: np.ndarray, n_bins: int = 10
) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    value = 0.0
    for index in range(n_bins):
        if index == n_bins - 1:
            selected = (
                (probabilities >= bins[index])
                & (probabilities <= bins[index + 1])
            )
        else:
            selected = (
                (probabilities >= bins[index])
                & (probabilities < bins[index + 1])
            )
        if selected.any():
            value += float(selected.mean()) * abs(
                float(labels[selected].mean())
                - float(probabilities[selected].mean())
            )
    return value


def sensitivity_at_specificity(
    labels: np.ndarray, probabilities: np.ndarray, target: float = 0.95
) -> float:
    false_positive_rate, true_positive_rate, _ = roc_curve(
        labels, probabilities
    )
    valid = (1.0 - false_positive_rate) >= target
    return float(true_positive_rate[valid].max()) if valid.any() else float("nan")


METRICS: dict[str, Callable[[np.ndarray, np.ndarray], float]] = {
    "roc_auc": lambda y, p: float(roc_auc_score(y, p)),
    "pr_auc": lambda y, p: float(average_precision_score(y, p)),
    "brier": lambda y, p: float(brier_score_loss(y, p)),
    "ece": lambda y, p: expected_calibration_error(y, p, n_bins=10),
    "sens_at_95spec": lambda y, p: sensitivity_at_specificity(y, p, 0.95),
}


def stratified_bootstrap_indices(
    labels: np.ndarray, n_bootstrap: int, seed: int
) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    negative = np.flatnonzero(labels == 0)
    positive = np.flatnonzero(labels == 1)
    if len(negative) == 0 or len(positive) == 0:
        raise ValueError("Stratified bootstrap requires both classes")
    indices: list[np.ndarray] = []
    for _ in range(n_bootstrap):
        sample = np.concatenate(
            [
                rng.choice(negative, size=len(negative), replace=True),
                rng.choice(positive, size=len(positive), replace=True),
            ]
        )
        indices.append(sample)
    return indices


def metric_intervals(
    labels: np.ndarray,
    probabilities: np.ndarray,
    *,
    n_bootstrap: int,
    seed: int,
) -> dict[str, float]:
    indices = stratified_bootstrap_indices(labels, n_bootstrap, seed)
    output: dict[str, float] = {}
    for name, metric in METRICS.items():
        point = metric(labels, probabilities)
        bootstrap = np.asarray(
            [metric(labels[index], probabilities[index]) for index in indices],
            dtype=float,
        )
        finite = bootstrap[np.isfinite(bootstrap)]
        output[name] = point
        output[f"{name}_ci_lower"] = (
            float(np.percentile(finite, 2.5)) if len(finite) else float("nan")
        )
        output[f"{name}_ci_upper"] = (
            float(np.percentile(finite, 97.5)) if len(finite) else float("nan")
        )
    return output


def paired_delta_interval(
    labels: np.ndarray,
    longnet: np.ndarray,
    baseline: np.ndarray,
    *,
    n_bootstrap: int,
    seed: int,
) -> tuple[float, float, float]:
    point = float(
        roc_auc_score(labels, longnet) - roc_auc_score(labels, baseline)
    )
    differences = []
    for index in stratified_bootstrap_indices(labels, n_bootstrap, seed):
        differences.append(
            roc_auc_score(labels[index], longnet[index])
            - roc_auc_score(labels[index], baseline[index])
        )
    return (
        point,
        float(np.percentile(differences, 2.5)),
        float(np.percentile(differences, 97.5)),
    )


def load_oof_tables(
    run_dir: Path,
) -> tuple[dict[tuple[str, str], pd.DataFrame], str]:
    tables: dict[tuple[str, str], pd.DataFrame] = {}
    extraction_ids: set[str] = set()
    for gene in GENES:
        expected_order: list[str] | None = None
        for method in METHODS:
            frame = pd.read_csv(run_dir / "oof" / f"{gene}_{method}_oof.csv")
            frame = frame.sort_values("patient_id").reset_index(drop=True)
            if expected_order is None:
                expected_order = frame["patient_id"].astype(str).tolist()
            elif frame["patient_id"].astype(str).tolist() != expected_order:
                raise ValidationError(
                    f"{gene} method OOF rows are not patient-for-patient aligned"
                )
            extraction_ids.update(frame["extraction_id"].astype(str).unique())
            tables[(gene, method)] = frame
    if len(extraction_ids) != 1:
        raise ValidationError(
            f"Run mixes extraction IDs across methods: {sorted(extraction_ids)}"
        )
    return tables, next(iter(extraction_ids))


def compute_statistics(
    tables: dict[tuple[str, str], pd.DataFrame],
    *,
    n_bootstrap: int,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    metric_rows: list[dict[str, Any]] = []
    for gene in GENES:
        for method in METHODS:
            frame = tables[(gene, method)]
            labels = frame["true_label"].to_numpy(dtype=int)
            probabilities = frame["pred_prob"].to_numpy(dtype=float)
            method_seed = seed + zlib.crc32(f"{gene}:{method}".encode())
            metric_rows.append(
                {
                    "gene": gene,
                    "method": method,
                    "n": len(frame),
                    "n_positive": int(labels.sum()),
                    "prevalence": float(labels.mean()),
                    **metric_intervals(
                        labels,
                        probabilities,
                        n_bootstrap=n_bootstrap,
                        seed=method_seed,
                    ),
                }
            )

    comparison_rows: list[dict[str, Any]] = []
    for gene in GENES:
        longnet = tables[(gene, "LongNet")]
        labels = longnet["true_label"].to_numpy(dtype=int)
        longnet_probability = longnet["pred_prob"].to_numpy(dtype=float)
        for baseline in BASELINES:
            other = tables[(gene, baseline)]
            if not np.array_equal(
                labels, other["true_label"].to_numpy(dtype=int)
            ):
                raise ValidationError(f"{gene}/{baseline} label mismatch")
            baseline_probability = other["pred_prob"].to_numpy(dtype=float)
            auc_longnet, auc_baseline, p_value = delong_pvalue(
                labels, longnet_probability, baseline_probability
            )
            delta, delta_lower, delta_upper = paired_delta_interval(
                labels,
                longnet_probability,
                baseline_probability,
                n_bootstrap=n_bootstrap,
                seed=seed + zlib.crc32(f"delta:{gene}:{baseline}".encode()),
            )
            comparison_rows.append(
                {
                    "gene": gene,
                    "reference": "LongNet",
                    "baseline": baseline,
                    "n": len(labels),
                    "auc_longnet": auc_longnet,
                    "auc_baseline": auc_baseline,
                    "delta_auc": delta,
                    "delta_auc_ci_lower": delta_lower,
                    "delta_auc_ci_upper": delta_upper,
                    "p_delong": p_value,
                }
            )
    comparisons = pd.DataFrame(comparison_rows)
    if len(comparisons) != 12:
        raise RuntimeError(
            f"Predefined correction family must contain 12 tests, found "
            f"{len(comparisons)}"
        )
    comparisons["p_bh"] = bh_adjust(comparisons["p_delong"].to_numpy())
    comparisons["p_holm"] = holm_adjust(comparisons["p_delong"].to_numpy())
    comparisons["reject_bh_0_05"] = comparisons["p_bh"] < 0.05
    comparisons["reject_holm_0_05"] = comparisons["p_holm"] < 0.05
    return pd.DataFrame(metric_rows), comparisons


def make_auc_figure(metrics: pd.DataFrame, output: Path) -> None:
    figure, axis = plt.subplots(figsize=(11, 5.8))
    x_positions = np.arange(len(GENES))
    width = 0.16
    for index, method in enumerate(METHODS):
        subset = metrics.set_index(["gene", "method"])
        rows = [subset.loc[(gene, method)] for gene in GENES]
        heights = np.asarray([row["roc_auc"] for row in rows])
        lower = np.asarray(
            [row["roc_auc"] - row["roc_auc_ci_lower"] for row in rows]
        )
        upper = np.asarray(
            [row["roc_auc_ci_upper"] - row["roc_auc"] for row in rows]
        )
        offset = (index - (len(METHODS) - 1) / 2) * width
        axis.bar(
            x_positions + offset,
            heights,
            width * 0.92,
            yerr=[lower, upper],
            capsize=2.5,
            color=COLORS[method],
            edgecolor="black",
            linewidth=0.5,
            label=METHOD_LABELS[method],
        )
    axis.axhline(0.5, color="gray", linestyle="--", linewidth=1)
    longnet = metrics[metrics["method"] == "LongNet"].set_index("gene")
    axis.set_xticks(x_positions)
    axis.set_xticklabels(
        [
            f"{gene}\n({int(longnet.loc[gene, 'n_positive'])}/"
            f"{int(longnet.loc[gene, 'n'])} mutant)"
            for gene in GENES
        ]
    )
    axis.set_ylabel("Pooled out-of-fold ROC-AUC")
    axis.set_title("Canonical same-cohort mutation-prediction performance")
    axis.set_ylim(0.3, 1.0)
    axis.grid(axis="y", linestyle=":", alpha=0.35)
    axis.legend(ncol=5, loc="upper center", bbox_to_anchor=(0.5, 1.14), frameon=False)
    figure.tight_layout()
    figure.savefig(output, dpi=300, bbox_inches="tight")
    plt.close(figure)


def make_roc_figure(
    tables: dict[tuple[str, str], pd.DataFrame], output: Path
) -> None:
    figure, axes = plt.subplots(1, 3, figsize=(13.5, 4.4))
    line_styles = {
        "LongNet": "-",
        "MeanPool": "--",
        "AbMIL": "-.",
        "CLAM_SB": ":",
        "TransMIL": (0, (3, 1, 1, 1)),
    }
    for axis, gene in zip(axes, GENES):
        for method in METHODS:
            frame = tables[(gene, method)]
            labels = frame["true_label"].to_numpy(dtype=int)
            probabilities = frame["pred_prob"].to_numpy(dtype=float)
            false_positive, true_positive, _ = roc_curve(labels, probabilities)
            area = roc_auc_score(labels, probabilities)
            axis.plot(
                false_positive,
                true_positive,
                color=COLORS[method],
                linestyle=line_styles[method],
                linewidth=2 if method == "LongNet" else 1.5,
                label=f"{METHOD_LABELS[method]} ({area:.2f})",
            )
        axis.plot([0, 1], [0, 1], color="#AAAAAA", linestyle="--", linewidth=1)
        labels = tables[(gene, "LongNet")]["true_label"].to_numpy(dtype=int)
        axis.set_title(
            f"{gene} ({int(labels.sum())}/{len(labels)} mutant)"
        )
        axis.set_xlabel("False-positive rate")
        axis.set_xlim(0, 1)
        axis.set_ylim(0, 1)
        axis.grid(alpha=0.2)
        axis.legend(loc="lower right", fontsize=7.5)
    axes[0].set_ylabel("True-positive rate")
    figure.suptitle("Pooled patient-level out-of-fold ROC curves")
    figure.tight_layout()
    figure.savefig(output, dpi=300, bbox_inches="tight")
    plt.close(figure)


def make_delta_figure(
    metrics: pd.DataFrame, comparisons: pd.DataFrame, output: Path
) -> None:
    prevalence = (
        metrics[metrics["method"] == "LongNet"]
        .set_index("gene")["prevalence"]
        .to_dict()
    )
    figure, axis = plt.subplots(figsize=(8.4, 5.2))
    markers = {
        "MeanPool": "o",
        "AbMIL": "s",
        "CLAM_SB": "^",
        "TransMIL": "D",
    }
    for baseline in BASELINES:
        subset = comparisons[comparisons["baseline"] == baseline].copy()
        subset["prevalence"] = subset["gene"].map(prevalence)
        subset = subset.sort_values("prevalence")
        axis.plot(
            subset["prevalence"] * 100,
            subset["delta_auc"],
            color=COLORS[baseline],
            marker=markers[baseline],
            linewidth=1.5,
            markersize=7,
            label=f"LongNet − {METHOD_LABELS[baseline]}",
        )
        for row in subset.itertuples(index=False):
            axis.annotate(
                row.gene,
                (prevalence[row.gene] * 100, row.delta_auc),
                xytext=(4, 5),
                textcoords="offset points",
                fontsize=7,
                color=COLORS[baseline],
            )
    axis.axhline(0, color="#444444", linestyle="--", linewidth=1)
    axis.set_xlabel("Mutation prevalence (%)")
    axis.set_ylabel("Paired ΔROC-AUC (LongNet − baseline)")
    axis.set_title(
        "Three-gene descriptive comparison (no fitted prevalence trend)"
    )
    axis.grid(alpha=0.25)
    axis.legend(fontsize=8, ncol=2)
    figure.tight_layout()
    figure.savefig(output, dpi=300, bbox_inches="tight")
    plt.close(figure)


def latex_fragment(
    metrics: pd.DataFrame, comparisons: pd.DataFrame, run_id: str
) -> str:
    metric_lookup = metrics.set_index(["gene", "method"])
    comparison_lookup = comparisons.set_index(["gene", "baseline"])
    lines = [
        "% AUTO-GENERATED. DO NOT EDIT.",
        f"% Validated run: {run_id}",
        r"\newcommand{\ValidatedRunID}{" + run_id.replace("_", r"\_") + "}",
        r"\newcommand{\ValidatedAUCFigure}{../results/"
        + run_id
        + r"/figures/auc_comparison.png}",
        r"\newcommand{\ValidatedROCFigure}{../results/"
        + run_id
        + r"/figures/roc_curves.png}",
        r"\newcommand{\ValidatedDeltaFigure}{../results/"
        + run_id
        + r"/figures/delta_vs_prevalence_descriptive.png}",
        r"\newcommand{\ValidatedResultsTable}{%",
        r"\begin{tabular}{llccccc}",
        r"\toprule",
        r"Gene & Method & ROC-AUC (95\% CI) & $\Delta$AUC & $p_{\mathrm{BH}}$ & PR-AUC & Sens@95 / ECE\\",
        r"\midrule",
    ]
    for gene_index, gene in enumerate(GENES):
        for method in METHODS:
            metric = metric_lookup.loc[(gene, method)]
            if method == "LongNet":
                delta = "--"
                adjusted = "--"
            else:
                comparison = comparison_lookup.loc[(gene, method)]
                delta = f"{comparison['delta_auc']:+.3f}"
                adjusted = f"{comparison['p_bh']:.3f}"
            method_label = METHOD_LABELS[method].replace("-", r"--")
            lines.append(
                f"{gene} & {method_label} & "
                f"{metric['roc_auc']:.3f} "
                f"({metric['roc_auc_ci_lower']:.3f}--"
                f"{metric['roc_auc_ci_upper']:.3f}) & "
                f"{delta} & {adjusted} & {metric['pr_auc']:.3f} & "
                f"{metric['sens_at_95spec']:.3f} / {metric['ece']:.3f}"
                + r"\\"
            )
        if gene_index < len(GENES) - 1:
            lines.append(r"\midrule")
    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}%",
            r"}",
            (
                r"\newcommand{\ValidatedResultsSummary}{All numerical claims "
                r"must be read from validated run \texttt{\ValidatedRunID}; "
                r"point-estimate differences are not described as significant "
                r"unless the predefined 12-test correction family rejects the "
                r"null hypothesis.}"
            ),
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--n-bootstrap", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--poster-fragment",
        default="poster/validated_results.tex",
        help="Generated poster include; alternate paths are rejected",
    )
    args = parser.parse_args()
    if args.n_bootstrap != 1000:
        raise SystemExit("Reporting requires exactly 1,000 bootstraps")
    repo_root = Path(__file__).resolve().parents[1]
    poster_fragment = Path(args.poster_fragment).resolve()
    expected_fragment = repo_root / "poster" / "validated_results.tex"
    if poster_fragment != expected_fragment:
        raise SystemExit("Reporting must write poster/validated_results.tex")

    run_dir, manifest = load_run_manifest(args.run_dir)
    if set(manifest.get("completed_methods", [])) != set(METHODS):
        raise SystemExit(
            "All five methods must complete the publishable profile before statistics"
        )
    require_current_code_state(
        manifest.get("code", {}),
        repo_root=repo_root,
        label="Run code",
    )
    validate_run(run_dir, allow_draft=True)
    cohort, cohort_id = load_cohort(manifest["cohort_path"])
    if cohort_id != manifest["cohort_id"]:
        raise SystemExit("Run/cohort mismatch")
    tables, extraction_id = load_oof_tables(run_dir)
    metrics, comparisons = compute_statistics(
        tables, n_bootstrap=args.n_bootstrap, seed=args.seed
    )

    metrics_path = run_dir / "metrics" / "performance.csv"
    comparisons_path = run_dir / "metrics" / "paired_comparisons.csv"
    family_path = run_dir / "metrics" / "analysis_family.json"
    atomic_write_csv(metrics_path, metrics)
    atomic_write_csv(comparisons_path, comparisons)
    atomic_write_json(
        family_path,
        {
            "schema_version": 1,
            "run_id": run_dir.name,
            "cohort_id": cohort_id,
            "extraction_id": extraction_id,
            "bootstrap": {
                "kind": "patient-level stratified",
                "resamples": args.n_bootstrap,
                "seed": args.seed,
            },
            "comparisons": {
                "reference": "LongNet",
                "baselines": list(BASELINES),
                "genes": list(GENES),
                "n_tests": 12,
                "tests": "paired DeLong",
                "corrections": ["Benjamini-Hochberg", "Holm"],
            },
        },
    )

    figure_paths = [
        run_dir / "figures" / "auc_comparison.png",
        run_dir / "figures" / "roc_curves.png",
        run_dir / "figures" / "delta_vs_prevalence_descriptive.png",
    ]
    make_auc_figure(metrics, figure_paths[0])
    make_roc_figure(tables, figure_paths[1])
    make_delta_figure(metrics, comparisons, figure_paths[2])
    latex_path = run_dir / "latex" / "results_table.tex"
    fragment = latex_fragment(metrics, comparisons, run_dir.name)
    atomic_write_text(latex_path, fragment)
    atomic_write_text(poster_fragment, fragment)

    for logical_name, path in [
        ("metrics:performance", metrics_path),
        ("metrics:comparisons", comparisons_path),
        ("metrics:family", family_path),
        ("latex:results", latex_path),
        ("figure:auc", figure_paths[0]),
        ("figure:roc", figure_paths[1]),
        ("figure:delta_descriptive", figure_paths[2]),
    ]:
        register_artifact(run_dir, logical_name, path)
    update_run_manifest(
        run_dir,
        {
            "status": "complete",
            "statistics": {
                "n_bootstrap": args.n_bootstrap,
                "correction_family_size": 12,
                "extraction_id": extraction_id,
                "poster_fragment": str(
                    poster_fragment.relative_to(repo_root)
                ),
            },
        },
    )
    validate_run(run_dir)
    print(
        f"Validated statistics, figures, and LaTeX for run {run_dir.name}; "
        "run status is complete."
    )


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Site- and TMB-confound diagnostics for a completed full-grid run.

Four analyses, all written under ``<run>/diagnostics/confounds`` and
registered as diagnostic artifacts:

1. Site prediction: cross-validated AUC for predicting the TCGA tissue
   source site directly from slide embeddings (macro one-vs-rest).
2. Per-site gene AUC: pooled out-of-fold AUC recomputed inside each site
   with enough patients and both classes.
3. TMB: Spearman correlations of labels and of every method's predictions
   with TMB, plus ROC-AUC within cohort TMB tertiles.
4. Site-scheme comparison: if a site-grouped-fold diagnostic evaluation
   exists, its AUC next to the primary random-fold AUC.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from train_classical import load_embedding_matrix
from validation import (
    GENES,
    METHODS,
    atomic_write_csv,
    load_cohort,
    load_run_manifest,
    register_artifact,
    require_current_code_state,
    validate_run,
)


SITE_PREDICTION_METHODS = ("LongNet", "MeanPool768", "MeanPool")
TERTILE_LABELS = ("T1_low", "T2_mid", "T3_high")


def site_prediction_rows(
    embeddings_dir: Path,
    cohort: pd.DataFrame,
    cohort_id: str,
    *,
    min_site_patients: int,
    seed: int,
) -> list[dict[str, Any]]:
    sites = cohort.set_index("patient_id")["tissue_source_site"].astype(str)
    counts = sites.value_counts()
    kept_sites = sorted(counts[counts >= min_site_patients].index)
    if len(kept_sites) < 2:
        raise SystemExit("Fewer than two sites meet the minimum patient count")
    rows: list[dict[str, Any]] = []
    for method in SITE_PREDICTION_METHODS:
        X, patient_ids, _ = load_embedding_matrix(
            embeddings_dir / f"{method}_embeddings.csv",
            method=method,
            cohort=cohort,
            cohort_id=cohort_id,
        )
        site_labels = sites.loc[patient_ids].to_numpy()
        mask = np.isin(site_labels, kept_sites)
        X_kept = X[mask]
        y_kept = site_labels[mask]
        splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
        probabilities = np.zeros((len(y_kept), len(kept_sites)))
        for train_index, test_index in splitter.split(X_kept, y_kept):
            model = Pipeline(
                [
                    ("scaler", StandardScaler()),
                    (
                        "pca",
                        PCA(
                            n_components=min(
                                50, X_kept.shape[1], len(train_index) - 1
                            ),
                            random_state=seed,
                        ),
                    ),
                    (
                        "classifier",
                        LogisticRegression(
                            max_iter=5000,
                            class_weight="balanced",
                            random_state=seed,
                        ),
                    ),
                ]
            )
            model.fit(X_kept[train_index], y_kept[train_index])
            ordered = np.asarray(model.classes_)
            fold_probabilities = model.predict_proba(X_kept[test_index])
            for column, site in enumerate(ordered):
                probabilities[test_index, kept_sites.index(site)] = (
                    fold_probabilities[:, column]
                )
        macro_auc = float(
            roc_auc_score(
                y_kept,
                probabilities,
                multi_class="ovr",
                average="macro",
                labels=kept_sites,
            )
        )
        rows.append(
            {
                "method": method,
                "n_patients": int(mask.sum()),
                "n_sites": len(kept_sites),
                "min_site_patients": min_site_patients,
                "macro_ovr_auc": macro_auc,
                "chance_level": 0.5,
                "note": (
                    "AUC above 0.5 quantifies how much site identity is "
                    "encoded in the embeddings"
                ),
            }
        )
    return rows


def per_site_auc_rows(
    tables: dict[tuple[str, str], pd.DataFrame],
    cohort: pd.DataFrame,
    *,
    min_site_patients: int,
) -> list[dict[str, Any]]:
    sites = cohort.set_index("patient_id")["tissue_source_site"].astype(str)
    rows: list[dict[str, Any]] = []
    for (gene, method), frame in tables.items():
        frame = frame.assign(
            site=frame["patient_id"].map(sites).astype(str)
        )
        for site, group in frame.groupby("site"):
            labels = group["true_label"].to_numpy(dtype=int)
            if len(group) < min_site_patients or len(np.unique(labels)) != 2:
                continue
            rows.append(
                {
                    "gene": gene,
                    "method": method,
                    "site": site,
                    "n": len(group),
                    "n_positive": int(labels.sum()),
                    "roc_auc": float(
                        roc_auc_score(
                            labels, group["pred_prob"].to_numpy(dtype=float)
                        )
                    ),
                }
            )
    return rows


def tmb_rows(
    tables: dict[tuple[str, str], pd.DataFrame],
    cohort: pd.DataFrame,
    tmb: pd.DataFrame,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    tmb_values = tmb.set_index("patient_id")["tmb_nonsynonymous"]
    cohort_tmb = cohort["patient_id"].map(tmb_values)
    if cohort_tmb.isna().any():
        missing = cohort.loc[cohort_tmb.isna(), "patient_id"].tolist()
        raise SystemExit(f"TMB missing for cohort patients: {missing[:10]}")
    cuts = np.quantile(cohort_tmb.to_numpy(dtype=float), [1 / 3, 2 / 3])

    def tertile_of(values: np.ndarray) -> np.ndarray:
        return np.digitize(values, cuts)

    correlation_rows: list[dict[str, Any]] = []
    tertile_rows: list[dict[str, Any]] = []
    for gene in GENES:
        gene_labels = (
            tables[(gene, "LongNet")]["true_label"].to_numpy(dtype=int)
        )
        gene_tmb = (
            tables[(gene, "LongNet")]["patient_id"].map(tmb_values)
        ).to_numpy(dtype=float)
        rho, p_value = spearmanr(gene_labels, gene_tmb)
        correlation_rows.append(
            {
                "gene": gene,
                "method": "true_label",
                "spearman_rho_vs_tmb": float(rho),
                "p_value": float(p_value),
                "n": len(gene_labels),
            }
        )
        for method in METHODS:
            frame = tables[(gene, method)]
            predictions = frame["pred_prob"].to_numpy(dtype=float)
            method_tmb = frame["patient_id"].map(tmb_values).to_numpy(
                dtype=float
            )
            rho, p_value = spearmanr(predictions, method_tmb)
            correlation_rows.append(
                {
                    "gene": gene,
                    "method": method,
                    "spearman_rho_vs_tmb": float(rho),
                    "p_value": float(p_value),
                    "n": len(predictions),
                }
            )
            labels = frame["true_label"].to_numpy(dtype=int)
            tertiles = tertile_of(method_tmb)
            for index, name in enumerate(TERTILE_LABELS):
                selected = tertiles == index
                tertile_labels = labels[selected]
                row: dict[str, Any] = {
                    "gene": gene,
                    "method": method,
                    "tertile": name,
                    "tmb_cut_lower": float(cuts[0]) if index > 0 else None,
                    "tmb_cut_upper": (
                        float(cuts[1]) if index < 2 else None
                    ),
                    "n": int(selected.sum()),
                    "n_positive": int(tertile_labels.sum()),
                }
                if len(np.unique(tertile_labels)) == 2:
                    row["roc_auc"] = float(
                        roc_auc_score(
                            tertile_labels, predictions[selected]
                        )
                    )
                else:
                    row["roc_auc"] = None
                    row["note"] = "single-class tertile"
                tertile_rows.append(row)
    return correlation_rows, tertile_rows


def site_scheme_rows(
    run_dir: Path,
    tables: dict[tuple[str, str], pd.DataFrame],
    *,
    n_bootstrap: int = 1000,
    seed: int = 0,
) -> list[dict[str, Any]]:
    site_oof_dir = run_dir / "diagnostics" / "site" / "oof"
    if not site_oof_dir.is_dir():
        return []
    rows: list[dict[str, Any]] = []
    for oof_path in sorted(site_oof_dir.glob("*_oof.csv")):
        frame = pd.read_csv(oof_path)
        gene = str(frame["gene"].iloc[0])
        method = str(frame["method"].iloc[0])
        labels = frame["true_label"].to_numpy(dtype=int)
        site_auc = float(
            roc_auc_score(labels, frame["pred_prob"].to_numpy(dtype=float))
        )
        row: dict[str, Any] = {
            "gene": gene,
            "method": method,
            "site_grouped_auc": site_auc,
            "random_fold_auc": None,
            "delta_auc": None,
            "delta_ci_low": None,
            "delta_ci_high": None,
            "n": len(frame),
            "n_bootstrap_valid": None,
        }
        primary = tables.get((gene, method))
        if primary is not None:
            merged = frame.merge(
                primary,
                on="patient_id",
                suffixes=("_site", "_random"),
                validate="one_to_one",
            )
            if len(merged) != len(frame) or len(merged) != len(primary):
                raise SystemExit(
                    f"{gene}/{method}: site and random OOF cover different patients"
                )
            y_site = merged["true_label_site"].to_numpy(dtype=int)
            y_random = merged["true_label_random"].to_numpy(dtype=int)
            if (y_site != y_random).any():
                raise SystemExit(
                    f"{gene}/{method}: labels disagree between fold schemes"
                )
            p_site = merged["pred_prob_site"].to_numpy(dtype=float)
            p_random = merged["pred_prob_random"].to_numpy(dtype=float)
            random_auc = float(roc_auc_score(y_site, p_random))
            # Paired patient-level bootstrap of the scheme difference: the
            # same resampled patients feed both AUCs so the CI reflects the
            # scheme change, not cohort resampling noise.
            rng = np.random.default_rng(seed)
            deltas: list[float] = []
            for _ in range(n_bootstrap):
                idx = rng.integers(0, len(y_site), len(y_site))
                if len(np.unique(y_site[idx])) < 2:
                    continue
                deltas.append(
                    float(
                        roc_auc_score(y_site[idx], p_site[idx])
                        - roc_auc_score(y_site[idx], p_random[idx])
                    )
                )
            row["random_fold_auc"] = random_auc
            row["delta_auc"] = site_auc - random_auc
            if deltas:
                row["delta_ci_low"] = float(np.percentile(deltas, 2.5))
                row["delta_ci_high"] = float(np.percentile(deltas, 97.5))
            row["n_bootstrap_valid"] = len(deltas)
        rows.append(row)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True)
    parser.add_argument(
        "--embeddings-dir",
        default="",
        help="Defaults to data/processed/<extraction_id> from the run",
    )
    parser.add_argument("--tmb", default="data/mutations/tmb.csv")
    parser.add_argument("--min-site-patients", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[1]
    run_dir, manifest = load_run_manifest(args.run_dir)
    require_current_code_state(
        manifest.get("code", {}), repo_root=repo_root, label="Run code"
    )
    validate_run(run_dir, allow_draft=True)
    cohort, cohort_id = load_cohort(repo_root / manifest["cohort_path"])
    if cohort_id != manifest["cohort_id"]:
        raise SystemExit("Run/cohort mismatch")

    tables: dict[tuple[str, str], pd.DataFrame] = {}
    extraction_ids: set[str] = set()
    for gene in GENES:
        for method in METHODS:
            frame = pd.read_csv(run_dir / "oof" / f"{gene}_{method}_oof.csv")
            tables[(gene, method)] = frame.sort_values(
                "patient_id"
            ).reset_index(drop=True)
            extraction_ids.update(frame["extraction_id"].astype(str))
    if len(extraction_ids) != 1:
        raise SystemExit("Run mixes extraction IDs")
    extraction_id = next(iter(extraction_ids))
    embeddings_dir = (
        Path(args.embeddings_dir)
        if args.embeddings_dir
        else repo_root / "data" / "processed" / extraction_id
    )

    tmb = pd.read_csv(repo_root / args.tmb)
    output_dir = run_dir / "diagnostics" / "confounds"

    outputs: dict[str, pd.DataFrame] = {
        "site_prediction": pd.DataFrame(
            site_prediction_rows(
                embeddings_dir,
                cohort,
                cohort_id,
                min_site_patients=args.min_site_patients,
                seed=args.seed,
            )
        ),
        "per_site_gene_auc": pd.DataFrame(
            per_site_auc_rows(
                tables, cohort, min_site_patients=args.min_site_patients
            )
        ),
    }
    correlations, tertiles = tmb_rows(tables, cohort, tmb)
    outputs["tmb_correlations"] = pd.DataFrame(correlations)
    outputs["tmb_tertile_auc"] = pd.DataFrame(tertiles)
    scheme_rows = site_scheme_rows(run_dir, tables, seed=args.seed)
    if scheme_rows:
        outputs["site_scheme_comparison"] = pd.DataFrame(scheme_rows)

    for name, frame in outputs.items():
        path = output_dir / f"{name}.csv"
        atomic_write_csv(path, frame)
        register_artifact(run_dir, f"diagnostic:confounds:{name}", path)
    summary = {
        "run_id": run_dir.name,
        "extraction_id": extraction_id,
        "outputs": sorted(outputs),
        "site_scheme_found": bool(scheme_rows),
    }
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

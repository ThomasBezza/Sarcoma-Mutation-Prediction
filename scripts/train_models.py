#!/usr/bin/env python3
"""Trains 15 model types across 12 reduction configs per gene, ranks by AUC,
and prints the top-k (model + reduction) combinations per gene.

Dimensionality reduction (PCA / UMAP) is performed inside each outer CV fold
to prevent data leakage: the reducer is fit on the training split only, then
used to transform both training and test splits."""

import argparse
import logging
import warnings
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import (
    AdaBoostClassifier,
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import (
    LogisticRegression,
    RidgeClassifier,
    SGDClassifier,
)
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, LinearSVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.utils.class_weight import compute_sample_weight
from umap import UMAP
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")


class _BalancedWeightMixin:
    """Automatically computes balanced sample weights during fit().

    Allows models that only accept sample_weight (not class_weight) to
    participate in class-balanced training inside Pipeline + GridSearchCV
    without requiring metadata routing.
    """

    def fit(self, X, y, sample_weight=None, **kwargs):
        sw = compute_sample_weight("balanced", y)
        return super().fit(X, y, sample_weight=sw, **kwargs)


class BalancedGradientBoosting(_BalancedWeightMixin, GradientBoostingClassifier):
    pass


class BalancedAdaBoost(_BalancedWeightMixin, AdaBoostClassifier):
    pass


class BalancedGaussianNB(_BalancedWeightMixin, GaussianNB):
    pass

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
log = logging.getLogger(__name__)

INNER_FOLDS = 3

GENES = ["NTRK3", "PIK3CA", "TP53"]

REDUCTION_CONFIGS = [
    "pca_50", "pca_64", "pca_100", "pca_128", "pca_150", "pca_200",
    "umap_50", "umap_64", "umap_100", "umap_128", "umap_150", "umap_200",
]


def parse_reduction_config(config: str) -> tuple[str, int]:
    """Parse e.g. 'pca_50' into ('pca', 50)."""
    method, dim_str = config.rsplit("_", 1)
    return method, int(dim_str)


def make_reducer(method: str, n_components: int, n_train: int, n_features: int):
    """Create a reducer instance, clamping n_components to valid bounds."""
    actual_n = min(n_components, n_train - 1, n_features)
    if method == "pca":
        return PCA(n_components=actual_n, random_state=42)
    if method == "umap":
        return UMAP(
            n_components=actual_n,
            random_state=42,
            n_neighbors=min(15, n_train - 1),
        )
    raise ValueError(f"Unknown reduction method: {method}")


def load_all_embeddings(emb_root: Path) -> dict[str, np.ndarray]:
    """Load full-dimensional embeddings from all subdirectories under emb_root.

    Three layouts are supported:
      1. emb_root holds {patient_id}.npy directly -- one slide vector per
         file, as written by embed_slides_longnet.py. Used for the 181 um
         re-extraction, where each arm (intact / shuffled_seed*) is its own
         root so two arms can never be merged by accident.
      2. subdirectories holding a consolidated all_slide_embeddings.csv
      3. subdirectories holding individual per-patient CSVs

    For layouts 2 and 3 the first occurrence wins if a patient appears in
    multiple folders.
    """
    patient_vectors: dict[str, np.ndarray] = {}

    npy_files = sorted(emb_root.glob("*.npy"))
    if npy_files:
        for f in npy_files:
            patient_vectors[f.stem] = np.load(f).astype(np.float32)
        return patient_vectors
    for subdir in sorted(emb_root.iterdir()):
        if not subdir.is_dir():
            continue
        consolidated = subdir / "all_slide_embeddings.csv"
        if consolidated.exists():
            df = pd.read_csv(consolidated)
            feat_cols = [c for c in df.columns if c.startswith("dim_")]
            for _, row in df.iterrows():
                pid = row["patient_id"]
                if pid not in patient_vectors:
                    patient_vectors[pid] = row[feat_cols].values.astype(np.float32)
        else:
            for f in sorted(subdir.glob("TCGA-*_embedding.csv")):
                pid = f.stem.replace("_embedding", "")
                if pid not in patient_vectors:
                    patient_vectors[pid] = (
                        pd.read_csv(f, header=None).values.flatten().astype(np.float32)
                    )
    return patient_vectors


def get_models_and_params():
    """Return dict of model name -> (estimator, param_grid).

    Param keys are prefixed with 'clf__' for use inside a Pipeline with
    StandardScaler. Models that lack predict_proba are wrapped with
    CalibratedClassifierCV.
    """
    return {
        "LogisticRegression": (
            LogisticRegression(max_iter=2000, class_weight="balanced"),
            {
                "clf__C": [0.01, 0.1, 1, 10],
                "clf__penalty": ["l1", "l2"],
                "clf__solver": ["saga"],
            },
        ),
        "RandomForest": (
            RandomForestClassifier(class_weight="balanced", random_state=42),
            {
                "clf__n_estimators": [100, 200],
                "clf__max_depth": [5, 10, None],
                "clf__min_samples_leaf": [1, 5],
            },
        ),
        "XGBoost": (
            XGBClassifier(
                eval_metric="logloss",
                use_label_encoder=False,
                random_state=42,
            ),
            {
                "clf__learning_rate": [0.01, 0.1],
                "clf__n_estimators": [100, 200],
                "clf__max_depth": [3, 6],
            },
        ),
        "SVC-RBF": (
            SVC(kernel="rbf", class_weight="balanced", probability=True, random_state=42),
            {
                "clf__C": [0.1, 1, 10],
                "clf__gamma": ["scale", "auto"],
            },
        ),
        "MLP": (
            MLPClassifier(max_iter=1000, early_stopping=True, random_state=42),
            {
                "clf__hidden_layer_sizes": [(64,), (128,), (64, 32)],
                "clf__alpha": [0.001, 0.01],
            },
        ),
        "KNN": (
            KNeighborsClassifier(),
            {
                "clf__n_neighbors": [3, 5, 11, 21],
                "clf__weights": ["uniform", "distance"],
            },
        ),
        "LDA": (
            LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto", priors=[0.5, 0.5]),
            {},
        ),
        "LinearSVC": (
            CalibratedClassifierCV(
                LinearSVC(class_weight="balanced", max_iter=5000, random_state=42),
                cv=3,
            ),
            {
                "clf__estimator__C": [0.01, 0.1, 1, 10],
            },
        ),
        "Ridge": (
            CalibratedClassifierCV(
                RidgeClassifier(class_weight="balanced"),
                cv=3,
            ),
            {
                "clf__estimator__alpha": [0.1, 1, 10, 100],
            },
        ),
        "SGD": (
            CalibratedClassifierCV(
                SGDClassifier(
                    loss="modified_huber",
                    class_weight="balanced",
                    max_iter=2000,
                    random_state=42,
                ),
                cv=3,
            ),
            {
                "clf__estimator__alpha": [1e-4, 1e-3, 1e-2],
                "clf__estimator__penalty": ["l2", "l1", "elasticnet"],
            },
        ),
        "GradientBoosting": (
            BalancedGradientBoosting(random_state=42),
            {
                "clf__n_estimators": [100, 200],
                "clf__learning_rate": [0.01, 0.1],
                "clf__max_depth": [3, 5],
            },
        ),
        "AdaBoost": (
            BalancedAdaBoost(random_state=42),
            {
                "clf__n_estimators": [50, 100, 200],
                "clf__learning_rate": [0.1, 0.5, 1.0],
            },
        ),
        "GaussianNB": (
            BalancedGaussianNB(),
            {
                "clf__var_smoothing": [1e-9, 1e-7, 1e-5, 1e-3],
            },
        ),
        "ExtraTrees": (
            ExtraTreesClassifier(class_weight="balanced", random_state=42),
            {
                "clf__n_estimators": [100, 200],
                "clf__max_depth": [5, 10, None],
            },
        ),
        "DecisionTree": (
            DecisionTreeClassifier(class_weight="balanced", random_state=42),
            {
                "clf__max_depth": [3, 5, 10, None],
                "clf__min_samples_leaf": [1, 5, 10],
            },
        ),
    }


def load_gene_data(
    gene: str,
    all_embeddings: dict[str, np.ndarray],
    labels_dir: Path,
) -> tuple[np.ndarray, np.ndarray, list[str]] | None:
    """Load full-dimensional embeddings and labels for a gene cohort."""
    labels_path = labels_dir / f"labels_{gene}.csv"
    if not labels_path.exists():
        return None
    labels_df = pd.read_csv(labels_path)[["patient_id", "label"]]
    matched = labels_df[labels_df["patient_id"].isin(all_embeddings)].reset_index(drop=True)
    if matched.empty:
        return None
    pids = matched["patient_id"].tolist()
    X = np.array([all_embeddings[p] for p in pids], dtype=np.float32)
    y = matched["label"].values.astype(int)
    return X, y, pids


def evaluate_model(
    model_name: str,
    estimator,
    param_grid: dict,
    X: np.ndarray,
    y: np.ndarray,
    reduction_method: str,
    reduction_dim: int,
    outer_cv: StratifiedKFold,
    inner_cv: StratifiedKFold,
) -> dict:
    """Run nested CV with per-fold dimensionality reduction.

    The reducer is fit on the outer training split only, then used to
    transform both training and test splits -- avoiding leakage from
    pre-computed whole-cohort reductions.
    """
    fold_aucs = []
    # Pooled out-of-fold predictions. Every patient is predicted exactly once,
    # by the fold in which they are held out, so the pooled score is computed
    # on the whole cohort in one go rather than averaged over folds. At 27
    # (PIK3CA) and 38 (NTRK3) positives a per-fold AUC sees only ~5-8 positives
    # and is very noisy or undefined; pooling avoids that. It also produces the
    # per-patient predictions that the paired dAUC and DeLong tests need.
    oof_prob = np.full(len(y), np.nan, dtype=np.float64)

    for train_idx, test_idx in outer_cv.split(X, y):
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]

        reducer = make_reducer(reduction_method, reduction_dim, len(X_train), X_train.shape[1])
        X_train_r = reducer.fit_transform(X_train)
        X_test_r = reducer.transform(X_test)

        pipe = Pipeline([
            ("scaler", StandardScaler()),
            ("clf", clone(estimator)),
        ])

        if model_name == "XGBoost":
            counts = Counter(y_train)
            neg, pos = counts.get(0, 0), counts.get(1, 0)
            spw = neg / pos if pos > 0 else 1.0
            pipe.set_params(clf__scale_pos_weight=spw)

        if param_grid:
            grid = GridSearchCV(
                pipe,
                param_grid,
                cv=inner_cv,
                scoring="roc_auc",
                n_jobs=-1,
                refit=True,
            )
            grid.fit(X_train_r, y_train)
            best_pipe = grid
        else:
            pipe.fit(X_train_r, y_train)
            best_pipe = pipe

        y_prob = best_pipe.predict_proba(X_test_r)[:, 1]
        oof_prob[test_idx] = y_prob
        # Per-fold AUC is kept only as a dispersion diagnostic; it is not the
        # headline number and is unreliable on the rare genes.
        fold_aucs.append(
            roc_auc_score(y_test, y_prob) if len(np.unique(y_test)) > 1 else np.nan
        )

    assert not np.isnan(oof_prob).any(), "some patients never received an OOF prediction"

    return {
        "pooled_auc": float(roc_auc_score(y, oof_prob)),
        "pooled_brier": float(brier_score_loss(y, oof_prob)),
        "mean_fold_auc": float(np.nanmean(fold_aucs)),
        "std_fold_auc": float(np.nanstd(fold_aucs)),
        "n": int(len(y)),
        "n_pos": int(y.sum()),
        "oof_prob": oof_prob.tolist(),
    }


def main():
    parser = argparse.ArgumentParser(
        description="Classical ML sweep on slide embeddings with nested stratified 5-fold CV"
    )
    parser.add_argument(
        "--embeddings-dir",
        default="data/processed/embeddings_181um_89897da9/intact",
        help=(
            "Root directory containing full-dimensional slide embeddings. "
            "Defaults to the intact LongNet vectors from the 181 um "
            "re-extraction (provenance commit 89897da9). The retired "
            "embeddings_task3_using_LongNet set is 64 um and raster-truncated "
            "-- do not point this at it."
        ),
    )
    parser.add_argument("--labels-dir", default="data/labels")
    parser.add_argument(
        "--results-dir",
        default="results/phase3_181um_89897da9",
        help="Where to write the results table and pooled OOF predictions",
    )
    parser.add_argument("--genes", default=",".join(GENES))
    parser.add_argument(
        "--reductions",
        default=",".join(REDUCTION_CONFIGS),
        help="Comma-separated reduction configs, e.g. pca_50,umap_64",
    )
    parser.add_argument("--top-k", type=int, default=6)
    args = parser.parse_args()

    embeddings_dir = Path(args.embeddings_dir)
    labels_dir = Path(args.labels_dir)
    genes = [g.strip() for g in args.genes.split(",")]
    reduction_configs = [r.strip() for r in args.reductions.split(",")]
    top_k = args.top_k

    outer_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    # Inner folds are harmonised with train_mil_matched.py so the two arms
    # share a CV protocol; differing inner folds would invalidate any
    # MIL-vs-LongNet comparison. 3 also keeps ~7 positives per inner fold
    # on the rare genes instead of ~4 at 5-fold.
    inner_cv = StratifiedKFold(n_splits=INNER_FOLDS, shuffle=True, random_state=123)
    models_and_params = get_models_and_params()

    log.info("Loading full-dimensional embeddings from %s ...", embeddings_dir)
    all_embeddings = load_all_embeddings(embeddings_dir)
    log.info("  Loaded embeddings for %d unique patients", len(all_embeddings))

    all_results = []
    oof_records = []

    for gene in genes:
        log.info("=" * 60)
        log.info("Gene: %s", gene)
        log.info("=" * 60)

        data = load_gene_data(gene, all_embeddings, labels_dir)
        if data is None:
            log.warning("  No data for %s — skipping", gene)
            continue

        X, y, pids = data
        n_pos, n_neg = int(y.sum()), len(y) - int(y.sum())
        log.info("  %d samples (%d pos, %d neg), %d full-dim features",
                 len(y), n_pos, n_neg, X.shape[1])

        for config in reduction_configs:
            method, dim = parse_reduction_config(config)

            if dim >= len(y):
                log.warning("  [%s] Skipping — need >%d samples, have %d",
                            config, dim, len(y))
                continue

            log.info("  [%s] Reducing to %d dims via %s (fit inside each fold)",
                     config, dim, method.upper())

            for model_name, (estimator, param_grid) in models_and_params.items():
                try:
                    metrics = evaluate_model(
                        model_name, estimator, param_grid,
                        X, y, method, dim, outer_cv, inner_cv,
                    )
                    oof_prob = metrics.pop("oof_prob")
                    all_results.append({
                        "gene": gene,
                        "reduction": config,
                        "model": model_name,
                        **metrics,
                    })
                    oof_records.append(pd.DataFrame({
                        "patient_id": pids,
                        "gene": gene,
                        "reduction": config,
                        "model": model_name,
                        "true_label": y,
                        "pred_prob": oof_prob,
                    }))
                    log.info("    %s: pooled AUC=%.4f  Brier=%.4f  (fold AUC %.4f +/-%.4f)",
                             model_name, metrics["pooled_auc"], metrics["pooled_brier"],
                             metrics["mean_fold_auc"], metrics["std_fold_auc"])
                except Exception as e:
                    log.error("    %s failed: %s", model_name, e)

    results_df = pd.DataFrame(all_results)

    # Outputs are written to a folder named for the extraction so runs on
    # different bags can never overwrite one another.
    out_dir = Path(args.results_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    results_df.to_csv(out_dir / "longnet_sklearn_results.csv", index=False)
    if oof_records:
        oof_all = pd.concat(oof_records, ignore_index=True)
        oof_all.to_csv(out_dir / "longnet_sklearn_oof_predictions.csv", index=False)
        log.info("Wrote %s and the pooled OOF predictions to %s",
                 "longnet_sklearn_results.csv", out_dir)

    log.info("\n" + "=" * 60)
    log.info("TOP %d (MODEL + REDUCTION) PER GENE (by pooled AUC)", top_k)
    log.info("=" * 60)
    for gene in genes:
        gene_df = results_df[results_df["gene"] == gene].dropna(subset=["pooled_auc"])
        if gene_df.empty:
            continue
        top = gene_df.nlargest(top_k, "pooled_auc")
        log.info("\n  %s:", gene)
        for rank, (_, row) in enumerate(top.iterrows(), 1):
            log.info("    #%d  %-22s  %-12s  AUC=%.4f  Brier=%.4f",
                     rank, row["model"], row["reduction"],
                     row["pooled_auc"], row["pooled_brier"])

    log.info("\nDone.")


if __name__ == "__main__":
    main()

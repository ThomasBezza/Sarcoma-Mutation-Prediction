#!/usr/bin/env python3
"""Train and evaluate ML models for mutation prediction using nested 5-fold
stratified cross-validation. For each gene and reduced embedding type, trains
Logistic Regression, Random Forest, XGBoost, SVM, and MLP with hyperparameter
tuning on the inner folds and evaluation on the held-out outer fold.
Results are printed to console; best model per gene is selected by AUC."""

import argparse
import json
import logging
import warnings
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
log = logging.getLogger(__name__)

GENES = ["NTRK3", "PIK3CA", "TP53"]
EMBEDDING_TYPES = [
    "pca_50", "pca_64", "pca_100", "pca_128", "pca_150", "pca_200",
    "umap_50", "umap_64", "umap_100", "umap_128", "umap_150", "umap_200",
]


def get_models_and_params():
    """Return dict of model name -> (estimator, param_grid).

    Param keys are prefixed with 'clf__' for use inside a Pipeline with
    StandardScaler.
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
        "SVM": (
            SVC(class_weight="balanced", probability=True, random_state=42),
            {
                "clf__C": [0.1, 1, 10],
                "clf__kernel": ["rbf", "linear"],
            },
        ),
        "MLP": (
            MLPClassifier(max_iter=1000, early_stopping=True, random_state=42),
            {
                "clf__hidden_layer_sizes": [(64,), (128,), (64, 32)],
                "clf__alpha": [0.001, 0.01],
            },
        ),
    }


def load_gene_data(
    gene: str,
    emb_type: str,
    reduced_dir: Path,
    labels_dir: Path,
) -> tuple[np.ndarray, np.ndarray, list[str]] | None:
    """Load reduced embedding features and labels for a gene + embedding type."""
    emb_path = reduced_dir / gene / emb_type / "all_slide_embeddings.csv"
    if not emb_path.exists():
        return None
    emb_df = pd.read_csv(emb_path)

    labels_path = labels_dir / f"labels_{gene}.csv"
    if not labels_path.exists():
        return None
    labels_df = pd.read_csv(labels_path)[["patient_id", "label"]]

    merged = labels_df.merge(emb_df, on="patient_id", how="inner")
    if merged.empty:
        return None

    feat_cols = [c for c in merged.columns if c.startswith("dim_")]
    X = merged[feat_cols].values.astype(np.float32)
    y = merged["label"].values.astype(int)
    pids = merged["patient_id"].tolist()

    return X, y, pids


def evaluate_model(
    model_name: str,
    estimator,
    param_grid: dict,
    X: np.ndarray,
    y: np.ndarray,
    outer_cv: StratifiedKFold,
    inner_cv: StratifiedKFold,
) -> dict:
    """Run nested CV for one model. Returns aggregated AUC metrics."""
    fold_aucs = []

    for train_idx, test_idx in outer_cv.split(X, y):
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]

        pipe = Pipeline([
            ("scaler", StandardScaler()),
            ("clf", estimator),
        ])

        if model_name == "XGBoost":
            neg, pos = Counter(y_train)[0], Counter(y_train)[1]
            spw = neg / pos if pos > 0 else 1.0
            pipe.set_params(clf__scale_pos_weight=spw)

        grid = GridSearchCV(
            pipe,
            param_grid,
            cv=inner_cv,
            scoring="roc_auc",
            n_jobs=-1,
            refit=True,
        )
        grid.fit(X_train, y_train)

        y_prob = grid.predict_proba(X_test)[:, 1]
        fold_aucs.append(roc_auc_score(y_test, y_prob))

    return {
        "mean_auc": np.mean(fold_aucs),
        "std_auc": np.std(fold_aucs),
    }


def main():
    parser = argparse.ArgumentParser(
        description="Train ML models with nested stratified 5-fold CV"
    )
    parser.add_argument(
        "--reduced-dir",
        default="data/processed/reduced_embeddings",
    )
    parser.add_argument("--labels-dir", default="data/labels")
    parser.add_argument("--genes", default=",".join(GENES))
    parser.add_argument("--embeddings", default=",".join(EMBEDDING_TYPES))
    args = parser.parse_args()

    reduced_dir = Path(args.reduced_dir)
    labels_dir = Path(args.labels_dir)
    genes = [g.strip() for g in args.genes.split(",")]
    emb_types = [e.strip() for e in args.embeddings.split(",")]

    outer_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    inner_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    models_and_params = get_models_and_params()

    all_results = []

    for gene in genes:
        log.info("=" * 60)
        log.info("Gene: %s", gene)
        log.info("=" * 60)

        for emb_type in emb_types:
            data = load_gene_data(gene, emb_type, reduced_dir, labels_dir)
            if data is None:
                log.warning("  %s / %s: no data — skipping", gene, emb_type)
                continue

            X, y, pids = data
            n_pos = int(y.sum())
            n_neg = len(y) - n_pos
            log.info("  %s / %s: %d samples (%d pos, %d neg), %d features",
                     gene, emb_type, len(y), n_pos, n_neg, X.shape[1])

            for model_name, (estimator, param_grid) in models_and_params.items():
                try:
                    est_clone = clone(estimator)
                    metrics = evaluate_model(
                        model_name, est_clone, param_grid,
                        X, y, outer_cv, inner_cv,
                    )
                    all_results.append({
                        "gene": gene,
                        "embedding": emb_type,
                        "model": model_name,
                        **metrics,
                    })
                    log.info("    %s: AUC=%.4f (+/-%.4f)",
                             model_name, metrics["mean_auc"], metrics["std_auc"])
                except Exception as e:
                    log.error("    %s failed: %s", model_name, e)

    log.info("\n" + "=" * 60)
    log.info("BEST MODEL PER GENE (by mean AUC)")
    log.info("=" * 60)
    results_df = pd.DataFrame(all_results)
    for gene in genes:
        gene_df = results_df[results_df["gene"] == gene].dropna(subset=["mean_auc"])
        if gene_df.empty:
            continue
        best = gene_df.loc[gene_df["mean_auc"].idxmax()]
        log.info(
            "  %s: %s on %s — AUC=%.4f (+/-%.4f)",
            gene,
            best["model"],
            best["embedding"],
            best["mean_auc"],
            best["std_auc"],
        )

    log.info("\nDone.")


if __name__ == "__main__":
    main()

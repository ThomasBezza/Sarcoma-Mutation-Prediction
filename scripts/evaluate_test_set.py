#!/usr/bin/env python3
"""Step 7: ROC-AUC with 95% bootstrap CI via out-of-fold predictions.

For each gene:
  1. Sweep all (model × reduction) combos using nested stratified 5-fold CV.
  2. Collect out-of-fold predicted probabilities for every combo.
  3. Pick the best combo by pooled AUC across all held-out samples.
  4. Bootstrap (resample patients with replacement, n=1000) to get 95% CI.
  5. Save per-gene summary to results/tables/bootstrap_ci_<timestamp>.csv.

Dimensionality reduction is fit on the outer training fold only (no leakage).
"""

import argparse
import logging
import warnings
from collections import Counter
from datetime import datetime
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
from sklearn.linear_model import LogisticRegression, RidgeClassifier, SGDClassifier
from sklearn.metrics import roc_auc_score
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

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)

GENES = ["NTRK3", "PIK3CA", "TP53"]
REDUCTION_CONFIGS = [
    "pca_50", "pca_64", "pca_100", "pca_128", "pca_150", "pca_200",
    "umap_50", "umap_64", "umap_100", "umap_128", "umap_150", "umap_200",
]


class _BalancedWeightMixin:
    def fit(self, X, y, sample_weight=None, **kwargs):
        sw = compute_sample_weight("balanced", y)
        return super().fit(X, y, sample_weight=sw, **kwargs)

class BalancedGradientBoosting(_BalancedWeightMixin, GradientBoostingClassifier): pass
class BalancedAdaBoost(_BalancedWeightMixin, AdaBoostClassifier): pass
class BalancedGaussianNB(_BalancedWeightMixin, GaussianNB): pass


def parse_reduction_config(config: str) -> tuple[str, int]:
    method, dim_str = config.rsplit("_", 1)
    return method, int(dim_str)


def make_reducer(method: str, n_components: int, n_train: int, n_features: int):
    actual_n = min(n_components, n_train - 1, n_features)
    if method == "pca":
        return PCA(n_components=actual_n, random_state=42)
    if method == "umap":
        return UMAP(n_components=actual_n, random_state=42, n_neighbors=min(15, n_train - 1))
    raise ValueError(f"Unknown method: {method}")


def load_all_embeddings(emb_root: Path) -> dict[str, np.ndarray]:
    patient_vectors: dict[str, np.ndarray] = {}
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


def load_gene_data(
    gene: str,
    all_embeddings: dict[str, np.ndarray],
    labels_dir: Path,
    tile_embeds_dir: Path | None = None,
) -> tuple[np.ndarray, np.ndarray, list[str]] | None:
    labels_path = labels_dir / f"labels_{gene}.csv"
    if not labels_path.exists():
        return None
    labels_df = pd.read_csv(labels_path)[["patient_id", "label"]]
    matched = labels_df[labels_df["patient_id"].isin(all_embeddings)].reset_index(drop=True)
    if tile_embeds_dir is not None:
        # Restrict to the same cohort the MIL baselines use (patients with a
        # tile-embedding file), so the DeLong pairing is patient-for-patient.
        has_tiles = matched["patient_id"].apply(
            lambda p: (tile_embeds_dir / f"{p}_tile_embeds.pt").exists()
        )
        matched = matched[has_tiles].reset_index(drop=True)
    if matched.empty:
        return None
    pids = matched["patient_id"].tolist()
    X = np.array([all_embeddings[p] for p in pids], dtype=np.float32)
    y = matched["label"].values.astype(int)
    return X, y, pids


def get_models_and_params() -> dict:
    return {
        "LogisticRegression": (
            LogisticRegression(max_iter=2000, class_weight="balanced"),
            {"clf__C": [0.01, 0.1, 1, 10], "clf__penalty": ["l1", "l2"], "clf__solver": ["saga"]},
        ),
        "RandomForest": (
            RandomForestClassifier(class_weight="balanced", random_state=42),
            {"clf__n_estimators": [100, 200], "clf__max_depth": [5, 10, None], "clf__min_samples_leaf": [1, 5]},
        ),
        "XGBoost": (
            XGBClassifier(eval_metric="logloss", use_label_encoder=False, random_state=42),
            {"clf__learning_rate": [0.01, 0.1], "clf__n_estimators": [100, 200], "clf__max_depth": [3, 6]},
        ),
        "SVC-RBF": (
            SVC(kernel="rbf", class_weight="balanced", probability=True, random_state=42),
            {"clf__C": [0.1, 1, 10], "clf__gamma": ["scale", "auto"]},
        ),
        "MLP": (
            MLPClassifier(max_iter=1000, early_stopping=True, random_state=42),
            {"clf__hidden_layer_sizes": [(64,), (128,), (64, 32)], "clf__alpha": [0.001, 0.01]},
        ),
        "KNN": (
            KNeighborsClassifier(),
            {"clf__n_neighbors": [3, 5, 11, 21], "clf__weights": ["uniform", "distance"]},
        ),
        "LDA": (
            LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto", priors=[0.5, 0.5]),
            {},
        ),
        "LinearSVC": (
            CalibratedClassifierCV(LinearSVC(class_weight="balanced", max_iter=5000, random_state=42), cv=3),
            {"clf__estimator__C": [0.01, 0.1, 1, 10]},
        ),
        "Ridge": (
            CalibratedClassifierCV(RidgeClassifier(class_weight="balanced"), cv=3),
            {"clf__estimator__alpha": [0.1, 1, 10, 100]},
        ),
        "SGD": (
            CalibratedClassifierCV(
                SGDClassifier(loss="modified_huber", class_weight="balanced", max_iter=2000, random_state=42), cv=3
            ),
            {"clf__estimator__alpha": [1e-4, 1e-3, 1e-2], "clf__estimator__penalty": ["l2", "l1", "elasticnet"]},
        ),
        "GradientBoosting": (
            BalancedGradientBoosting(random_state=42),
            {"clf__n_estimators": [100, 200], "clf__learning_rate": [0.01, 0.1], "clf__max_depth": [3, 5]},
        ),
        "AdaBoost": (
            BalancedAdaBoost(random_state=42),
            {"clf__n_estimators": [50, 100, 200], "clf__learning_rate": [0.1, 0.5, 1.0]},
        ),
        "GaussianNB": (
            BalancedGaussianNB(),
            {"clf__var_smoothing": [1e-9, 1e-7, 1e-5, 1e-3]},
        ),
        "ExtraTrees": (
            ExtraTreesClassifier(class_weight="balanced", random_state=42),
            {"clf__n_estimators": [100, 200], "clf__max_depth": [5, 10, None]},
        ),
        "DecisionTree": (
            DecisionTreeClassifier(class_weight="balanced", random_state=42),
            {"clf__max_depth": [3, 5, 10, None], "clf__min_samples_leaf": [1, 5, 10]},
        ),
    }


def collect_oof_predictions(
    model_name: str,
    estimator,
    param_grid: dict,
    X: np.ndarray,
    y: np.ndarray,
    reduction_method: str,
    reduction_dim: int,
    outer_cv: StratifiedKFold,
    inner_cv: StratifiedKFold,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Return per-sample out-of-fold (y_true, y_prob) aligned to X order."""
    oof_true = np.full(len(y), np.nan)
    oof_prob = np.full(len(y), np.nan)

    try:
        for train_idx, test_idx in outer_cv.split(X, y):
            X_train, X_test = X[train_idx], X[test_idx]
            y_train, y_test = y[train_idx], y[test_idx]

            reducer = make_reducer(reduction_method, reduction_dim, len(X_train), X_train.shape[1])
            X_train_r = reducer.fit_transform(X_train)
            X_test_r = reducer.transform(X_test)

            pipe = Pipeline([("scaler", StandardScaler()), ("clf", clone(estimator))])

            if model_name == "XGBoost":
                counts = Counter(y_train)
                neg, pos = counts.get(0, 0), counts.get(1, 0)
                pipe.set_params(clf__scale_pos_weight=neg / pos if pos > 0 else 1.0)

            if param_grid:
                grid = GridSearchCV(pipe, param_grid, cv=inner_cv, scoring="roc_auc", n_jobs=-1, refit=True)
                grid.fit(X_train_r, y_train)
                best = grid
            else:
                pipe.fit(X_train_r, y_train)
                best = pipe

            oof_prob[test_idx] = best.predict_proba(X_test_r)[:, 1]
            oof_true[test_idx] = y_test

    except Exception as e:
        log.warning("  %s / %s_%d failed: %s", model_name, reduction_method, reduction_dim, e)
        return None

    return oof_true, oof_prob


def bootstrap_auc(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bootstrap: int = 1000,
    seed: int = 0,
) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    n = len(y_true)
    boot_aucs = []
    for _ in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        yt, yp = y_true[idx], y_prob[idx]
        if len(np.unique(yt)) < 2:
            continue
        boot_aucs.append(roc_auc_score(yt, yp))
    boot_aucs = np.array(boot_aucs)
    auc = roc_auc_score(y_true, y_prob)
    return auc, float(np.percentile(boot_aucs, 2.5)), float(np.percentile(boot_aucs, 97.5))


def main():
    parser = argparse.ArgumentParser(
        description="Step 7: ROC-AUC + 95% bootstrap CI via out-of-fold predictions"
    )
    parser.add_argument("--embeddings-dir", default="data/processed/embeddings_task3_using_LongNet")
    parser.add_argument("--labels-dir", default="data/labels")
    parser.add_argument("--genes", default=",".join(GENES))
    parser.add_argument(
        "--reductions",
        default=",".join(REDUCTION_CONFIGS),
        help="Comma-separated reduction configs to sweep",
    )
    parser.add_argument("--n-bootstrap", type=int, default=1000)
    parser.add_argument(
        "--output-dir", default="results/tables",
        help="Directory to save the bootstrap CI CSV",
    )
    parser.add_argument(
        "--dump-oof", action="store_true",
        help="Save per-patient OOF predictions for the best combo (for DeLong)",
    )
    parser.add_argument("--oof-dir", default="results/oof_predictions",
                        help="Directory for per-patient OOF prediction CSVs")
    parser.add_argument(
        "--restrict-to-tile-embeds", default=None,
        help="Tile-embedding dir; restrict cohort to patients with tile embeddings "
             "(matches the MIL baseline cohort for a fair comparison)",
    )
    args = parser.parse_args()

    embeddings_dir = Path(args.embeddings_dir)
    labels_dir = Path(args.labels_dir)
    genes = [g.strip() for g in args.genes.split(",")]
    reduction_configs = [r.strip() for r in args.reductions.split(",")]
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    tile_embeds_dir = Path(args.restrict_to_tile_embeds) if args.restrict_to_tile_embeds else None
    oof_dir = Path(args.oof_dir)

    outer_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    inner_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=123)
    models_and_params = get_models_and_params()

    log.info("Loading embeddings from %s ...", embeddings_dir)
    all_embeddings = load_all_embeddings(embeddings_dir)
    log.info("  Loaded %d unique patients", len(all_embeddings))

    summary_rows = []

    for gene in genes:
        log.info("=" * 60)
        log.info("Gene: %s", gene)
        log.info("=" * 60)

        data = load_gene_data(gene, all_embeddings, labels_dir, tile_embeds_dir)
        if data is None:
            log.warning("  No data for %s — skipping", gene)
            continue
        X, y, pids = data
        n_pos, n_neg = int(y.sum()), len(y) - int(y.sum())
        log.info("  %d samples (%d pos, %d neg), %d raw features", len(y), n_pos, n_neg, X.shape[1])

        best_auc = -1.0
        best_key = None
        best_oof = None

        for config in reduction_configs:
            method, dim = parse_reduction_config(config)
            if dim >= len(y):
                continue

            log.info("  [%s] sweeping ...", config)
            for model_name, (estimator, param_grid) in models_and_params.items():
                result = collect_oof_predictions(
                    model_name, estimator, param_grid,
                    X, y, method, dim, outer_cv, inner_cv,
                )
                if result is None:
                    continue
                y_true_oof, y_prob_oof = result
                try:
                    auc = roc_auc_score(y_true_oof, y_prob_oof)
                except Exception:
                    continue

                log.info("    %-22s AUC=%.4f", model_name, auc)

                if auc > best_auc:
                    best_auc = auc
                    best_key = (model_name, config)
                    best_oof = (y_true_oof, y_prob_oof)

        if best_oof is None:
            log.warning("  No valid results for %s", gene)
            continue

        best_model, best_config = best_key
        y_true_oof, y_prob_oof = best_oof

        if args.dump_oof:
            oof_dir.mkdir(parents=True, exist_ok=True)
            oof_path = oof_dir / f"{gene}_LongNet_oof.csv"
            pd.DataFrame({
                "patient_id": pids,
                "true_label": y_true_oof.astype(int),
                "pred_prob": y_prob_oof,
            }).to_csv(oof_path, index=False)
            log.info("  Saved per-patient OOF to %s", oof_path)

        log.info("")
        log.info("  Best: %s + %s (pooled OOF AUC=%.4f)", best_model, best_config, best_auc)
        log.info("  Running %d bootstrap resamples ...", args.n_bootstrap)

        auc, ci_low, ci_high = bootstrap_auc(y_true_oof, y_prob_oof, args.n_bootstrap)

        log.info("  AUC = %.4f  (95%% CI: %.4f – %.4f)", auc, ci_low, ci_high)

        summary_rows.append({
            "gene": gene,
            "model": best_model,
            "reduction": best_config,
            "n_samples": len(y),
            "n_pos": n_pos,
            "n_neg": n_neg,
            "auc": round(auc, 4),
            "ci_lower": round(ci_low, 4),
            "ci_upper": round(ci_high, 4),
        })

    if not summary_rows:
        log.warning("No results to save.")
        return

    results_df = pd.DataFrame(summary_rows)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_path = output_dir / f"bootstrap_ci_{timestamp}.csv"
    results_df.to_csv(out_path, index=False)

    log.info("")
    log.info("=" * 60)
    log.info("BOOTSTRAP CI SUMMARY")
    log.info("=" * 60)
    for _, row in results_df.iterrows():
        log.info(
            "  %-8s  %-22s  %-12s  AUC=%.4f  (95%% CI: %.4f – %.4f)  n=%d (%d+/%d-)",
            row["gene"], row["model"], row["reduction"],
            row["auc"], row["ci_lower"], row["ci_upper"],
            row["n_samples"], row["n_pos"], row["n_neg"],
        )
    log.info("")
    log.info("Saved to %s", out_path)


if __name__ == "__main__":
    main()

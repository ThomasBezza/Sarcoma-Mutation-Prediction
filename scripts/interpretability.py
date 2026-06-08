#!/usr/bin/env python3
"""Interpretability analysis for the mutation prediction pipeline.

Three analysis modes:

  slide   – Works offline with pre-computed slide embeddings (no GPU needed).
            Produces SHAP feature-importance, slide-level nearest-neighbour
            retrieval, and embedding visualisation (t-SNE / UMAP).

  tile    – Requires GPU + WSI files.  Re-extracts tile embeddings for a
            set of example slides, scores each tile via leave-one-out
            perturbation of the slide embedding, and produces spatial
            heatmaps of tile importance.

  attention – Requires GPU + WSI files.  Hooks into LongNet's
              CrossAttention modules to capture attention weights,
              then maps them back to tile coordinates for heatmap
              visualisation.

"""

import argparse
import logging
import warnings
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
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
from sklearn.manifold import TSNE
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier, NearestNeighbors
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
BEST_COMBOS = {
    "NTRK3": ("Ridge", "umap_100"),
    "PIK3CA": ("SGD", "pca_64"),
    "TP53": ("LDA", "pca_50"),
}


# ---------------------------------------------------------------------------
# Shared helpers (mirrored from evaluate_test_set.py)
# ---------------------------------------------------------------------------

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
        return UMAP(n_components=actual_n, random_state=42,
                     n_neighbors=min(15, n_train - 1))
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


def load_gene_data(gene, all_embeddings, labels_dir):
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


def get_models_and_params():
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
                SGDClassifier(loss="modified_huber", class_weight="balanced", max_iter=2000, random_state=42), cv=3),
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


def train_best_model(gene, X, y, model_name, reduction_config):
    """Train the best model on all data and return (trained_pipe, reducer)."""
    method, dim = parse_reduction_config(reduction_config)
    reducer = make_reducer(method, dim, len(X), X.shape[1])
    X_r = reducer.fit_transform(X)

    models = get_models_and_params()
    estimator, param_grid = models[model_name]

    pipe = Pipeline([("scaler", StandardScaler()), ("clf", clone(estimator))])
    if model_name == "XGBoost":
        counts = Counter(y)
        neg, pos = counts.get(0, 0), counts.get(1, 0)
        pipe.set_params(clf__scale_pos_weight=neg / pos if pos > 0 else 1.0)

    inner_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=123)
    if param_grid:
        grid = GridSearchCV(pipe, param_grid, cv=inner_cv, scoring="roc_auc",
                            n_jobs=-1, refit=True)
        grid.fit(X_r, y)
        return grid, reducer
    else:
        pipe.fit(X_r, y)
        return pipe, reducer


def cv_permutation_importance(gene, X, y, model_name, reduction_config,
                             n_repeats=5, seed=42):
    """Permutation importance of raw embedding dimensions inside nested CV.

    Importance is measured on the *raw* 768-d embedding features (which are
    aligned across folds, unlike per-fold PCA/UMAP axes).  For each outer
    fold the reducer is fit on the training split only and the best model is
    refit; baseline performance is the pooled out-of-fold (OOF) AUC.  Each
    raw feature is then permuted within every held-out test fold, propagated
    through that fold's fitted reducer + model, and the drop in pooled OOF
    AUC is recorded.  This keeps the baseline honest (it equals the reported
    cross-validated AUC) rather than an optimistic in-sample fit.

    Returns (importances [n_raw_features], baseline_oof_auc).
    """
    method, dim = parse_reduction_config(reduction_config)
    estimator, param_grid = get_models_and_params()[model_name]

    outer_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    inner_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=123)

    # Fit one reducer + model per fold, remembering test indices.
    folds = []
    for train_idx, test_idx in outer_cv.split(X, y):
        reducer = make_reducer(method, dim, len(train_idx), X.shape[1])
        X_train_r = reducer.fit_transform(X[train_idx])

        pipe = Pipeline([("scaler", StandardScaler()), ("clf", clone(estimator))])
        if model_name == "XGBoost":
            counts = Counter(y[train_idx])
            neg, pos = counts.get(0, 0), counts.get(1, 0)
            pipe.set_params(clf__scale_pos_weight=neg / pos if pos > 0 else 1.0)

        if param_grid:
            fitted = GridSearchCV(pipe, param_grid, cv=inner_cv, scoring="roc_auc",
                                  n_jobs=-1, refit=True)
            fitted.fit(X_train_r, y[train_idx])
        else:
            pipe.fit(X_train_r, y[train_idx])
            fitted = pipe

        folds.append((reducer, fitted, test_idx))

    def pooled_oof_auc(feature_to_permute=None, rng=None):
        y_true, y_prob = [], []
        for reducer, fitted, test_idx in folds:
            X_test = X[test_idx].copy()
            if feature_to_permute is not None:
                X_test[:, feature_to_permute] = rng.permutation(X_test[:, feature_to_permute])
            X_test_r = reducer.transform(X_test)
            y_prob.extend(fitted.predict_proba(X_test_r)[:, 1].tolist())
            y_true.extend(y[test_idx].tolist())
        try:
            return roc_auc_score(y_true, y_prob)
        except ValueError:
            return 0.5

    baseline_auc = pooled_oof_auc()

    n_features = X.shape[1]
    importances = np.zeros(n_features)
    rng = np.random.default_rng(seed)
    for f_idx in range(n_features):
        drops = [baseline_auc - pooled_oof_auc(f_idx, rng) for _ in range(n_repeats)]
        importances[f_idx] = float(np.mean(drops))

    return importances, baseline_auc


# ===================================================================
# MODE 1: SLIDE-LEVEL ANALYSIS (no GPU required)
# ===================================================================

def run_slide_analysis(args):
    """SHAP-like feature importance, NN retrieval, embedding visualisation."""
    embeddings_dir = Path(args.embeddings_dir)
    labels_dir = Path(args.labels_dir)
    output_dir = Path(args.output_dir) / "slide_analysis"
    output_dir.mkdir(parents=True, exist_ok=True)

    all_embeddings = load_all_embeddings(embeddings_dir)
    log.info("Loaded %d patient embeddings", len(all_embeddings))

    for gene in GENES:
        data = load_gene_data(gene, all_embeddings, labels_dir)
        if data is None:
            continue
        X, y, pids = data
        n_pos, n_neg = int(y.sum()), len(y) - int(y.sum())
        log.info("Gene %s: %d samples (%d+ / %d-)", gene, len(y), n_pos, n_neg)

        model_name, reduction_config = BEST_COMBOS[gene]
        trained_pipe, reducer = train_best_model(gene, X, y, model_name, reduction_config)
        X_r = reducer.transform(X)

        # --- 1. Cross-validated permutation importance on raw embedding dims ---
        log.info("  Computing cross-validated permutation feature importance ...")
        importances, base_auc = cv_permutation_importance(
            gene, X, y, model_name, reduction_config
        )
        log.info("    Baseline pooled OOF AUC = %.4f", base_auc)

        n_features = len(importances)
        top_k = min(20, n_features)
        top_idx = np.argsort(importances)[::-1][:top_k]

        fig, ax = plt.subplots(figsize=(10, 6))
        ax.barh(range(top_k), importances[top_idx][::-1], color="steelblue")
        ax.set_yticks(range(top_k))
        ax.set_yticklabels([f"embedding dim {idx}" for idx in top_idx[::-1]])
        ax.set_xlabel("Drop in pooled out-of-fold AUC when permuted")
        ax.set_title(f"{gene} — Top {top_k} Embedding-Dimension Importances\n"
                     f"({model_name} + {reduction_config}, OOF AUC={base_auc:.4f})")
        plt.tight_layout()
        fig.savefig(output_dir / f"{gene}_feature_importance.png", dpi=150)
        plt.close(fig)
        log.info("    Saved feature importance plot")

        # Persist the importance scores for all raw dimensions.
        pd.DataFrame({
            "embedding_dim": np.arange(n_features),
            "auc_drop": importances,
        }).to_csv(output_dir / f"{gene}_feature_importance.csv", index=False)

        # --- 2. Nearest-neighbour retrieval ---
        log.info("  Computing nearest-neighbour retrieval ...")
        scaler = StandardScaler().fit(X_r)
        X_scaled = scaler.transform(X_r)

        nn_model = NearestNeighbors(n_neighbors=min(6, len(X_scaled)), metric="cosine")
        nn_model.fit(X_scaled)

        nn_rows = []
        for i in range(len(pids)):
            dists, idxs = nn_model.kneighbors(X_scaled[i:i+1])
            for rank, (d, j) in enumerate(zip(dists[0], idxs[0])):
                if j == i:
                    continue
                nn_rows.append({
                    "query_patient": pids[i],
                    "query_label": int(y[i]),
                    "neighbour_patient": pids[j],
                    "neighbour_label": int(y[j]),
                    "cosine_distance": round(float(d), 4),
                    "rank": rank,
                })
        nn_df = pd.DataFrame(nn_rows)
        nn_df.to_csv(output_dir / f"{gene}_nearest_neighbours.csv", index=False)
        log.info("    Saved nearest-neighbour table (%d rows)", len(nn_df))

        # concordance: how often does the nearest neighbour share the label?
        top1 = nn_df[nn_df["rank"] == 1]
        concordance = (top1["query_label"] == top1["neighbour_label"]).mean()
        log.info("    Top-1 NN label concordance: %.1f%%", concordance * 100)

        # --- 3. Embedding visualisation (t-SNE) ---
        log.info("  Generating t-SNE embedding visualisation ...")
        perplexity = min(30, len(X_r) - 1)
        tsne = TSNE(n_components=2, random_state=42, perplexity=perplexity)
        X_2d = tsne.fit_transform(X_scaled)

        fig, ax = plt.subplots(figsize=(8, 8))
        colors = ["#2196F3" if label == 0 else "#F44336" for label in y]
        ax.scatter(X_2d[:, 0], X_2d[:, 1], c=colors, alpha=0.7, s=40, edgecolors="white", linewidths=0.5)
        legend_handles = [
            mpatches.Patch(color="#2196F3", label=f"WT (n={n_neg})"),
            mpatches.Patch(color="#F44336", label=f"Mutant (n={n_pos})"),
        ]
        ax.legend(handles=legend_handles, fontsize=12)
        ax.set_title(f"{gene} — t-SNE of {reduction_config.upper()} Embeddings", fontsize=14)
        ax.set_xlabel("t-SNE 1")
        ax.set_ylabel("t-SNE 2")
        plt.tight_layout()
        fig.savefig(output_dir / f"{gene}_tsne.png", dpi=150)
        plt.close(fig)
        log.info("    Saved t-SNE plot")

    log.info("Slide analysis complete. Results in %s", output_dir)


# ===================================================================
# MODE 2: TILE-LEVEL SALIENCY (requires GPU + WSIs)
# ===================================================================

def run_tile_analysis(args):
    """Leave-one-out tile perturbation to score per-tile importance."""
    import torch
    import os

    assert "HF_TOKEN" in os.environ, "Set HF_TOKEN for GigaPath model access"

    from gigapath.pipeline import (
        load_tile_slide_encoder,
        run_inference_with_tile_encoder,
        run_inference_with_slide_encoder,
        tile_one_slide,
    )

    embeddings_dir = Path(args.embeddings_dir)
    labels_dir = Path(args.labels_dir)
    wsi_dir = Path(args.wsi_dir)
    output_dir = Path(args.output_dir) / "tile_saliency"
    output_dir.mkdir(parents=True, exist_ok=True)

    all_embeddings = load_all_embeddings(embeddings_dir)

    log.info("Loading GigaPath tile + slide encoders ...")
    tile_encoder, slide_encoder = load_tile_slide_encoder(global_pool=True)

    manifest = pd.read_csv(wsi_dir / "manifest.csv", sep=None, engine="python")

    patients = args.patients
    if not patients:
        log.error("--patients required for tile mode")
        return

    for gene in GENES:
        data = load_gene_data(gene, all_embeddings, labels_dir)
        if data is None:
            continue
        X, y, pids = data

        model_name, reduction_config = BEST_COMBOS[gene]
        trained_pipe, reducer = train_best_model(gene, X, y, model_name, reduction_config)

        for patient_id in patients:
            if patient_id not in pids:
                continue

            patient_idx = pids.index(patient_id)
            label = int(y[patient_idx])

            row = manifest[manifest["patient_id"] == patient_id]
            if row.empty:
                log.warning("  %s not found in manifest", patient_id)
                continue

            row = row.iloc[0]
            slide_path = str(wsi_dir / row["id"] / row["filename"])

            log.info("Processing %s (gene=%s, label=%d) ...", patient_id, gene, label)

            # Tile the slide
            tile_dir = Path(args.tile_dir) / patient_id
            tile_dir.mkdir(parents=True, exist_ok=True)

            existing_tiles = list((tile_dir / "output" / row["filename"]).glob("*.png")) \
                if (tile_dir / "output" / row["filename"]).exists() else []

            if existing_tiles:
                image_paths = sorted(str(p) for p in existing_tiles)
                log.info("  Using %d existing tiles", len(image_paths))
            else:
                from scripts.extract_gigapath_embeddings import find_level_for_mpp
                level = find_level_for_mpp(slide_path)
                tile_one_slide(slide_path, save_dir=str(tile_dir), level=level, tile_size=256)
                tile_output = tile_dir / "output" / row["filename"]
                image_paths = sorted(str(p) for p in tile_output.glob("*.png"))
                log.info("  Tiled into %d patches", len(image_paths))

            max_tiles = args.max_tiles or 2048
            if len(image_paths) > max_tiles:
                image_paths = image_paths[:max_tiles]

            # Extract tile embeddings
            log.info("  Extracting tile embeddings ...")
            with torch.no_grad():
                tile_out = run_inference_with_tile_encoder(
                    image_paths, tile_encoder, batch_size=args.batch_size
                )
            tile_embeds = tile_out["tile_embeds"]
            coords = tile_out["coords"]
            n_tiles = tile_embeds.shape[1]
            log.info("  Got %d tile embeddings", n_tiles)

            # Full slide embedding -> prediction
            with torch.no_grad():
                full_out = run_inference_with_slide_encoder(
                    slide_encoder_model=slide_encoder,
                    tile_embeds=tile_embeds,
                    coords=coords,
                )
            full_emb = full_out["last_layer_embed"].squeeze(0).cpu().numpy()
            full_emb_r = reducer.transform(full_emb.reshape(1, -1))
            full_prob = trained_pipe.predict_proba(full_emb_r)[0, 1]
            log.info("  Full slide P(mutant) = %.4f", full_prob)

            # Leave-one-out: drop each tile and measure prediction change
            log.info("  Running leave-one-out tile perturbation (%d tiles) ...", n_tiles)
            tile_importances = np.zeros(n_tiles)

            for t in range(n_tiles):
                mask = torch.ones(n_tiles, dtype=torch.bool)
                mask[t] = False

                tile_embeds_masked = tile_embeds[:, mask, :]
                coords_masked = coords[:, mask, :]

                with torch.no_grad():
                    loo_out = run_inference_with_slide_encoder(
                        slide_encoder_model=slide_encoder,
                        tile_embeds=tile_embeds_masked,
                        coords=coords_masked,
                    )
                loo_emb = loo_out["last_layer_embed"].squeeze(0).cpu().numpy()
                loo_emb_r = reducer.transform(loo_emb.reshape(1, -1))
                loo_prob = trained_pipe.predict_proba(loo_emb_r)[0, 1]

                tile_importances[t] = full_prob - loo_prob

                if (t + 1) % 100 == 0:
                    log.info("    %d/%d tiles done", t + 1, n_tiles)

            # Save tile importances
            coords_np = coords.squeeze(0).cpu().numpy()
            tile_df = pd.DataFrame({
                "tile_idx": range(n_tiles),
                "x": coords_np[:, 0],
                "y": coords_np[:, 1],
                "importance": tile_importances,
                "tile_path": [image_paths[i] if i < len(image_paths) else "" for i in range(n_tiles)],
            })
            tile_df.to_csv(output_dir / f"{patient_id}_{gene}_tile_importance.csv", index=False)

            # Generate spatial heatmap
            _plot_tile_heatmap(
                coords_np, tile_importances, patient_id, gene, label, full_prob,
                output_dir / f"{patient_id}_{gene}_heatmap.png"
            )

            # Save top/bottom tiles
            _save_extreme_tiles(
                tile_df, patient_id, gene, output_dir, top_n=10
            )

    log.info("Tile analysis complete. Results in %s", output_dir)


# ===================================================================
# MODE 3: ATTENTION EXTRACTION (requires GPU + WSIs)
# ===================================================================

def run_attention_analysis(args):
    """Hook into LongNet CrossAttention to capture attention weights."""
    import torch
    import os

    assert "HF_TOKEN" in os.environ, "Set HF_TOKEN for GigaPath model access"

    from gigapath.pipeline import (
        load_tile_slide_encoder,
        run_inference_with_tile_encoder,
        run_inference_with_slide_encoder,
        tile_one_slide,
    )

    wsi_dir = Path(args.wsi_dir)
    output_dir = Path(args.output_dir) / "attention_maps"
    output_dir.mkdir(parents=True, exist_ok=True)

    log.info("Loading GigaPath tile + slide encoders ...")
    tile_encoder, slide_encoder = load_tile_slide_encoder(global_pool=True)

    manifest = pd.read_csv(wsi_dir / "manifest.csv", sep=None, engine="python")

    patients = args.patients
    if not patients:
        log.error("--patients required for attention mode")
        return

    # Register hooks on CrossAttention modules to capture attention weights
    captured_attentions = {}

    def make_hook(name):
        def hook_fn(module, input, output):
            _, attn_weights = output
            captured_attentions[name] = attn_weights.detach().cpu()
        return hook_fn

    hooks = []
    for name, module in slide_encoder.named_modules():
        if hasattr(module, 'attn') and isinstance(module, torch.nn.Module):
            if 'cross_attn' in name:
                h = module.register_forward_hook(make_hook(name))
                hooks.append(h)
                log.info("  Registered attention hook on: %s", name)

    # If no CrossAttention hooks found, try hooking nn.MultiheadAttention directly
    if not hooks:
        for name, module in slide_encoder.named_modules():
            if isinstance(module, torch.nn.MultiheadAttention):
                h = module.register_forward_hook(make_hook(name))
                hooks.append(h)
                log.info("  Registered attention hook on: %s", name)

    if not hooks:
        log.warning("  No attention modules found to hook — will use embedding-norm proxy")

    for patient_id in patients:
        row = manifest[manifest["patient_id"] == patient_id]
        if row.empty:
            log.warning("  %s not found in manifest — skipping", patient_id)
            continue
        row = row.iloc[0]
        slide_path = str(wsi_dir / row["id"] / row["filename"])

        log.info("Processing %s ...", patient_id)

        tile_dir = Path(args.tile_dir) / patient_id
        tile_dir.mkdir(parents=True, exist_ok=True)

        existing_tiles = list((tile_dir / "output" / row["filename"]).glob("*.png")) \
            if (tile_dir / "output" / row["filename"]).exists() else []

        if existing_tiles:
            image_paths = sorted(str(p) for p in existing_tiles)
        else:
            from scripts.extract_gigapath_embeddings import find_level_for_mpp
            level = find_level_for_mpp(slide_path)
            tile_one_slide(slide_path, save_dir=str(tile_dir), level=level, tile_size=256)
            tile_output = tile_dir / "output" / row["filename"]
            image_paths = sorted(str(p) for p in tile_output.glob("*.png"))

        max_tiles = args.max_tiles or 2048
        if len(image_paths) > max_tiles:
            image_paths = image_paths[:max_tiles]

        log.info("  %d tiles", len(image_paths))

        with torch.no_grad():
            tile_out = run_inference_with_tile_encoder(
                image_paths, tile_encoder, batch_size=args.batch_size
            )
        tile_embeds = tile_out["tile_embeds"]
        coords = tile_out["coords"]

        captured_attentions.clear()

        with torch.no_grad():
            slide_out = run_inference_with_slide_encoder(
                slide_encoder_model=slide_encoder,
                tile_embeds=tile_embeds,
                coords=coords,
            )

        coords_np = coords.squeeze(0).cpu().numpy()
        n_tiles = coords_np.shape[0]

        if captured_attentions:
            for attn_name, attn_weights in captured_attentions.items():
                log.info("  Attention from %s: shape %s", attn_name, attn_weights.shape)

                # attn_weights shape: [batch, query_len, key_len]
                # Average across heads if present, take mean across query positions
                if attn_weights.dim() == 4:
                    attn_avg = attn_weights.mean(dim=1)  # avg over heads
                else:
                    attn_avg = attn_weights

                # Per-tile attention score: how much attention each tile receives
                attn_per_tile = attn_avg.squeeze(0).mean(dim=0).numpy()

                # Trim to actual tile count (skip CLS if present)
                if len(attn_per_tile) > n_tiles:
                    attn_per_tile = attn_per_tile[1:n_tiles + 1]
                elif len(attn_per_tile) < n_tiles:
                    attn_per_tile = np.pad(attn_per_tile, (0, n_tiles - len(attn_per_tile)))

                _plot_tile_heatmap(
                    coords_np, attn_per_tile, patient_id,
                    f"attention_{attn_name.replace('.', '_')}",
                    label=None, prob=None,
                    save_path=output_dir / f"{patient_id}_attn_{attn_name.replace('.', '_')}.png",
                    cmap="viridis", title_prefix="Attention"
                )
        else:
            # Fallback: use per-tile embedding norm as proxy for importance
            log.info("  No attention captured — using embedding norm proxy")
            encoder_out = slide_out.get("layer_embeds", slide_out.get("last_layer_embed"))
            if encoder_out is not None:
                emb = encoder_out.squeeze(0).cpu().numpy()
                if emb.shape[0] > n_tiles:
                    tile_norms = np.linalg.norm(emb[1:n_tiles + 1], axis=-1)
                else:
                    tile_norms = np.linalg.norm(emb[:n_tiles], axis=-1)

                _plot_tile_heatmap(
                    coords_np, tile_norms, patient_id, "embedding_norm",
                    label=None, prob=None,
                    save_path=output_dir / f"{patient_id}_embedding_norm.png",
                    cmap="magma", title_prefix="Embedding Norm"
                )

    for h in hooks:
        h.remove()

    log.info("Attention analysis complete. Results in %s", output_dir)


# ===================================================================
# Visualisation helpers
# ===================================================================

def _plot_tile_heatmap(coords, scores, patient_id, gene, label, prob, save_path,
                       cmap="RdBu_r", title_prefix="Tile Importance"):
    """Scatter-plot heatmap of tile scores at their spatial coordinates."""
    fig, ax = plt.subplots(figsize=(10, 10))

    vmax = max(abs(scores.max()), abs(scores.min())) if scores.max() != scores.min() else 1.0
    if "importance" in title_prefix.lower() or cmap == "RdBu_r":
        vmin, vmax_plot = -vmax, vmax
    else:
        vmin, vmax_plot = scores.min(), scores.max()

    sc = ax.scatter(
        coords[:, 0], coords[:, 1],
        c=scores, cmap=cmap, vmin=vmin, vmax=vmax_plot,
        s=8, marker="s", alpha=0.8
    )
    ax.invert_yaxis()
    ax.set_aspect("equal")
    plt.colorbar(sc, ax=ax, label="Score", shrink=0.8)

    title = f"{title_prefix} — {patient_id} ({gene})"
    if label is not None:
        title += f"\nLabel={'Mutant' if label else 'WT'}"
    if prob is not None:
        title += f", P(mutant)={prob:.4f}"
    ax.set_title(title, fontsize=13)
    ax.set_xlabel("X coordinate (px)")
    ax.set_ylabel("Y coordinate (px)")

    plt.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    log.info("    Saved heatmap: %s", save_path.name)


def _save_extreme_tiles(tile_df, patient_id, gene, output_dir, top_n=10):
    """Log the top and bottom tiles by importance."""
    sorted_df = tile_df.sort_values("importance", ascending=False)

    top = sorted_df.head(top_n)
    bottom = sorted_df.tail(top_n)

    summary = pd.concat([
        top.assign(rank_type="top"),
        bottom.assign(rank_type="bottom"),
    ])
    summary.to_csv(output_dir / f"{patient_id}_{gene}_extreme_tiles.csv", index=False)
    log.info("    Saved top/bottom %d tiles", top_n)

    log.info("    TOP %d tiles (most important):", top_n)
    for _, r in top.iterrows():
        log.info("      tile %d at (%d, %d) importance=%.6f",
                 r["tile_idx"], r["x"], r["y"], r["importance"])

    log.info("    BOTTOM %d tiles (least important):", top_n)
    for _, r in bottom.iterrows():
        log.info("      tile %d at (%d, %d) importance=%.6f",
                 r["tile_idx"], r["x"], r["y"], r["importance"])


# ===================================================================
# Main
# ===================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Interpretability analysis for mutation prediction pipeline"
    )
    parser.add_argument("--mode", required=True, choices=["slide", "tile", "attention"],
                        help="Analysis mode: slide (no GPU), tile or attention (GPU+WSIs)")
    parser.add_argument("--embeddings-dir", default="data/processed/embeddings_task3_using_LongNet")
    parser.add_argument("--labels-dir", default="data/labels")
    parser.add_argument("--output-dir", default="results/interpretability")
    parser.add_argument("--wsi-dir", default="data/raw/tcga_luad_wsi")
    parser.add_argument("--tile-dir", default="data/processed/tiles_interp")
    parser.add_argument("--patients", nargs="*", default=None,
                        help="Patient IDs to analyse (for tile/attention modes)")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--max-tiles", type=int, default=2048)

    args = parser.parse_args()

    if args.mode == "slide":
        run_slide_analysis(args)
    elif args.mode == "tile":
        run_tile_analysis(args)
    elif args.mode == "attention":
        run_attention_analysis(args)


if __name__ == "__main__":
    main()

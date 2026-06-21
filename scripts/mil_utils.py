"""Shared utilities for the MIL baselines, kept comparable to the LongNet
pipeline: matched cohort, same fold scheme, pooled OOF AUC, bootstrap CI,
and per-patient OOF dumping for cross-method (DeLong) comparison."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit


def build_mil_cohort(gene, emb_dir, labels_dir="data/labels"):
    """Cohort = patients in labels_{gene}.csv that also have a tile-embedding
    file (others are dropped). Returns (patient_ids, labels, n_dropped)."""
    labels_path = Path(labels_dir) / f"labels_{gene}.csv"
    df = pd.read_csv(labels_path)[["patient_id", "label"]].reset_index(drop=True)

    emb_dir = Path(emb_dir)
    has_emb = df["patient_id"].apply(
        lambda p: (emb_dir / f"{p}_tile_embeds.pt").exists()
    )
    kept = df[has_emb].reset_index(drop=True)
    n_dropped = int((~has_emb).sum())

    return (
        kept["patient_id"].values,
        kept["label"].values.astype(int),
        n_dropped,
    )


def make_folds(y, n_splits=5, seed=42):
    """Per-sample fold assignment using the same scheme as LongNet's outer CV."""
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    folds = np.full(len(y), -1, dtype=int)
    for k, (_, test_idx) in enumerate(skf.split(np.zeros(len(y)), y)):
        folds[test_idx] = k
    return folds


def internal_split(y_train, val_frac=0.2, seed=42):
    """Stratified train/val split within a training fold for honest early
    stopping (the outer test fold is never used). Returns positional indices."""
    sss = StratifiedShuffleSplit(n_splits=1, test_size=val_frac, random_state=seed)
    inner_train_idx, inner_val_idx = next(sss.split(np.zeros(len(y_train)), y_train))
    return inner_train_idx, inner_val_idx


def bootstrap_ci(y_true, y_prob, n_bootstrap=1000, seed=0):
    """Pooled AUC with a 95% bootstrap CI (matches evaluate_test_set.py)."""
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)
    rng = np.random.default_rng(seed)
    n = len(y_true)
    boot = []
    for _ in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        yt, yp = y_true[idx], y_prob[idx]
        if len(np.unique(yt)) < 2:
            continue
        boot.append(roc_auc_score(yt, yp))
    boot = np.array(boot)
    auc = roc_auc_score(y_true, y_prob)
    lo = float(np.percentile(boot, 2.5)) if len(boot) else float("nan")
    hi = float(np.percentile(boot, 97.5)) if len(boot) else float("nan")
    return auc, lo, hi


def save_oof(method, gene, patient_ids, y_true, y_prob, folds, out_dir="results/oof"):
    """Persist per-patient out-of-fold predictions for cross-method comparison."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(
        {
            "patient_id": np.asarray(patient_ids),
            "label": np.asarray(y_true).astype(int),
            "prob": np.asarray(y_prob, dtype=float),
            "fold": np.asarray(folds).astype(int),
        }
    )
    path = out_dir / f"{method}_{gene}_oof.csv"
    df.to_csv(path, index=False)
    return path

#!/usr/bin/env python3
"""Consolidated AUC comparison across methods from per-patient OOF CSVs in
``results/oof_predictions/`` ({gene}_{Method}_oof.csv with columns
patient_id, true_label, pred_prob). Per gene: each method's pooled OOF AUC +
95% bootstrap CI, and pairwise DeLong tests (paired on shared patients).
DeLong follows Sun & Xu (2014)."""

import argparse
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score

GENES = ["TP53", "PIK3CA", "NTRK3"]
# File token (as used in {gene}_{token}_oof.csv) -> display label.
# Display/iteration order; any method with OOF files present is included.
METHOD_ORDER = ["LongNet", "AbMIL", "CLAM_SB", "TransMIL"]
METHOD_LABELS = {
    "LongNet": "LongNet + classical",
    "AbMIL": "AbMIL (gated)",
    "CLAM_SB": "CLAM-SB",
    "TransMIL": "TransMIL",
}


# --------------------------------------------------------------------------- #
# DeLong's test (fast algorithm)
# --------------------------------------------------------------------------- #
def _compute_midrank(x):
    J = np.argsort(x)
    Z = x[J]
    N = len(x)
    T = np.zeros(N, dtype=float)
    i = 0
    while i < N:
        j = i
        while j < N and Z[j] == Z[i]:
            j += 1
        T[i:j] = 0.5 * (i + j - 1) + 1
        i = j
    T2 = np.empty(N, dtype=float)
    T2[J] = T
    return T2


def _fast_delong(predictions_sorted_transposed, label_1_count):
    """AUCs + covariance matrix for k correlated predictors; input is [k, n]
    with positive samples (label==1) first, then negatives."""
    m = label_1_count
    n = predictions_sorted_transposed.shape[1] - m
    positive = predictions_sorted_transposed[:, :m]
    negative = predictions_sorted_transposed[:, m:]
    k = predictions_sorted_transposed.shape[0]

    tx = np.empty([k, m], dtype=float)
    ty = np.empty([k, n], dtype=float)
    tz = np.empty([k, m + n], dtype=float)
    for r in range(k):
        tx[r, :] = _compute_midrank(positive[r, :])
        ty[r, :] = _compute_midrank(negative[r, :])
        tz[r, :] = _compute_midrank(predictions_sorted_transposed[r, :])
    aucs = tz[:, :m].sum(axis=1) / m / n - (m + 1.0) / 2.0 / n
    v01 = (tz[:, :m] - tx[:, :]) / n
    v10 = 1.0 - (tz[:, m:] - ty[:, :]) / m
    sx = np.cov(v01)
    sy = np.cov(v10)
    delongcov = sx / m + sy / n
    return aucs, delongcov


def delong_pvalue(y_true, prob_a, prob_b):
    """Paired DeLong test. Returns (auc_a, auc_b, p_value)."""
    y_true = np.asarray(y_true, dtype=int)
    order = (-y_true).argsort(kind="mergesort")  # positives first
    label_1_count = int(y_true.sum())
    preds = np.vstack((np.asarray(prob_a)[order], np.asarray(prob_b)[order]))
    aucs, cov = _fast_delong(preds, label_1_count)

    l = np.array([[1, -1]])
    var = l @ cov @ l.T
    var_scalar = float(var[0, 0])
    if var_scalar <= 0:
        p = 1.0 if aucs[0] == aucs[1] else 0.0
        return float(aucs[0]), float(aucs[1]), p
    z = (aucs[0] - aucs[1]) / np.sqrt(var_scalar)
    p = 2.0 * stats.norm.sf(abs(z))
    return float(aucs[0]), float(aucs[1]), float(p)


# --------------------------------------------------------------------------- #
# Bootstrap CI (matches evaluate_test_set.py / mil_utils)
# --------------------------------------------------------------------------- #
def bootstrap_ci(y_true, y_prob, n_bootstrap=1000, seed=0):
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


def load_oof(oof_dir, method, gene):
    path = Path(oof_dir) / f"{gene}_{method}_oof.csv"
    if not path.exists():
        return None
    df = pd.read_csv(path)
    # Normalise column names: accept (true_label, pred_prob) or (label, prob).
    df = df.rename(columns={"true_label": "label", "pred_prob": "prob"})
    return df.dropna(subset=["prob"])


def main():
    parser = argparse.ArgumentParser(description="Compare method AUCs (bootstrap CI + DeLong)")
    parser.add_argument("--oof-dir", default="results/oof_predictions")
    parser.add_argument("--genes", default=",".join(GENES))
    parser.add_argument("--n-bootstrap", type=int, default=1000)
    parser.add_argument("--output", default="results/tables/auc_comparison.csv")
    args = parser.parse_args()

    genes = [g.strip() for g in args.genes.split(",")]
    summary_rows = []
    delong_rows = []

    for gene in genes:
        loaded = {}
        for method in METHOD_ORDER:
            df = load_oof(args.oof_dir, method, gene)
            if df is not None:
                loaded[method] = df

        if not loaded:
            print(f"[{gene}] no OOF files found in {args.oof_dir} - skipping")
            continue

        print("=" * 70)
        print(f"Gene: {gene}")
        print("=" * 70)

        for method, df in loaded.items():
            auc, lo, hi = bootstrap_ci(df["label"].values, df["prob"].values, args.n_bootstrap)
            n_pos = int(df["label"].sum())
            print(f"  {METHOD_LABELS[method]:<22} AUC={auc:.4f}  (95% CI {lo:.4f}-{hi:.4f})"
                  f"  n={len(df)} ({n_pos}+)")
            summary_rows.append({
                "gene": gene, "method": method, "method_label": METHOD_LABELS[method],
                "n": len(df), "n_pos": n_pos,
                "auc": round(auc, 4), "ci_lower": round(lo, 4), "ci_upper": round(hi, 4),
            })

        print(f"\n  Pairwise DeLong tests (paired on shared patients):")
        for m_a, m_b in combinations(loaded.keys(), 2):
            merged = loaded[m_a].merge(
                loaded[m_b], on="patient_id", suffixes=("_a", "_b")
            )
            if merged.empty:
                continue
            # labels should agree across methods on the same patient
            if not (merged["label_a"] == merged["label_b"]).all():
                print(f"    WARNING: label mismatch between {m_a} and {m_b} on shared patients")
            y = merged["label_a"].values
            if len(np.unique(y)) < 2:
                continue
            auc_a, auc_b, p = delong_pvalue(y, merged["prob_a"].values, merged["prob_b"].values)
            sig = "*" if p < 0.05 else " "
            print(f"    {METHOD_LABELS[m_a]:<22} vs {METHOD_LABELS[m_b]:<22} "
                  f"ΔAUC={auc_a - auc_b:+.4f}  p={p:.4f} {sig}  (n_shared={len(merged)})")
            delong_rows.append({
                "gene": gene, "method_a": m_a, "method_b": m_b,
                "n_shared": len(merged),
                "auc_a": round(auc_a, 4), "auc_b": round(auc_b, 4),
                "delta_auc": round(auc_a - auc_b, 4), "p_value": round(p, 4),
            })
        print()

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if summary_rows:
        pd.DataFrame(summary_rows).to_csv(out_path, index=False)
        print(f"AUC summary saved to {out_path}")
    if delong_rows:
        delong_path = out_path.with_name(out_path.stem + "_delong.csv")
        pd.DataFrame(delong_rows).to_csv(delong_path, index=False)
        print(f"DeLong tests saved to {delong_path}")


if __name__ == "__main__":
    main()

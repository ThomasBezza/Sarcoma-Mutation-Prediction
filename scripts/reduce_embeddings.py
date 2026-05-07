#!/usr/bin/env python3
"""Apply PCA and UMAP dimension reduction to slide embeddings, producing
reduced versions at 50, 64, 100, 128, 150, and 200 dimensions per gene cohort.

For each gene, the full cohort (mutated + WT) is assembled by joining the
gene's label file with embeddings from all available subdirectories under
the embeddings root (NTRK3, PIK3CA, TP53, TP53_WT, etc.)."""

import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from umap import UMAP

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
log = logging.getLogger(__name__)

TARGET_DIMS = [50, 64, 100, 128, 150, 200]
GENES = ["NTRK3", "PIK3CA", "TP53"]


def load_all_embeddings(emb_root: Path) -> dict[str, np.ndarray]:
    """Load embeddings from all subdirectories under emb_root.

    Reads consolidated all_slide_embeddings.csv files first, then falls back
    to individual per-patient CSVs. Returns a dict mapping patient_id -> 1-D
    numpy array. If a patient appears in multiple folders, first occurrence wins.
    """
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
                    patient_vectors[pid] = pd.read_csv(f, header=None).values.flatten()
    return patient_vectors


def run_pca(X: np.ndarray, n_components: int) -> np.ndarray:
    pca = PCA(n_components=n_components, random_state=42)
    return pca.fit_transform(X)


def run_umap(X: np.ndarray, n_components: int) -> np.ndarray:
    reducer = UMAP(n_components=n_components, random_state=42, n_neighbors=min(15, X.shape[0] - 1))
    return reducer.fit_transform(X)


def save_reduced(patient_ids: list[str], reduced: np.ndarray, output_path: Path):
    cols = [f"dim_{i}" for i in range(reduced.shape[1])]
    df = pd.DataFrame(reduced, columns=cols)
    df.insert(0, "patient_id", patient_ids)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)


def main():
    parser = argparse.ArgumentParser(description="Reduce slide embedding dimensions via PCA and UMAP")
    parser.add_argument("--input-dir", default="data/processed/embeddings_task3_using_LongNet")
    parser.add_argument("--labels-dir", default="data/labels")
    parser.add_argument("--output-dir", default="data/processed/reduced_embeddings")
    parser.add_argument("--dims", default=",".join(str(d) for d in TARGET_DIMS))
    parser.add_argument("--genes", default=",".join(GENES))
    args = parser.parse_args()

    input_dir = Path(args.input_dir)
    labels_dir = Path(args.labels_dir)
    output_dir = Path(args.output_dir)
    target_dims = [int(d) for d in args.dims.split(",")]
    genes = [g.strip() for g in args.genes.split(",")]

    log.info("Loading all embeddings from %s ...", input_dir)
    all_embeddings = load_all_embeddings(input_dir)
    log.info("  Loaded embeddings for %d unique patients", len(all_embeddings))

    for gene in genes:
        labels_path = labels_dir / f"labels_{gene}.csv"
        if not labels_path.exists():
            log.warning("No labels file for %s at %s — skipping", gene, labels_path)
            continue

        labels_df = pd.read_csv(labels_path)
        cohort_pids = labels_df["patient_id"].tolist()
        matched_pids = [p for p in cohort_pids if p in all_embeddings]
        missing = len(cohort_pids) - len(matched_pids)

        if not matched_pids:
            log.warning("No embeddings found for %s cohort — skipping", gene)
            continue

        X = np.array([all_embeddings[p] for p in matched_pids], dtype=np.float32)
        n_samples, n_features = X.shape
        log.info("%s: %d samples with embeddings (%d missing), %d features",
                 gene, n_samples, missing, n_features)

        for dim in target_dims:
            for method_name, method_fn in [("pca", run_pca), ("umap", run_umap)]:
                if dim >= n_samples:
                    log.warning("  Skipping %s-%d for %s (need >%d samples, have %d)",
                                method_name.upper(), dim, gene, dim, n_samples)
                    continue

                log.info("  %s %s -> %d dims...", gene, method_name.upper(), dim)
                reduced = method_fn(X, dim)

                out_path = output_dir / gene / f"{method_name}_{dim}" / "all_slide_embeddings.csv"
                save_reduced(matched_pids, reduced, out_path)

                for i, pid in enumerate(matched_pids):
                    per_patient_path = output_dir / gene / f"{method_name}_{dim}" / f"{pid}_embedding.csv"
                    pd.DataFrame([reduced[i]]).to_csv(per_patient_path, index=False, header=False)

                log.info("    Saved to %s (%d files)", out_path.parent, len(matched_pids) + 1)

    log.info("Done.")


if __name__ == "__main__":
    main()

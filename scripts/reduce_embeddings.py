#!/usr/bin/env python3
"""Apply PCA and UMAP dimension reduction to 1536-dim slide embeddings, producing
reduced versions at 50, 64, 100, 128, 150, and 200 dimensions per gene cohort."""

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


def load_embeddings_from_dir(emb_dir: Path) -> pd.DataFrame:
    per_patient_files = sorted(emb_dir.glob("TCGA-*_embedding.csv"))
    if not per_patient_files:
        return pd.DataFrame()

    rows = []
    for f in per_patient_files:
        patient_id = f.stem.replace("_embedding", "")
        values = pd.read_csv(f, header=None).values.flatten()
        rows.append({"patient_id": patient_id, **{f"dim_{i}": v for i, v in enumerate(values)}})

    return pd.DataFrame(rows)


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
    parser.add_argument("--input-dir", default="data/processed/embeddings_task3")
    parser.add_argument("--output-dir", default="data/processed/reduced_embeddings")
    parser.add_argument("--dims", default=",".join(str(d) for d in TARGET_DIMS))
    parser.add_argument("--genes", default=",".join(GENES))
    args = parser.parse_args()

    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    target_dims = [int(d) for d in args.dims.split(",")]
    genes = [g.strip() for g in args.genes.split(",")]

    for gene in genes:
        gene_dir = input_dir / gene
        if not gene_dir.exists():
            log.warning("No embedding directory for %s at %s — skipping", gene, gene_dir)
            continue

        log.info("Loading embeddings for %s...", gene)
        df = load_embeddings_from_dir(gene_dir)
        if df.empty:
            log.warning("No embeddings found for %s — skipping", gene)
            continue

        patient_ids = df["patient_id"].tolist()
        feature_cols = [c for c in df.columns if c.startswith("dim_")]
        X = df[feature_cols].values.astype(np.float32)
        n_samples, n_features = X.shape
        log.info("  %s: %d samples, %d features", gene, n_samples, n_features)

        for dim in target_dims:
            for method_name, method_fn in [("pca", run_pca), ("umap", run_umap)]:
                if method_name == "pca" and dim >= n_samples:
                    log.warning("  Skipping PCA-%d for %s (need >%d samples, have %d)", dim, gene, dim, n_samples)
                    continue
                if method_name == "umap" and dim >= n_samples:
                    log.warning("  Skipping UMAP-%d for %s (need >%d samples, have %d)", dim, gene, dim, n_samples)
                    continue

                log.info("  %s %s -> %d dims...", gene, method_name.upper(), dim)
                reduced = method_fn(X, dim)

                out_path = output_dir / gene / f"{method_name}_{dim}" / "all_slide_embeddings.csv"
                save_reduced(patient_ids, reduced, out_path)

                for i, pid in enumerate(patient_ids):
                    per_patient_path = output_dir / gene / f"{method_name}_{dim}" / f"{pid}_embedding.csv"
                    pd.DataFrame([reduced[i]]).to_csv(per_patient_path, index=False, header=False)

                log.info("    Saved to %s (%d files)", out_path.parent, len(patient_ids) + 1)

    log.info("Done.")


if __name__ == "__main__":
    main()

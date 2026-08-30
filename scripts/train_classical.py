#!/usr/bin/env python3
"""Train and evaluate classical models with fully nested cross-validation.

Reducers are fit separately inside every inner-training split. Model,
hyperparameter, and reduction choices use only mean inner-fold ROC-AUC; the
outer test fold is transformed and predicted exactly once after selection.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import joblib
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.base import BaseEstimator
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import ParameterGrid, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from classical_models import IdentityReducer, ModelSpec, selected_model_specs
from validation import (
    CLASSICAL_METHODS,
    GENES,
    METHOD_FEATURE_DIMENSIONS,
    SANITY_GENES,
    ValidationError,
    atomic_write_csv,
    expected_reductions,
    fold_column_name,
    load_cohort,
    load_run_manifest,
    load_sanity_table,
    register_artifact,
    require_extraction_dir,
    require_current_code_state,
    require_extraction_provenance,
    stable_json_hash,
    subsample_training_positives,
    update_run_manifest,
    validate_oof_frame,
)


logging.basicConfig(
    level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s"
)
log = logging.getLogger(__name__)


@dataclass
class ReducedInnerFold:
    split: int
    train_indices: np.ndarray
    validation_indices: np.ndarray
    X_train: np.ndarray
    X_validation: np.ndarray
    y_train: np.ndarray
    y_validation: np.ndarray


def parse_reduction_config(config: str) -> tuple[str, int]:
    if config == "identity":
        return "identity", 0
    try:
        method, dimension_text = config.rsplit("_", 1)
        dimension = int(dimension_text)
    except (ValueError, TypeError) as exc:
        raise ValueError(f"Invalid reduction config: {config!r}") from exc
    if method not in {"pca", "umap"} or dimension <= 0:
        raise ValueError(f"Invalid reduction config: {config!r}")
    return method, dimension


def make_reducer(
    config: str,
    *,
    n_train: int,
    n_features: int,
    seed: int,
) -> BaseEstimator:
    method, requested_dimension = parse_reduction_config(config)
    if method == "identity":
        return IdentityReducer()
    max_dimension = min(n_train - 1, n_features)
    if requested_dimension > max_dimension:
        raise ValueError(
            f"{config} exceeds train-limited maximum {max_dimension}"
        )
    if method == "pca":
        return PCA(
            n_components=requested_dimension,
            svd_solver="auto",
            random_state=seed,
        )
    try:
        from umap import UMAP
    except ImportError as exc:
        raise ImportError("umap-learn is required for UMAP candidates") from exc
    return UMAP(
        n_components=requested_dimension,
        n_neighbors=min(15, n_train - 1),
        metric="euclidean",
        random_state=seed,
        transform_seed=seed,
        low_memory=True,
        n_jobs=1,
    )


def build_fold_local_reducer_cache(
    X: np.ndarray,
    y: np.ndarray,
    *,
    configs: Iterable[str],
    inner_splits: list[tuple[np.ndarray, np.ndarray]],
    seed: int,
) -> tuple[dict[str, list[ReducedInnerFold]], list[dict[str, Any]]]:
    """Fit each reducer only on each inner-training partition."""
    cache: dict[str, list[ReducedInnerFold]] = {}
    failures: list[dict[str, Any]] = []
    for config in configs:
        reduced_folds: list[ReducedInnerFold] = []
        for split_index, (train_indices, validation_indices) in enumerate(
            inner_splits
        ):
            try:
                reducer = make_reducer(
                    config,
                    n_train=len(train_indices),
                    n_features=X.shape[1],
                    seed=seed + split_index,
                )
                X_train = reducer.fit_transform(X[train_indices])
                X_validation = reducer.transform(X[validation_indices])
                if not np.isfinite(X_train).all() or not np.isfinite(
                    X_validation
                ).all():
                    raise ValueError("Reducer returned non-finite values")
                reduced_folds.append(
                    ReducedInnerFold(
                        split=split_index,
                        train_indices=train_indices.copy(),
                        validation_indices=validation_indices.copy(),
                        X_train=np.asarray(X_train, dtype=np.float32),
                        X_validation=np.asarray(
                            X_validation, dtype=np.float32
                        ),
                        y_train=y[train_indices].copy(),
                        y_validation=y[validation_indices].copy(),
                    )
                )
            except Exception as exc:
                failures.append(
                    {
                        "stage": "inner_reducer",
                        "reduction": config,
                        "inner_split": split_index,
                        "error_type": type(exc).__name__,
                        "error": str(exc),
                    }
                )
                reduced_folds = []
                break
        if len(reduced_folds) == len(inner_splits):
            cache[config] = reduced_folds
    return cache, failures


def positive_probability(estimator: BaseEstimator, X: np.ndarray) -> np.ndarray:
    probabilities = estimator.predict_proba(X)
    class_labels = np.asarray(estimator.classes_)
    positive = np.flatnonzero(class_labels == 1)
    if len(positive) != 1:
        raise RuntimeError(f"Estimator classes do not contain binary 1: {class_labels}")
    result = np.asarray(probabilities[:, positive[0]], dtype=float)
    if not np.isfinite(result).all() or ((result < 0) | (result > 1)).any():
        raise RuntimeError("Estimator returned invalid probabilities")
    return result


def make_pipeline(
    spec: ModelSpec,
    params: dict[str, Any],
    *,
    seed: int,
    y_train: np.ndarray,
) -> Pipeline:
    estimator = spec.factory(seed)
    estimator.set_params(**params)
    if spec.name == "XGBoost":
        positives = max(int((y_train == 1).sum()), 1)
        negatives = int((y_train == 0).sum())
        estimator.set_params(scale_pos_weight=negatives / positives)
    return Pipeline(
        [
            ("scaler", StandardScaler()),
            ("classifier", estimator),
        ]
    )


def evaluate_candidate(
    spec: ModelSpec,
    params: dict[str, Any],
    reduction: str,
    reduced_folds: list[ReducedInnerFold],
    *,
    seed: int,
) -> dict[str, Any]:
    parameter_json = json.dumps(params, sort_keys=True, default=str)
    scores: list[float] = []
    try:
        for fold in reduced_folds:
            estimator = make_pipeline(
                spec,
                params,
                seed=seed + fold.split,
                y_train=fold.y_train,
            )
            estimator.fit(fold.X_train, fold.y_train)
            probabilities = positive_probability(
                estimator, fold.X_validation
            )
            scores.append(
                float(roc_auc_score(fold.y_validation, probabilities))
            )
        return {
            "stage": "candidate",
            "model": spec.name,
            "params": parameter_json,
            "reduction": reduction,
            "status": "ok",
            "mean_inner_auc": float(np.mean(scores)),
            "std_inner_auc": float(np.std(scores)),
            "inner_aucs": json.dumps(scores),
            "error_type": "",
            "error": "",
        }
    except Exception as exc:
        return {
            "stage": "candidate",
            "model": spec.name,
            "params": parameter_json,
            "reduction": reduction,
            "status": "failed",
            "mean_inner_auc": math.nan,
            "std_inner_auc": math.nan,
            "inner_aucs": json.dumps(scores),
            "error_type": type(exc).__name__,
            "error": f"{exc}\n{traceback.format_exc(limit=3)}",
        }


def candidate_jobs(
    specs: Iterable[ModelSpec],
    reducer_cache: dict[str, list[ReducedInnerFold]],
) -> list[tuple[ModelSpec, dict[str, Any], str, list[ReducedInnerFold]]]:
    jobs: list[
        tuple[ModelSpec, dict[str, Any], str, list[ReducedInnerFold]]
    ] = []
    for reduction in sorted(reducer_cache):
        for spec in specs:
            grid = list(ParameterGrid(spec.param_grid)) or [{}]
            for params in grid:
                jobs.append((spec, params, reduction, reducer_cache[reduction]))
    return jobs


def select_winner(results: pd.DataFrame) -> pd.Series:
    valid = results[
        (results["status"] == "ok")
        & np.isfinite(results["mean_inner_auc"])
    ].copy()
    if valid.empty:
        raise RuntimeError("Every inner-CV candidate failed")
    # Explicit deterministic tie breaking.
    valid = valid.sort_values(
        ["mean_inner_auc", "model", "reduction", "params"],
        ascending=[False, True, True, True],
        kind="mergesort",
    )
    return valid.iloc[0]


def load_embedding_matrix(
    path: str | Path,
    *,
    method: str,
    cohort: pd.DataFrame,
    cohort_id: str,
    shuffle_seed: int = 0,
) -> tuple[np.ndarray, list[str], str]:
    path = Path(path).resolve()
    repo_root = Path(__file__).resolve().parents[1]
    directory = require_extraction_dir(path.parent, repo_root)
    expected_path = directory / f"{method}_embeddings.csv"
    if path != expected_path:
        raise ValidationError(
            f"{method} embeddings must use {expected_path}"
        )
    frame = pd.read_csv(path)
    required = {"patient_id", "method", "extraction_id", "cohort_id"}
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValidationError(f"Embedding table missing columns: {missing}")
    if frame["patient_id"].isna().any() or frame["patient_id"].duplicated().any():
        raise ValidationError("Embedding patient IDs are null or duplicated")
    if set(frame["method"].astype(str)) != {method}:
        raise ValidationError("Embedding method metadata mismatch")
    # Shuffle-seed tables all carry method == "LongNetShuffled" (the registered
    # method), so the seed is the only thing distinguishing them. Check it, or a
    # mis-pointed --embeddings would train the wrong permutation silently.
    observed_seed = (
        set(frame["shuffle_seed"].astype(int)) if "shuffle_seed" in frame else set()
    )
    if shuffle_seed == 0:
        if observed_seed not in ({0}, set()):
            raise ValidationError(
                f"Expected the canonical shuffle seed 0, table carries {observed_seed}"
            )
    elif observed_seed != {shuffle_seed}:
        raise ValidationError(
            f"--shuffle-seed {shuffle_seed} does not match table seed {observed_seed}"
        )
    if set(frame["cohort_id"].astype(str)) != {cohort_id}:
        raise ValidationError("Embedding cohort_id mismatch")
    extraction_ids = set(frame["extraction_id"].astype(str))
    if len(extraction_ids) != 1:
        raise ValidationError("Embedding table mixes extraction IDs")

    expected_ids = cohort["patient_id"].astype(str).tolist()
    if set(frame["patient_id"].astype(str)) != set(expected_ids):
        raise ValidationError("Embedding table does not exactly cover the cohort")
    feature_columns = [
        column for column in frame.columns if column.startswith("feature_")
    ]
    expected_dimension = METHOD_FEATURE_DIMENSIONS[method]
    if len(feature_columns) != expected_dimension:
        raise ValidationError(
            f"{method} requires {expected_dimension} features, found "
            f"{len(feature_columns)}"
        )
    indexed = frame.set_index("patient_id").loc[expected_ids]
    X = indexed[feature_columns].to_numpy(dtype=np.float32)
    if not np.isfinite(X).all():
        raise ValidationError("Embedding matrix contains non-finite values")

    provenance_path = path.parent / "extraction.provenance.json"
    if not provenance_path.exists():
        raise ValidationError(f"Extraction provenance is missing: {provenance_path}")
    provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
    if provenance.get("cohort_id") != cohort_id:
        raise ValidationError("Extraction provenance cohort_id mismatch")
    if provenance.get("extraction_id") not in extraction_ids:
        raise ValidationError("Extraction provenance extraction_id mismatch")
    require_extraction_provenance(
        provenance, repo_root=repo_root
    )
    return X, expected_ids, next(iter(extraction_ids))


def fit_outer_winner(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    winner: pd.Series,
    specs_by_name: dict[str, ModelSpec],
    *,
    seed: int,
) -> tuple[np.ndarray, BaseEstimator, BaseEstimator]:
    reducer = make_reducer(
        str(winner["reduction"]),
        n_train=len(X_train),
        n_features=X_train.shape[1],
        seed=seed,
    )
    X_train_reduced = reducer.fit_transform(X_train)
    X_test_reduced = reducer.transform(X_test)
    spec = specs_by_name[str(winner["model"])]
    params = json.loads(str(winner["params"]))
    estimator = make_pipeline(
        spec, params, seed=seed, y_train=y_train
    )
    estimator.fit(X_train_reduced, y_train)
    probabilities = positive_probability(estimator, X_test_reduced)
    return probabilities, reducer, estimator


def evaluate_gene(
    X: np.ndarray,
    patient_ids: list[str],
    cohort: pd.DataFrame,
    *,
    gene: str,
    method: str,
    run_id: str,
    cohort_id: str,
    extraction_id: str,
    specs: tuple[ModelSpec, ...],
    reductions: tuple[str, ...],
    inner_folds: int,
    n_jobs: int,
    models_dir: Path,
    seed: int,
    fold_scheme: str = "random",
    train_positives: int | None = None,
    subsample_seed: int = 0,
) -> tuple[
    tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, list[Path]],
    pd.DataFrame,
]:
    indexed = cohort.set_index("patient_id").loc[patient_ids]
    fold_column = fold_column_name(gene, fold_scheme)
    y = indexed[f"{gene}_label"].to_numpy(dtype=int)
    outer_fold_ids = indexed[fold_column].to_numpy(dtype=int)
    probabilities = np.full(len(y), np.nan)
    selection_rows: list[dict[str, Any]] = []
    candidate_rows: list[dict[str, Any]] = []
    failure_rows: list[dict[str, Any]] = []
    checkpoints: list[Path] = []
    specs_by_name = {spec.name: spec for spec in specs}

    for outer_fold in range(5):
        train_indices = np.flatnonzero(outer_fold_ids != outer_fold)
        train_indices = subsample_training_positives(
            train_indices,
            y,
            patient_ids,
            gene=gene,
            train_positives=train_positives,
            subsample_seed=subsample_seed,
        )
        test_indices = np.flatnonzero(outer_fold_ids == outer_fold)
        y_train = y[train_indices]
        y_test = y[test_indices]
        if len(np.unique(y_train)) != 2 or len(np.unique(y_test)) != 2:
            raise RuntimeError(
                f"{gene} outer fold {outer_fold} lacks both classes"
            )
        if int(y_train.sum()) < inner_folds or int((1 - y_train).sum()) < inner_folds:
            raise RuntimeError(
                f"{gene} outer fold {outer_fold} has too few training samples "
                f"per class for {inner_folds} inner folds"
            )
        inner = StratifiedKFold(
            n_splits=inner_folds,
            shuffle=True,
            random_state=seed + 100 + outer_fold,
        )
        inner_splits = list(inner.split(X[train_indices], y_train))
        cache, reducer_failures = build_fold_local_reducer_cache(
            X[train_indices],
            y_train,
            configs=reductions,
            inner_splits=inner_splits,
            seed=seed + 1000 * (outer_fold + 1),
        )
        for record in reducer_failures:
            failure_rows.append(
                {
                    "gene": gene,
                    "method": method,
                    "outer_fold": outer_fold,
                    **record,
                }
            )
        jobs = candidate_jobs(specs, cache)
        if not jobs:
            raise RuntimeError(
                f"{gene} outer fold {outer_fold} has no valid reducer candidates"
            )
        evaluations = Parallel(n_jobs=n_jobs, prefer="processes")(
            delayed(evaluate_candidate)(
                spec,
                params,
                reduction,
                reduced_folds,
                seed=seed + 10_000 * (outer_fold + 1),
            )
            for spec, params, reduction, reduced_folds in jobs
        )
        results = pd.DataFrame(evaluations)
        results.insert(0, "outer_fold", outer_fold)
        results.insert(0, "method", method)
        results.insert(0, "gene", gene)
        candidate_rows.extend(results.to_dict(orient="records"))
        failed = results[results["status"] == "failed"]
        failure_rows.extend(failed.to_dict(orient="records"))
        winner = select_winner(results)
        test_probabilities, reducer, estimator = fit_outer_winner(
            X[train_indices],
            y_train,
            X[test_indices],
            winner,
            specs_by_name,
            seed=seed + outer_fold,
        )
        probabilities[test_indices] = test_probabilities
        checkpoint_path = (
            models_dir / f"{gene}_{method}_fold{outer_fold}.joblib"
        )
        checkpoint = {
            "schema_version": 1,
            "run_id": run_id,
            "cohort_id": cohort_id,
            "extraction_id": extraction_id,
            "gene": gene,
            "method": method,
            "outer_fold": outer_fold,
            "fold_scheme": fold_scheme,
            "train_positives": train_positives,
            "subsample_seed": subsample_seed if train_positives else None,
            "train_patient_ids": [
                patient_ids[index] for index in train_indices
            ],
            "test_patient_ids": [patient_ids[index] for index in test_indices],
            "selection": {
                "model": str(winner["model"]),
                "reduction": str(winner["reduction"]),
                "params": json.loads(str(winner["params"])),
                "mean_inner_auc": float(winner["mean_inner_auc"]),
                "std_inner_auc": float(winner["std_inner_auc"]),
            },
            "reducer": reducer,
            "estimator": estimator,
        }
        joblib.dump(checkpoint, checkpoint_path, compress=3)
        checkpoints.append(checkpoint_path)
        selection_rows.append(
            {
                "gene": gene,
                "method": method,
                "outer_fold": outer_fold,
                "fold_scheme": fold_scheme,
                "n_train": len(train_indices),
                "n_train_positive": int(y_train.sum()),
                "train_positives_cap": train_positives,
                "n_test": len(test_indices),
                "test_positives": int(y_test.sum()),
                "model": winner["model"],
                "reduction": winner["reduction"],
                "params": winner["params"],
                "mean_inner_auc": winner["mean_inner_auc"],
                "std_inner_auc": winner["std_inner_auc"],
            }
        )
        log.info(
            "%s/%s fold %d winner: %s + %s, inner AUC %.4f",
            gene,
            method,
            outer_fold,
            winner["model"],
            winner["reduction"],
            winner["mean_inner_auc"],
        )

    if not np.isfinite(probabilities).all():
        raise RuntimeError(f"{gene}/{method} has incomplete OOF coverage")
    oof = pd.DataFrame(
        {
            "patient_id": patient_ids,
            "true_label": y,
            "pred_prob": probabilities,
            "fold": outer_fold_ids,
            "gene": gene,
            "method": method,
            "run_id": run_id,
            "cohort_id": cohort_id,
            "extraction_id": extraction_id,
            "fold_scheme": fold_scheme,
            "train_positives_cap": train_positives,
            "subsample_seed": (
                subsample_seed if train_positives is not None else None
            ),
        }
    )
    validate_oof_frame(
        oof,
        cohort=cohort,
        cohort_id=cohort_id,
        run_id=run_id,
        gene=gene,
        method=method,
        fold_column=fold_column,
    )
    return (
        oof,
        pd.DataFrame(selection_rows),
        pd.DataFrame(candidate_rows),
        checkpoints,
    ), pd.DataFrame(failure_rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True)
    parser.add_argument(
        "--method", required=True, choices=CLASSICAL_METHODS
    )
    parser.add_argument(
        "--embeddings",
        required=True,
        help="<Method>_embeddings.csv from the extraction directory",
    )
    parser.add_argument("--genes", default=",".join(GENES))
    parser.add_argument(
        "--reductions",
        default="",
        help="Defaults to the method's full reduction grid",
    )
    parser.add_argument(
        "--models",
        default="",
        help="Optional comma-separated subset for diagnostics",
    )
    parser.add_argument("--inner-folds", type=int, default=5)
    parser.add_argument("--n-jobs", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--fold-scheme",
        choices=("random", "site"),
        default="random",
        help="site uses site-grouped outer folds (site-confound diagnostic)",
    )
    parser.add_argument(
        "--shuffle-seed",
        type=int,
        default=0,
        help=(
            "Coordinate-permutation seed of the LongNetShuffled table being "
            "trained. Seed 0 is the canonical run and writes the primary OOF; "
            "seeds >0 are diagnostic and write under "
            "diagnostics/shuffleseed<N>/, so the K pre-registered permutations "
            "do not collide on one immutable OOF path."
        ),
    )
    parser.add_argument(
        "--train-positives",
        type=int,
        default=None,
        help="Cap positives per outer-training partition (learning curves)",
    )
    parser.add_argument(
        "--subsample-seed",
        type=int,
        default=0,
        help="Seed for the positive-subsampling priority order",
    )
    parser.add_argument(
        "--sanity-labels",
        default="data/cohorts/sanity_335.csv",
        help="EGFR/STK11 table used when sanity genes are requested",
    )
    args = parser.parse_args()

    run_dir, run_manifest = load_run_manifest(args.run_dir)
    repo_root = Path(__file__).resolve().parents[1]
    require_current_code_state(
        run_manifest.get("code", {}),
        repo_root=repo_root,
        label="Run code",
    )
    cohort_path = repo_root / run_manifest["cohort_path"]
    cohort, cohort_id = load_cohort(cohort_path)
    if cohort_id != run_manifest["cohort_id"]:
        raise SystemExit("Run/cohort ID mismatch")
    X, patient_ids, extraction_id = load_embedding_matrix(
        args.embeddings,
        method=args.method,
        cohort=cohort,
        cohort_id=cohort_id,
        shuffle_seed=args.shuffle_seed,
    )
    extraction_provenance = json.loads(
        (
            Path(args.embeddings).resolve().parent
            / "extraction.provenance.json"
        ).read_text(encoding="utf-8")
    )
    require_current_code_state(
        extraction_provenance.get("code", {}),
        repo_root=repo_root,
        label="Extraction code",
    )
    genes = tuple(item.strip() for item in args.genes.split(",") if item.strip())
    known_genes = set(GENES) | set(SANITY_GENES)
    if set(genes) - known_genes:
        raise SystemExit(f"Unknown genes: {sorted(set(genes) - known_genes)}")
    sanity_requested = tuple(gene for gene in genes if gene in SANITY_GENES)
    if sanity_requested:
        if args.fold_scheme != "random":
            raise SystemExit("Sanity genes only support the random fold scheme")
        sanity = load_sanity_table(
            repo_root / args.sanity_labels, cohort=cohort, cohort_id=cohort_id
        )
        cohort = cohort.merge(
            sanity.drop(columns=["cohort_id"]),
            on="patient_id",
            validate="one_to_one",
        )
    reductions = tuple(
        item.strip() for item in args.reductions.split(",") if item.strip()
    ) or expected_reductions(args.method)
    for config in reductions:
        parse_reduction_config(config)
    model_names = [
        item.strip() for item in args.models.split(",") if item.strip()
    ]
    specs = selected_model_specs(model_names or None)
    if not 2 <= args.inner_folds <= 5:
        raise SystemExit("--inner-folds must be between 2 and 5")
    if args.train_positives is not None and args.train_positives < args.inner_folds:
        raise SystemExit(
            "--train-positives must be at least --inner-folds"
        )

    # A full-grid profile is eligible for the primary analysis (any seed;
    # seed 42 is the publishable one). Everything else is a diagnostic and
    # is routed to a separate namespace so it can never collide with or be
    # mistaken for primary out-of-fold results.
    full_grid = (
        set(genes) == set(GENES)
        and set(reductions) == set(expected_reductions(args.method))
        and not model_names
        and args.inner_folds == 5
        and args.fold_scheme == "random"
        and args.train_positives is None
        and args.shuffle_seed == 0
    )
    descriptor_parts: list[str] = []
    if set(genes) != set(GENES):
        descriptor_parts.append("genes-" + "-".join(genes))
    if args.fold_scheme != "random":
        descriptor_parts.append(args.fold_scheme)
    if args.train_positives is not None:
        descriptor_parts.append(f"tp{args.train_positives}-s{args.subsample_seed}")
    if args.shuffle_seed:
        descriptor_parts.append(f"shuffleseed{args.shuffle_seed}")
    if (
        set(reductions) != set(expected_reductions(args.method))
        or model_names
        or args.inner_folds != 5
    ):
        descriptor_parts.append(
            "grid-"
            + stable_json_hash(
                {
                    "reductions": sorted(reductions),
                    "models": sorted(model_names),
                    "inner_folds": args.inner_folds,
                }
            )[:8]
        )
    descriptor = "-".join(descriptor_parts) if descriptor_parts else "primary"
    if full_grid:
        oof_dir = run_dir / "oof"
        models_dir = run_dir / "models"
        logs_dir = run_dir / "logs"
        artifact_prefix = ""
    else:
        namespace = run_dir / "diagnostics" / descriptor
        oof_dir = namespace / "oof"
        models_dir = namespace / "models"
        logs_dir = namespace / "logs"
        artifact_prefix = f"diagnostic:{descriptor}:"
        log.info("Diagnostic profile; writing under %s", namespace)

    all_selections: list[pd.DataFrame] = []
    all_candidates: list[pd.DataFrame] = []
    all_failures: list[pd.DataFrame] = []
    for gene in genes:
        log.info("Starting %s/%s", gene, args.method)
        oof_path = oof_dir / f"{gene}_{args.method}_oof.csv"
        if oof_path.exists():
            raise SystemExit(f"Refusing to overwrite immutable OOF: {oof_path}")
        (oof, selections, candidates, checkpoints), failures = evaluate_gene(
            X,
            patient_ids,
            cohort,
            gene=gene,
            method=args.method,
            run_id=run_dir.name,
            cohort_id=cohort_id,
            extraction_id=extraction_id,
            specs=specs,
            reductions=reductions,
            inner_folds=args.inner_folds,
            n_jobs=args.n_jobs,
            models_dir=models_dir,
            seed=args.seed,
            fold_scheme=args.fold_scheme,
            train_positives=args.train_positives,
            subsample_seed=args.subsample_seed,
        )
        atomic_write_csv(oof_path, oof)
        register_artifact(
            run_dir,
            f"{artifact_prefix}oof:{gene}:{args.method}",
            oof_path,
            metadata={"extraction_id": extraction_id},
        )
        for checkpoint in checkpoints:
            register_artifact(
                run_dir,
                f"{artifact_prefix}checkpoint:{checkpoint.stem}",
                checkpoint,
            )
        all_selections.append(selections)
        all_candidates.append(candidates)
        if not failures.empty:
            all_failures.append(failures)

    selection_path = models_dir / f"{args.method}_selection.csv"
    candidate_path = models_dir / f"{args.method}_inner_candidates.csv"
    failure_path = logs_dir / f"{args.method}_candidate_failures.csv"
    atomic_write_csv(selection_path, pd.concat(all_selections, ignore_index=True))
    atomic_write_csv(candidate_path, pd.concat(all_candidates, ignore_index=True))
    if all_failures:
        failure_frame = pd.concat(all_failures, ignore_index=True)
    else:
        failure_frame = pd.DataFrame(
            columns=[
                "gene",
                "method",
                "outer_fold",
                "stage",
                "error_type",
                "error",
            ]
        )
    atomic_write_csv(failure_path, failure_frame)
    register_artifact(
        run_dir, f"{artifact_prefix}selection:{args.method}", selection_path
    )
    register_artifact(
        run_dir, f"{artifact_prefix}candidates:{args.method}", candidate_path
    )
    register_artifact(
        run_dir, f"{artifact_prefix}failures:{args.method}", failure_path
    )

    publishable_profile = full_grid and args.seed == 42
    completed = set(run_manifest.get("completed_methods", []))
    if full_grid:
        completed.add(args.method)
    evaluations = dict(run_manifest.get("evaluations", {}))
    profile_key = (
        args.method if full_grid else f"{args.method}:{descriptor}"
    )
    evaluations[profile_key] = {
        "extraction_id": extraction_id,
        "genes": list(genes),
        "reductions": list(reductions),
        "models": [spec.name for spec in specs],
        "inner_folds": args.inner_folds,
        "seed": args.seed,
        "fold_scheme": args.fold_scheme,
        "train_positives": args.train_positives,
        "subsample_seed": (
            args.subsample_seed if args.train_positives is not None else None
        ),
        "full_grid": full_grid,
        "publishable_profile": publishable_profile,
        "descriptor": descriptor,
        "candidate_failures": len(failure_frame),
    }
    update_run_manifest(
        run_dir,
        {
            "completed_methods": sorted(completed),
            "evaluations": evaluations,
        },
    )
    log.info(
        "Completed %s nested evaluation; full_grid=%s publishable_profile=%s",
        args.method,
        full_grid,
        publishable_profile,
    )


if __name__ == "__main__":
    main()

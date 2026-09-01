#!/usr/bin/env python3
"""Leakage-free nested evaluation of reference-faithful MIL baselines.

Every model consumes the exact tile bag used by LongNet and mean
pooling. Hyperparameters and epoch count are selected only within inner folds.
The selected configuration is retrained for the selected fixed epoch count on
the complete outer-training partition before one outer-test prediction.
"""

from __future__ import annotations

import argparse
import gc
import importlib.metadata
import json
import logging
import math
import os
import random
import tempfile
from collections import OrderedDict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

# Bags written before the str() fix at extract_embeddings.py embed
# torch.__version__ as a TorchVersion object, which weights_only=True refuses.
# Allowlisting it keeps those bags readable; newly written bags store a str.
try:
    from torch.torch_version import TorchVersion
    torch.serialization.add_safe_globals([TorchVersion])
except Exception:  # older torch without add_safe_globals
    pass

from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from torch.utils.data import DataLoader, Dataset

from tiles import validate_bag_payload
from validation import (
    GENES,
    MAX_BAG_TILES,
    MIL_METHODS,
    TILE_STRIDE,
    ValidationError,
    atomic_write_csv,
    fold_column_name,
    load_cohort,
    load_run_manifest,
    register_artifact,
    require_extraction_dir,
    require_current_code_state,
    require_extraction_provenance,
    sha256_file,
    stable_json_hash,
    subsample_training_positives,
    update_run_manifest,
    validate_oof_frame,
)
from mil_models import (
    PORT_PROFILE,
    REFERENCE_COMMITS,
    build_reference_model,
)

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s"
)
log = logging.getLogger(__name__)


@dataclass(frozen=True)
class MILHyperparameters:
    learning_rate: float
    weight_decay: float
    dropout: float
    bag_weight: float


DEFAULT_GRIDS = {
    "AbMIL": (
        MILHyperparameters(1e-4, 1e-5, 0.0, 1.0),
        MILHyperparameters(2e-5, 1e-5, 0.0, 1.0),
    ),
    "CLAM_SB": (
        MILHyperparameters(1e-4, 1e-5, 0.25, 0.7),
        MILHyperparameters(2e-5, 1e-5, 0.25, 0.7),
    ),
    "TransMIL": (
        MILHyperparameters(2e-4, 1e-5, 0.0, 1.0),
        MILHyperparameters(1e-4, 1e-5, 0.0, 1.0),
    ),
}


def seed_everything(seed: int) -> None:
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False


def atomic_torch_save(value: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as handle:
        temporary = Path(handle.name)
    try:
        torch.save(value, temporary)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


class BagStore:
    def __init__(self, bags_dir: Path, cache_size: int = 8):
        self.bags_dir = bags_dir
        self.cache_size = cache_size
        self.cache: OrderedDict[str, dict[str, Any]] = OrderedDict()

    def get(self, patient_id: str) -> dict[str, Any]:
        if patient_id in self.cache:
            payload = self.cache.pop(patient_id)
            self.cache[patient_id] = payload
            return payload
        path = self.bags_dir / f"{patient_id}.pt"
        payload = torch.load(path, map_location="cpu", weights_only=True)
        if self.cache_size > 0:
            self.cache[patient_id] = payload
            while len(self.cache) > self.cache_size:
                self.cache.popitem(last=False)
        return payload


class CanonicalBagDataset(Dataset):
    def __init__(
        self,
        patient_ids: Iterable[str],
        labels: Iterable[int],
        store: BagStore,
    ):
        self.patient_ids = list(patient_ids)
        self.labels = np.asarray(list(labels), dtype=np.int64)
        self.store = store
        if len(self.patient_ids) != len(self.labels):
            raise ValueError("Patient and label counts differ")

    def __len__(self) -> int:
        return len(self.patient_ids)

    def __getitem__(
        self, index: int
    ) -> tuple[torch.Tensor, torch.Tensor, str, torch.Tensor, str]:
        patient_id = self.patient_ids[index]
        payload = self.store.get(patient_id)
        metadata = payload["metadata"]
        return (
            payload["tile_embeds"].float(),
            torch.tensor(self.labels[index], dtype=torch.long),
            patient_id,
            payload["coords"].long(),
            str(metadata["slide_uuid"]),
        )


def collate_one(batch: list[Any]) -> Any:
    if len(batch) != 1:
        raise RuntimeError("MIL loaders require batch_size=1")
    return batch[0]


def make_loader(
    patient_ids: list[str] | np.ndarray,
    labels: np.ndarray,
    store: BagStore,
    *,
    shuffle: bool,
    seed: int,
) -> DataLoader:
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(
        CanonicalBagDataset(patient_ids, labels, store),
        batch_size=1,
        shuffle=shuffle,
        num_workers=0,
        collate_fn=collate_one,
        generator=generator,
        pin_memory=torch.cuda.is_available(),
    )


def class_weights(labels: np.ndarray, device: torch.device) -> torch.Tensor:
    counts = np.bincount(labels.astype(int), minlength=2).astype(float)
    if (counts == 0).any():
        raise ValueError("Training labels must contain both classes")
    weights = len(labels) / (2.0 * counts)
    return torch.tensor(weights, dtype=torch.float32, device=device)


def weighted_bag_loss(
    logits: torch.Tensor,
    label: torch.Tensor,
    weights: torch.Tensor,
) -> torch.Tensor:
    # MIL loaders use one bag per batch. ``mean`` reduction would divide by the
    # sole sample's class weight and cancel reweighting entirely.
    return F.cross_entropy(
        logits,
        label.view(1),
        weight=weights,
        reduction="sum",
    )


def forward_model(
    model: torch.nn.Module,
    method: str,
    features: torch.Tensor,
    label: torch.Tensor | None = None,
    *,
    instance_eval: bool = False,
) -> dict[str, Any]:
    if method == "CLAM_SB":
        return model(
            features,
            label=label,
            instance_eval=instance_eval,
        )
    return model(features)


def train_epoch(
    model: torch.nn.Module,
    method: str,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    weights: torch.Tensor,
    hyperparameters: MILHyperparameters,
    device: torch.device,
) -> float:
    model.train()
    losses: list[float] = []
    for features, label, _, _, _ in loader:
        features = features.to(device, non_blocking=True)
        label = label.to(device)
        optimizer.zero_grad(set_to_none=True)
        output = forward_model(
            model,
            method,
            features,
            label,
            instance_eval=method == "CLAM_SB",
        )
        bag_loss = weighted_bag_loss(output["logits"], label, weights)
        if method == "CLAM_SB":
            loss = (
                hyperparameters.bag_weight * bag_loss
                + (1.0 - hyperparameters.bag_weight)
                * output["instance_loss"]
            )
        else:
            loss = bag_loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        losses.append(float(loss.detach().cpu()))
    return float(np.mean(losses))


@torch.inference_mode()
def predict(
    model: torch.nn.Module,
    method: str,
    loader: DataLoader,
    device: torch.device,
    *,
    collect_attention: bool = False,
) -> tuple[np.ndarray, np.ndarray, list[str], dict[str, Any]]:
    model.eval()
    probabilities: list[float] = []
    labels: list[int] = []
    patient_ids: list[str] = []
    attention: dict[str, Any] = {}
    for features, label, patient_id, coords, slide_uuid in loader:
        output = forward_model(model, method, features.to(device))
        probability = F.softmax(output["logits"], dim=1)[0, 1]
        probabilities.append(float(probability.cpu()))
        labels.append(int(label))
        patient_ids.append(patient_id)
        if collect_attention and "attention" in output:
            values = output["attention"].squeeze(0).detach().float().cpu()
            if len(values) != len(coords):
                raise RuntimeError("Attention and coordinate counts differ")
            attention[patient_id] = {
                "weights": values,
                "coords": coords.cpu(),
                "slide_uuid": slide_uuid,
            }
    return (
        np.asarray(probabilities),
        np.asarray(labels),
        patient_ids,
        attention,
    )


def train_inner_fold(
    method: str,
    hyperparameters: MILHyperparameters,
    train_ids: np.ndarray,
    train_labels: np.ndarray,
    validation_ids: np.ndarray,
    validation_labels: np.ndarray,
    *,
    store: BagStore,
    max_epochs: int,
    patience: int,
    seed: int,
    device: torch.device,
) -> tuple[float, int]:
    seed_everything(seed)
    model = build_reference_model(
        method, input_dim=1536, dropout=hyperparameters.dropout
    ).to(device)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=hyperparameters.learning_rate,
        weight_decay=hyperparameters.weight_decay,
    )
    weights = class_weights(train_labels, device)
    train_loader = make_loader(
        train_ids, train_labels, store, shuffle=True, seed=seed
    )
    validation_loader = make_loader(
        validation_ids,
        validation_labels,
        store,
        shuffle=False,
        seed=seed,
    )
    best_auc = -math.inf
    best_epoch = 0
    epochs_without_improvement = 0
    for epoch in range(1, max_epochs + 1):
        train_epoch(
            model,
            method,
            train_loader,
            optimizer,
            weights,
            hyperparameters,
            device,
        )
        probabilities, labels, _, _ = predict(
            model, method, validation_loader, device
        )
        auc = float(roc_auc_score(labels, probabilities))
        if auc > best_auc + 1e-12:
            best_auc = auc
            best_epoch = epoch
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= patience:
                break
    del model, optimizer, train_loader, validation_loader
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return best_auc, best_epoch


def select_hyperparameters(
    method: str,
    outer_train_ids: np.ndarray,
    outer_train_labels: np.ndarray,
    *,
    store: BagStore,
    inner_folds: int,
    max_epochs: int,
    patience: int,
    seed: int,
    device: torch.device,
) -> tuple[MILHyperparameters, int, list[dict[str, Any]]]:
    splitter = StratifiedKFold(
        n_splits=inner_folds, shuffle=True, random_state=seed
    )
    split_indices = list(splitter.split(outer_train_ids, outer_train_labels))
    split_records = [
        {
            "inner_fold": inner_fold,
            "train_patient_ids": outer_train_ids[train_indices].tolist(),
            "validation_patient_ids": outer_train_ids[
                validation_indices
            ].tolist(),
            "n_train_positive": int(
                outer_train_labels[train_indices].sum()
            ),
            "n_validation_positive": int(
                outer_train_labels[validation_indices].sum()
            ),
        }
        for inner_fold, (train_indices, validation_indices) in enumerate(
            split_indices
        )
    ]
    serialized_splits = json.dumps(split_records, sort_keys=True)
    candidate_rows: list[dict[str, Any]] = []
    for candidate_index, hyperparameters in enumerate(DEFAULT_GRIDS[method]):
        aucs: list[float] = []
        epochs: list[int] = []
        for inner_fold, (train_indices, validation_indices) in enumerate(
            split_indices
        ):
            fold_seed = (
                seed + 10_000 * (candidate_index + 1) + 100 * inner_fold
            )
            auc, epoch = train_inner_fold(
                method,
                hyperparameters,
                outer_train_ids[train_indices],
                outer_train_labels[train_indices],
                outer_train_ids[validation_indices],
                outer_train_labels[validation_indices],
                store=store,
                max_epochs=max_epochs,
                patience=patience,
                seed=fold_seed,
                device=device,
            )
            aucs.append(auc)
            epochs.append(epoch)
        candidate_rows.append(
            {
                **asdict(hyperparameters),
                "mean_inner_auc": float(np.mean(aucs)),
                "std_inner_auc": float(np.std(aucs)),
                "inner_aucs": json.dumps(aucs),
                "best_epochs": json.dumps(epochs),
                "selected_epoch": int(max(1, round(float(np.median(epochs))))),
                "inner_splits": serialized_splits,
            }
        )
    candidates = pd.DataFrame(candidate_rows).sort_values(
        [
            "mean_inner_auc",
            "learning_rate",
            "weight_decay",
            "dropout",
            "bag_weight",
        ],
        ascending=[False, True, True, True, True],
        kind="mergesort",
    )
    winner = candidates.iloc[0]
    hyperparameters = MILHyperparameters(
        learning_rate=float(winner["learning_rate"]),
        weight_decay=float(winner["weight_decay"]),
        dropout=float(winner["dropout"]),
        bag_weight=float(winner["bag_weight"]),
    )
    return hyperparameters, int(winner["selected_epoch"]), candidate_rows


def train_full_outer(
    method: str,
    hyperparameters: MILHyperparameters,
    epochs: int,
    train_ids: np.ndarray,
    train_labels: np.ndarray,
    *,
    store: BagStore,
    seed: int,
    device: torch.device,
) -> torch.nn.Module:
    seed_everything(seed)
    model = build_reference_model(
        method, input_dim=1536, dropout=hyperparameters.dropout
    ).to(device)
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=hyperparameters.learning_rate,
        weight_decay=hyperparameters.weight_decay,
    )
    weights = class_weights(train_labels, device)
    loader = make_loader(
        train_ids, train_labels, store, shuffle=True, seed=seed
    )
    for _ in range(epochs):
        train_epoch(
            model,
            method,
            loader,
            optimizer,
            weights,
            hyperparameters,
            device,
        )
    return model


def load_extraction_data(
    extraction_dir: str | Path,
    cohort: pd.DataFrame,
    cohort_id: str,
    *,
    method: str,
) -> tuple[Path, dict[str, Any]]:
    repo_root = Path(__file__).resolve().parents[1]
    directory = require_extraction_dir(extraction_dir, repo_root)
    provenance_path = directory / "extraction.provenance.json"
    manifest_path = directory / "extraction_manifest.csv"
    if not provenance_path.exists() or not manifest_path.exists():
        raise ValidationError("Extraction provenance or manifest is missing")
    provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
    if provenance.get("cohort_id") != cohort_id:
        raise ValidationError("Extraction cohort_id mismatch")
    require_extraction_provenance(provenance, repo_root=repo_root)
    manifest = pd.read_csv(manifest_path)
    expected_ids = set(cohort["patient_id"].astype(str))
    if set(manifest["patient_id"].astype(str)) != expected_ids:
        raise ValidationError("Extraction manifest does not exactly cover cohort")
    if not manifest["status"].eq("complete").all():
        raise ValidationError("Extraction manifest contains incomplete bags")
    if manifest["patient_id"].duplicated().any():
        raise ValidationError("Extraction manifest contains duplicate patients")

    cohort_by_id = cohort.set_index("patient_id")
    errors: list[str] = []
    for row in manifest.itertuples(index=False):
        bag_path = directory / "bags" / f"{row.patient_id}.pt"
        if not bag_path.exists():
            errors.append(f"{row.patient_id}:missing_bag")
            continue
        if sha256_file(bag_path) != row.bag_sha256:
            errors.append(f"{row.patient_id}:bag_sha256_mismatch")
            continue
        payload = torch.load(bag_path, map_location="cpu", weights_only=True)
        cohort_row = cohort_by_id.loc[row.patient_id]
        try:
            validate_bag_payload(
                payload,
                patient_id=row.patient_id,
                slide_uuid=cohort_row["slide_uuid"],
                slide_md5=cohort_row["md5"],
                extraction_id=provenance["extraction_id"],
                stride=TILE_STRIDE,
                max_bag_tiles=MAX_BAG_TILES,
            )
            if method == "CLAM_SB" and len(payload["tile_embeds"]) < 8:
                raise ValueError("CLAM requires at least eight instances")
        except ValueError as exc:
            errors.append(f"{row.patient_id}:{exc}")
    if errors:
        raise ValidationError(
            f"{len(errors)} bags failed validation: {errors[:10]}"
        )
    return directory, provenance


def resolve_device(value: str) -> torch.device:
    if value == "auto":
        value = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(value)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    return device


def evaluate_method_gene(
    method: str,
    gene: str,
    cohort: pd.DataFrame,
    *,
    models_dir: Path,
    run_id: str,
    cohort_id: str,
    extraction_id: str,
    store: BagStore,
    inner_folds: int,
    max_epochs: int,
    patience: int,
    seed: int,
    device: torch.device,
    fold_scheme: str = "random",
    train_positives: int | None = None,
    subsample_seed: int = 0,
) -> tuple[
    tuple[pd.DataFrame, pd.DataFrame, dict[str, Any], list[Path]],
    pd.DataFrame,
]:
    patient_ids = cohort["patient_id"].astype(str).to_numpy()
    fold_column = fold_column_name(gene, fold_scheme)
    labels = cohort[f"{gene}_label"].to_numpy(dtype=int)
    folds = cohort[fold_column].to_numpy(dtype=int)
    oof_probabilities = np.full(len(cohort), np.nan)
    selection_rows: list[dict[str, Any]] = []
    candidate_rows: list[dict[str, Any]] = []
    attention: dict[str, Any] = {}
    checkpoints: list[Path] = []

    for outer_fold in range(5):
        train_indices = np.flatnonzero(folds != outer_fold)
        train_indices = subsample_training_positives(
            train_indices,
            labels,
            patient_ids,
            gene=gene,
            train_positives=train_positives,
            subsample_seed=subsample_seed,
        )
        test_indices = np.flatnonzero(folds == outer_fold)
        outer_seed = seed + 100_000 * (outer_fold + 1)
        selected, epochs, candidates = select_hyperparameters(
            method,
            patient_ids[train_indices],
            labels[train_indices],
            store=store,
            inner_folds=inner_folds,
            max_epochs=max_epochs,
            patience=patience,
            seed=outer_seed,
            device=device,
        )
        for candidate in candidates:
            candidate_rows.append(
                {
                    "gene": gene,
                    "method": method,
                    "outer_fold": outer_fold,
                    **candidate,
                }
            )
        serialized_splits = candidates[0].get("inner_splits")
        if not serialized_splits:
            raise RuntimeError("MIL inner patient assignments were not persisted")
        selected_fields = asdict(selected)
        winner_candidates = [
            candidate
            for candidate in candidates
            if all(
                candidate[field] == value
                for field, value in selected_fields.items()
            )
        ]
        if len(winner_candidates) != 1:
            raise RuntimeError("Winning MIL candidate is not uniquely recorded")
        selected_inner_auc = float(winner_candidates[0]["mean_inner_auc"])
        model = train_full_outer(
            method,
            selected,
            epochs,
            patient_ids[train_indices],
            labels[train_indices],
            store=store,
            seed=outer_seed + 50_000,
            device=device,
        )
        test_loader = make_loader(
            patient_ids[test_indices],
            labels[test_indices],
            store,
            shuffle=False,
            seed=outer_seed,
        )
        probabilities, observed_labels, observed_ids, fold_attention = predict(
            model,
            method,
            test_loader,
            device,
            collect_attention=True,
        )
        if observed_ids != patient_ids[test_indices].tolist():
            raise RuntimeError("Outer-test prediction order changed")
        if not np.array_equal(observed_labels, labels[test_indices]):
            raise RuntimeError("Outer-test labels changed")
        oof_probabilities[test_indices] = probabilities
        for patient_id, values in fold_attention.items():
            values["fold"] = outer_fold
            attention[patient_id] = values

        checkpoint_path = (
            models_dir / f"{gene}_{method}_fold{outer_fold}.pt"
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
            "reference_commit": REFERENCE_COMMITS[method],
            "port_profile": PORT_PROFILE,
            "nystrom_attention_version": (
                importlib.metadata.version("nystrom-attention")
                if method == "TransMIL"
                else None
            ),
            "hyperparameters": asdict(selected),
            "selected_epochs": epochs,
            "inner_splits": serialized_splits,
            "train_patient_ids": patient_ids[train_indices].tolist(),
            "test_patient_ids": patient_ids[test_indices].tolist(),
            "state_dict": {
                key: value.detach().cpu()
                for key, value in model.state_dict().items()
            },
        }
        atomic_torch_save(checkpoint, checkpoint_path)
        checkpoints.append(checkpoint_path)
        selection_rows.append(
            {
                "gene": gene,
                "method": method,
                "outer_fold": outer_fold,
                "fold_scheme": fold_scheme,
                **asdict(selected),
                "selected_epochs": epochs,
                "selected_inner_auc": selected_inner_auc,
                "inner_splits": serialized_splits,
                "n_train": len(train_indices),
                "n_train_positive": int(labels[train_indices].sum()),
                "train_positives_cap": train_positives,
                "n_test": len(test_indices),
                "n_test_positive": int(labels[test_indices].sum()),
            }
        )
        del model, test_loader
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if not np.isfinite(oof_probabilities).all():
        raise RuntimeError(f"Incomplete OOF coverage for {gene}/{method}")
    oof = pd.DataFrame(
        {
            "patient_id": patient_ids,
            "true_label": labels,
            "pred_prob": oof_probabilities,
            "fold": folds,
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
        {"records": attention},
        checkpoints,
    ), pd.DataFrame(candidate_rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--extraction-dir", required=True)
    parser.add_argument("--methods", default=",".join(MIL_METHODS))
    parser.add_argument("--genes", default=",".join(GENES))
    parser.add_argument("--inner-folds", type=int, default=5)
    parser.add_argument("--max-epochs", type=int, default=50)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--bag-cache-size", type=int, default=8)
    parser.add_argument(
        "--fold-scheme",
        choices=("random", "site"),
        default="random",
        help="site uses site-grouped outer folds (site-confound diagnostic)",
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
        "--preflight",
        action="store_true",
        help="Validate GPU and all tile bags without training",
    )
    args = parser.parse_args()

    run_dir, run_manifest = load_run_manifest(args.run_dir)
    repo_root = Path(__file__).resolve().parents[1]
    require_current_code_state(
        run_manifest.get("code", {}),
        repo_root=repo_root,
        label="Run code",
    )
    cohort, cohort_id = load_cohort(
        repo_root / run_manifest["cohort_path"]
    )
    if cohort_id != run_manifest["cohort_id"]:
        raise SystemExit("Run/cohort mismatch")
    methods = tuple(
        item.strip() for item in args.methods.split(",") if item.strip()
    )
    genes = tuple(item.strip() for item in args.genes.split(",") if item.strip())
    unknown_methods = sorted(set(methods) - set(MIL_METHODS))
    unknown_genes = sorted(set(genes) - set(GENES))
    if unknown_methods or unknown_genes:
        raise SystemExit(
            f"Unknown methods={unknown_methods}, genes={unknown_genes}"
        )
    if not 2 <= args.inner_folds <= 5:
        raise SystemExit("--inner-folds must be 2..5")
    device = resolve_device(args.device)
    if device.type != "cuda":
        command = (
            f"python scripts/train_mil.py --run-dir {run_dir} "
            f"--extraction-dir {args.extraction_dir} --device cuda"
        )
        raise SystemExit(
            "EXTERNAL COMPUTE BLOCKER: reference MIL evaluation requires a CUDA "
            f"GPU. Run:\n{command}"
        )

    try:
        validation_method = "CLAM_SB" if "CLAM_SB" in methods else methods[0]
        extraction_dir, provenance = load_extraction_data(
            args.extraction_dir,
            cohort,
            cohort_id,
            method=validation_method,
        )
    except (ValidationError, FileNotFoundError) as exc:
        command = (
            "python scripts/extract_embeddings.py "
            f"--cohort {run_manifest['cohort_path']} "
            f"--output-dir {args.extraction_dir} --resume"
        )
        raise SystemExit(
            f"EXTERNAL DATA BLOCKER: {exc}\nGenerate tile bags with:\n{command}"
        ) from exc
    extraction_id = provenance["extraction_id"]
    require_current_code_state(
        provenance.get("code", {}),
        repo_root=repo_root,
        label="Extraction code",
    )
    if args.preflight:
        print(
            f"MIL preflight passed for {len(cohort)} patients, "
            f"methods={methods}, extraction_id={extraction_id}"
        )
        return

    seed_everything(args.seed)
    store = BagStore(
        extraction_dir / "bags", cache_size=args.bag_cache_size
    )

    # Full-grid runs are eligible for the primary analysis (seed 42 is the
    # publishable profile). Anything else is a diagnostic routed to its own
    # namespace so it can never collide with primary artifacts.
    full_grid = (
        set(genes) == set(GENES)
        and args.inner_folds == 5
        and args.max_epochs == 50
        and args.patience == 10
        and args.fold_scheme == "random"
        and args.train_positives is None
        and device.type == "cuda"
    )
    descriptor_parts: list[str] = []
    if set(genes) != set(GENES):
        descriptor_parts.append("genes-" + "-".join(genes))
    if args.fold_scheme != "random":
        descriptor_parts.append(args.fold_scheme)
    if args.train_positives is not None:
        descriptor_parts.append(
            f"tp{args.train_positives}-s{args.subsample_seed}"
        )
    if args.inner_folds != 5 or args.max_epochs != 50 or args.patience != 10:
        descriptor_parts.append(
            "grid-"
            + stable_json_hash(
                {
                    "inner_folds": args.inner_folds,
                    "max_epochs": args.max_epochs,
                    "patience": args.patience,
                }
            )[:8]
        )
    descriptor = "-".join(descriptor_parts) if descriptor_parts else "primary"
    if full_grid:
        oof_dir = run_dir / "oof"
        models_dir = run_dir / "models"
        attention_dir = run_dir / "attention"
        artifact_prefix = ""
    else:
        namespace = run_dir / "diagnostics" / descriptor
        oof_dir = namespace / "oof"
        models_dir = namespace / "models"
        attention_dir = namespace / "attention"
        artifact_prefix = f"diagnostic:{descriptor}:"
        log.info("Diagnostic profile; writing under %s", namespace)

    completed_methods = set(run_manifest.get("completed_methods", []))
    evaluations = dict(run_manifest.get("evaluations", {}))
    for method in methods:
        all_selections: list[pd.DataFrame] = []
        all_candidates: list[pd.DataFrame] = []
        for gene in genes:
            oof_path = oof_dir / f"{gene}_{method}_oof.csv"
            if oof_path.exists():
                raise SystemExit(f"Refusing to overwrite immutable OOF: {oof_path}")
            log.info("Starting %s/%s", gene, method)
            (
                oof,
                selections,
                attention,
                checkpoints,
            ), candidates = evaluate_method_gene(
                method,
                gene,
                cohort,
                models_dir=models_dir,
                run_id=run_dir.name,
                cohort_id=cohort_id,
                extraction_id=extraction_id,
                store=store,
                inner_folds=args.inner_folds,
                max_epochs=args.max_epochs,
                patience=args.patience,
                seed=args.seed,
                device=device,
                fold_scheme=args.fold_scheme,
                train_positives=args.train_positives,
                subsample_seed=args.subsample_seed,
            )
            atomic_write_csv(oof_path, oof)
            register_artifact(
                run_dir,
                f"{artifact_prefix}oof:{gene}:{method}",
                oof_path,
                metadata={
                    "extraction_id": extraction_id,
                    "reference_commit": REFERENCE_COMMITS[method],
                },
            )
            for checkpoint in checkpoints:
                register_artifact(
                    run_dir,
                    f"{artifact_prefix}checkpoint:{checkpoint.stem}",
                    checkpoint,
                )
            if attention["records"]:
                attention_path = (
                    attention_dir / f"{gene}_{method}_oof_attention.pt"
                )
                atomic_torch_save(
                    {
                        "schema_version": 1,
                        "run_id": run_dir.name,
                        "cohort_id": cohort_id,
                        "gene": gene,
                        "method": method,
                        "attention_kind": "held_out_model_attention",
                        **attention,
                    },
                    attention_path,
                )
                register_artifact(
                    run_dir,
                    f"{artifact_prefix}attention:{gene}:{method}",
                    attention_path,
                )
            all_selections.append(selections)
            all_candidates.append(candidates)

        selection_path = models_dir / f"{method}_selection.csv"
        candidate_path = models_dir / f"{method}_inner_candidates.csv"
        atomic_write_csv(
            selection_path, pd.concat(all_selections, ignore_index=True)
        )
        atomic_write_csv(
            candidate_path, pd.concat(all_candidates, ignore_index=True)
        )
        register_artifact(
            run_dir, f"{artifact_prefix}selection:{method}", selection_path
        )
        register_artifact(
            run_dir, f"{artifact_prefix}candidates:{method}", candidate_path
        )
        nystrom_version = (
            importlib.metadata.version("nystrom-attention")
            if method == "TransMIL"
            else None
        )
        method_full_grid = full_grid and (
            method != "TransMIL" or nystrom_version == "0.0.14"
        )
        publishable = method_full_grid and args.seed == 42
        if method_full_grid:
            completed_methods.add(method)
        profile_key = (
            method if method_full_grid else f"{method}:{descriptor}"
        )
        evaluations[profile_key] = {
            "extraction_id": extraction_id,
            "genes": list(genes),
            "inner_folds": args.inner_folds,
            "max_epochs": args.max_epochs,
            "patience": args.patience,
            "seed": args.seed,
            "device": str(device),
            "fold_scheme": args.fold_scheme,
            "train_positives": args.train_positives,
            "subsample_seed": (
                args.subsample_seed
                if args.train_positives is not None
                else None
            ),
            "reference_commit": REFERENCE_COMMITS[method],
            "port_profile": PORT_PROFILE,
            "nystrom_attention_version": nystrom_version,
            "full_grid": method_full_grid,
            "publishable_profile": publishable,
            "descriptor": descriptor,
        }
        update_run_manifest(
            run_dir,
            {
                "completed_methods": sorted(completed_methods),
                "evaluations": evaluations,
            },
        )
    log.info("Completed requested MIL evaluations")


if __name__ == "__main__":
    main()

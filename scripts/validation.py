#!/usr/bin/env python3
"""Shared provenance and validation for the experiment pipeline.

Every result must live under ``results/<run_id>`` and trace back to one
immutable cohort and one embedding extraction.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd


SCHEMA_VERSION = 1
GENES = ("TP53", "PIK3CA", "NTRK3")
METHODS = ("LongNet", "MeanPool", "AbMIL", "CLAM_SB", "TransMIL")
REDUCTION_CONFIGS = tuple(
    f"{method}_{dimension}"
    for method in ("pca", "umap")
    for dimension in (50, 64, 100, 128, 150, 200)
)
GIGAPATH_COMMIT = "3505f87e197d167522be491bb3f18fb5a08ca584"
GIGAPATH_PATCH = Path(
    "third_party_patches/prov-gigapath-lambda-local-edits.patch"
)
REQUIRED_OOF_COLUMNS = (
    "patient_id",
    "true_label",
    "pred_prob",
    "fold",
    "gene",
    "method",
    "run_id",
    "cohort_id",
    "extraction_id",
)

class ValidationError(RuntimeError):
    """Raised when pipeline data fails validation."""


def utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def sha256_file(path: str | Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def stable_json_hash(value: Any) -> str:
    payload = json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=True
    ).encode("utf-8")
    return sha256_bytes(payload)


def git_state(repo_root: str | Path) -> dict[str, Any]:
    root = Path(repo_root)

    def run(*args: str) -> str:
        try:
            return subprocess.check_output(
                ["git", *args], cwd=root, text=True, stderr=subprocess.DEVNULL
            ).strip()
        except (OSError, subprocess.CalledProcessError):
            return "unknown"

    status = run("status", "--porcelain")
    return {
        "commit": run("rev-parse", "HEAD"),
        "dirty": bool(status and status != "unknown"),
    }


def git_changed_paths(repo_root: str | Path) -> set[str]:
    try:
        output = subprocess.check_output(
            ["git", "status", "--porcelain", "--untracked-files=all"],
            cwd=Path(repo_root),
            text=True,
            stderr=subprocess.DEVNULL,
        )
    except (OSError, subprocess.CalledProcessError) as exc:
        raise ValidationError("Could not inspect the current Git working tree") from exc
    paths: set[str] = set()
    for line in output.splitlines():
        value = line[3:]
        if " -> " in value:
            value = value.rsplit(" -> ", 1)[1]
        paths.add(value.strip('"'))
    return paths


def require_clean_code_state(
    state: dict[str, Any], *, label: str = "code"
) -> None:
    commit = str(state.get("commit", ""))
    if (
        len(commit) not in (40, 64)
        or any(character not in "0123456789abcdef" for character in commit.lower())
    ):
        raise ValidationError(f"{label} provenance lacks an immutable Git commit")
    if state.get("dirty") is not False:
        raise ValidationError(
            f"{label} provenance was captured from a dirty working tree"
        )


def require_current_code_state(
    expected: dict[str, Any],
    *,
    repo_root: str | Path = ".",
    label: str = "Run code",
    allowed_dirty_paths: Iterable[str] = (),
) -> None:
    require_clean_code_state(expected, label=label)
    current = git_state(repo_root)
    current_commit = dict(current)
    current_commit["dirty"] = False
    require_clean_code_state(current_commit, label="Current code")
    if current["commit"] != expected["commit"]:
        raise ValidationError(
            f"Current Git commit differs from recorded {label.lower()}"
        )
    unexpected = git_changed_paths(repo_root) - set(allowed_dirty_paths)
    if unexpected:
        raise ValidationError(
            "Current working tree has unexpected changes: "
            f"{sorted(unexpected)}"
        )


def require_extraction_provenance(
    provenance: dict[str, Any], *, repo_root: str | Path = "."
) -> None:
    if not provenance.get("slide_md5_verified"):
        raise ValidationError("Extraction did not verify source-slide MD5 checksums")
    if not provenance.get("model_weight_hashes_computed"):
        raise ValidationError("Extraction omitted exact model weight hashes")
    require_clean_code_state(
        provenance.get("code", {}), label="Extraction code"
    )

    model = provenance.get("model", {})
    for key in ("tile_model_sha256", "slide_model_sha256"):
        value = str(model.get(key, ""))
        if len(value) != 64 or any(
            character not in "0123456789abcdef"
            for character in value.lower()
        ):
            raise ValidationError(f"Extraction has invalid {key}")

    gigapath = model.get("gigapath", {})
    if gigapath.get("git_commit") != GIGAPATH_COMMIT:
        raise ValidationError("Extraction used the wrong Prov-GigaPath commit")
    if gigapath.get("required_commit") != GIGAPATH_COMMIT:
        raise ValidationError("Extraction lacks the pinned Prov-GigaPath commit")
    if gigapath.get("required_patch") != str(GIGAPATH_PATCH):
        raise ValidationError("Extraction used an unknown Prov-GigaPath patch")
    patch_path = Path(repo_root).resolve() / GIGAPATH_PATCH
    patch_sha256 = sha256_file(patch_path)
    if gigapath.get("required_patch_sha256") != patch_sha256:
        raise ValidationError("Extraction Prov-GigaPath patch hash is invalid")
    if gigapath.get("git_diff_sha256") != patch_sha256:
        raise ValidationError(
            "Installed Prov-GigaPath source does not match the required patch"
        )


def atomic_write_json(path: str | Path, value: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", dir=path.parent, delete=False
    ) as handle:
        json.dump(value, handle, indent=2, sort_keys=True)
        handle.write("\n")
        temporary = Path(handle.name)
    os.replace(temporary, path)


def atomic_write_csv(path: str | Path, frame: pd.DataFrame, **kwargs: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", dir=path.parent, delete=False, newline=""
    ) as handle:
        frame.to_csv(handle, index=False, **kwargs)
        temporary = Path(handle.name)
    os.replace(temporary, path)


def compute_cohort_id(frame: pd.DataFrame) -> str:
    required = ["patient_id", "slide_uuid"]
    required += [f"{gene}_label" for gene in GENES]
    required += [f"{gene}_fold" for gene in GENES]
    missing = sorted(set(required) - set(frame.columns))
    if missing:
        raise ValidationError(f"Cannot hash cohort; missing columns: {missing}")
    records = (
        frame[required]
        .sort_values("patient_id")
        .astype(str)
        .to_dict(orient="records")
    )
    return stable_json_hash(records)[:16]


def validate_cohort(
    frame: pd.DataFrame,
    *,
    expected_n: int | None = None,
    expected_triple_wt: int | None = None,
) -> str:
    required = {
        "patient_id",
        "slide_uuid",
        "filename",
        "cohort_name",
        "included",
        "exclusion_reason",
    }
    required.update(f"{gene}_label" for gene in GENES)
    required.update(f"{gene}_fold" for gene in GENES)
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValidationError(f"Cohort missing columns: {missing}")

    if frame.empty:
        raise ValidationError("Cohort is empty")
    if frame["patient_id"].isna().any() or frame["patient_id"].duplicated().any():
        raise ValidationError("Cohort must contain one unique patient_id per row")
    if frame["slide_uuid"].isna().any() or frame["slide_uuid"].duplicated().any():
        raise ValidationError("Cohort must contain one unique slide_uuid per row")
    if frame["filename"].isna().any() or frame["filename"].duplicated().any():
        raise ValidationError("Cohort must contain one unique filename per row")
    if not frame["patient_id"].astype(str).str.match(r"^TCGA-[A-Z0-9]{2}-[A-Z0-9]{4}$").all():
        raise ValidationError("One or more patient IDs are not valid TCGA case barcodes")
    if not frame["included"].map(
        lambda value: value is True or str(value).lower() == "true"
    ).all():
        raise ValidationError("Analysis cohort contains excluded rows")
    if frame["exclusion_reason"].fillna("").astype(str).str.strip().ne("").any():
        raise ValidationError("Included cohort rows must not have an exclusion reason")

    for gene in GENES:
        labels = frame[f"{gene}_label"]
        folds = frame[f"{gene}_fold"]
        if labels.isna().any() or not labels.isin([0, 1]).all():
            raise ValidationError(f"{gene} labels must be complete binary values")
        if folds.isna().any() or not folds.isin(range(5)).all():
            raise ValidationError(f"{gene} folds must be complete integers 0..4")
        fold_table = pd.crosstab(folds, labels)
        if set(fold_table.index) != set(range(5)) or set(fold_table.columns) != {0, 1}:
            raise ValidationError(f"{gene} folds are not five-fold stratified partitions")

    if expected_n is not None and len(frame) != expected_n:
        raise ValidationError(f"Expected {expected_n} patients, found {len(frame)}")

    triple_wt = (
        frame[[f"{gene}_label" for gene in GENES]].sum(axis=1).eq(0).sum()
    )
    if expected_triple_wt is not None and triple_wt != expected_triple_wt:
        raise ValidationError(
            f"Expected {expected_triple_wt} triple-WT controls, found {triple_wt}"
        )

    cohort_id = compute_cohort_id(frame)
    if "cohort_id" in frame.columns:
        observed = set(frame["cohort_id"].astype(str))
        if observed != {cohort_id}:
            raise ValidationError(
                f"Cohort ID mismatch: expected {cohort_id}, found {sorted(observed)}"
            )
    return cohort_id


def load_cohort(
    path: str | Path,
    *,
    expected_n: int | None = None,
    expected_triple_wt: int | None = None,
) -> tuple[pd.DataFrame, str]:
    path = Path(path)
    if not path.exists():
        raise ValidationError(f"Cohort does not exist: {path}")
    frame = pd.read_csv(path)
    cohort_id = validate_cohort(
        frame,
        expected_n=expected_n,
        expected_triple_wt=expected_triple_wt,
    )
    return frame, cohort_id


def require_extraction_dir(
    path: str | Path, repo_root: str | Path = "."
) -> Path:
    root = Path(repo_root).resolve()
    resolved = Path(path).resolve()
    try:
        relative = resolved.relative_to(root)
    except ValueError as exc:
        raise ValidationError(f"Extraction is outside repository: {resolved}") from exc
    if len(relative.parts) != 3 or relative.parts[:2] != ("data", "processed"):
        raise ValidationError("Extraction must be data/processed/<extraction_id>")
    return resolved


def validate_extraction(
    extraction_id: str,
    *,
    cohort: pd.DataFrame,
    cohort_id: str,
    repo_root: str | Path = ".",
) -> dict[str, Any]:
    root = Path(repo_root).resolve()
    directory = require_extraction_dir(root / "data" / "processed" / extraction_id, root)
    provenance_path = directory / "extraction.provenance.json"
    manifest_path = directory / "extraction_manifest.csv"
    if not provenance_path.is_file() or not manifest_path.is_file():
        raise ValidationError(
            "Extraction provenance or manifest is missing"
        )
    provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
    if provenance.get("extraction_id") != extraction_id:
        raise ValidationError("Extraction ID mismatch")
    if provenance.get("cohort_id") != cohort_id:
        raise ValidationError("Extraction cohort ID mismatch")
    if provenance.get("n_patients") != len(cohort):
        raise ValidationError("Extraction patient count mismatch")
    require_extraction_provenance(provenance, repo_root=root)

    artifacts = provenance.get("artifacts", {})
    required_files = {
        "manifest_sha256": manifest_path,
        "longnet_sha256": directory / "LongNet_embeddings.csv",
        "meanpool_sha256": directory / "MeanPool_embeddings.csv",
    }
    for key, path in required_files.items():
        if not path.is_file() or artifacts.get(key) != sha256_file(path):
            raise ValidationError(f"Extraction artifact mismatch: {key}")

    manifest = pd.read_csv(manifest_path)
    required_columns = {
        "patient_id",
        "bag_path",
        "bag_sha256",
        "status",
    }
    if not required_columns <= set(manifest):
        raise ValidationError("Extraction manifest has invalid schema")
    if manifest["patient_id"].duplicated().any():
        raise ValidationError("Extraction manifest duplicates patients")
    expected_ids = set(cohort["patient_id"].astype(str))
    if set(manifest["patient_id"].astype(str)) != expected_ids:
        raise ValidationError(
            "Extraction manifest does not exactly cover cohort"
        )
    if not manifest["status"].eq("complete").all():
        raise ValidationError("Extraction manifest is incomplete")
    for row in manifest.itertuples(index=False):
        bag_path = (root / str(row.bag_path)).resolve()
        expected_path = directory / "bags" / f"{row.patient_id}.pt"
        if bag_path != expected_path or not bag_path.is_file():
            raise ValidationError(
                f"Bag path is invalid: {row.patient_id}"
            )
        if sha256_file(bag_path) != str(row.bag_sha256):
            raise ValidationError(
                f"Bag checksum mismatch: {row.patient_id}"
            )
    return provenance


def require_run_dir(path: str | Path, repo_root: str | Path = ".") -> Path:
    root = Path(repo_root).resolve()
    resolved = Path(path).resolve()
    expected_parent = (root / "results").resolve()
    if resolved.parent != expected_parent:
        raise ValidationError(
            f"Run directory must be results/<run_id>, received {resolved}"
        )
    if not resolved.name or resolved.name.startswith("."):
        raise ValidationError("Run ID must be a non-hidden directory name")
    return resolved


def create_run(
    run_dir: str | Path,
    cohort_path: str | Path,
    *,
    repo_root: str | Path = ".",
    description: str = "",
) -> dict[str, Any]:
    root = Path(repo_root).resolve()
    run_dir = require_run_dir(run_dir, root)
    cohort_path = Path(cohort_path).resolve()
    cohort, cohort_id = load_cohort(cohort_path)
    run_dir.mkdir(parents=True, exist_ok=False)
    for child in ("oof", "models", "metrics", "figures", "logs"):
        (run_dir / child).mkdir()
    state = git_state(root)
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "run_id": run_dir.name,
        "description": description,
        "status": "draft",
        "created_at": utc_now(),
        "cohort_id": cohort_id,
        "cohort_path": str(cohort_path.relative_to(root)),
        "cohort_sha256": sha256_file(cohort_path),
        "n_patients": len(cohort),
        "genes": list(GENES),
        "expected_methods": list(METHODS),
        "completed_methods": [],
        "code": state,
        "artifacts": {},
    }
    atomic_write_json(run_dir / "manifest.json", manifest)
    return manifest


def load_run_manifest(
    run_dir: str | Path, repo_root: str | Path = "."
) -> tuple[Path, dict[str, Any]]:
    run_dir = require_run_dir(run_dir, repo_root)
    manifest_path = run_dir / "manifest.json"
    if not manifest_path.exists():
        raise ValidationError(f"Run manifest is missing: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("schema_version") != SCHEMA_VERSION:
        raise ValidationError(
            f"Unsupported run schema {manifest.get('schema_version')}; "
            f"expected {SCHEMA_VERSION}"
        )
    if manifest.get("run_id") != run_dir.name:
        raise ValidationError("Manifest run_id does not match directory name")
    return run_dir, manifest


def update_run_manifest(
    run_dir: str | Path,
    updates: dict[str, Any],
    repo_root: str | Path = ".",
) -> dict[str, Any]:
    run_dir, manifest = load_run_manifest(run_dir, repo_root)
    manifest.update(updates)
    manifest["updated_at"] = utc_now()
    atomic_write_json(run_dir / "manifest.json", manifest)
    return manifest


def register_artifact(
    run_dir: str | Path,
    logical_name: str,
    artifact_path: str | Path,
    *,
    metadata: dict[str, Any] | None = None,
    repo_root: str | Path = ".",
) -> dict[str, Any]:
    run_dir, manifest = load_run_manifest(run_dir, repo_root)
    path = Path(artifact_path).resolve()
    try:
        relative = path.relative_to(run_dir)
    except ValueError as exc:
        raise ValidationError(f"Artifact is outside its run: {path}") from exc
    if not path.is_file():
        raise ValidationError(f"Artifact does not exist: {path}")
    record = {
        "path": str(relative),
        "sha256": sha256_file(path),
        "size_bytes": path.stat().st_size,
    }
    if metadata:
        record["metadata"] = metadata
    manifest.setdefault("artifacts", {})[logical_name] = record
    manifest["updated_at"] = utc_now()
    atomic_write_json(run_dir / "manifest.json", manifest)
    return record


def validate_oof_frame(
    frame: pd.DataFrame,
    *,
    cohort: pd.DataFrame,
    cohort_id: str,
    run_id: str,
    gene: str,
    method: str,
    require_complete: bool = True,
) -> None:
    missing = sorted(set(REQUIRED_OOF_COLUMNS) - set(frame.columns))
    if missing:
        raise ValidationError(f"{gene}/{method} OOF missing columns: {missing}")
    if frame.empty:
        raise ValidationError(f"{gene}/{method} OOF is empty")
    if frame["patient_id"].isna().any() or frame["patient_id"].duplicated().any():
        raise ValidationError(f"{gene}/{method} OOF patient IDs are null or duplicated")
    if set(frame["gene"].astype(str)) != {gene}:
        raise ValidationError(f"{gene}/{method} OOF gene metadata mismatch")
    if set(frame["method"].astype(str)) != {method}:
        raise ValidationError(f"{gene}/{method} OOF method metadata mismatch")
    if set(frame["run_id"].astype(str)) != {run_id}:
        raise ValidationError(f"{gene}/{method} OOF run_id mismatch")
    if set(frame["cohort_id"].astype(str)) != {cohort_id}:
        raise ValidationError(f"{gene}/{method} OOF cohort_id mismatch")
    extraction_ids = set(frame["extraction_id"].dropna().astype(str))
    if len(extraction_ids) != 1 or frame["extraction_id"].isna().any():
        raise ValidationError(
            f"{gene}/{method} OOF must contain one extraction_id"
        )
    if frame["true_label"].isna().any() or not frame["true_label"].isin([0, 1]).all():
        raise ValidationError(f"{gene}/{method} OOF labels are not complete binary values")
    if frame["fold"].isna().any() or not frame["fold"].isin(range(5)).all():
        raise ValidationError(f"{gene}/{method} OOF folds are not complete 0..4 values")
    probabilities = pd.to_numeric(frame["pred_prob"], errors="coerce").to_numpy()
    if not np.isfinite(probabilities).all() or ((probabilities < 0) | (probabilities > 1)).any():
        raise ValidationError(f"{gene}/{method} probabilities must be finite in [0, 1]")

    expected = cohort[
        ["patient_id", f"{gene}_label", f"{gene}_fold"]
    ].rename(
        columns={
            f"{gene}_label": "expected_label",
            f"{gene}_fold": "expected_fold",
        }
    )
    observed_ids = set(frame["patient_id"].astype(str))
    expected_ids = set(expected["patient_id"].astype(str))
    if require_complete and observed_ids != expected_ids:
        missing_ids = sorted(expected_ids - observed_ids)
        extra_ids = sorted(observed_ids - expected_ids)
        raise ValidationError(
            f"{gene}/{method} OOF cohort mismatch: "
            f"{len(missing_ids)} missing, {len(extra_ids)} extra"
        )
    merged = frame.merge(expected, on="patient_id", how="left", validate="one_to_one")
    if merged["expected_label"].isna().any():
        raise ValidationError(f"{gene}/{method} OOF contains unknown patients")
    if not (merged["true_label"].astype(int) == merged["expected_label"].astype(int)).all():
        raise ValidationError(f"{gene}/{method} OOF labels disagree with cohort")
    if not (merged["fold"].astype(int) == merged["expected_fold"].astype(int)).all():
        raise ValidationError(f"{gene}/{method} OOF folds disagree with cohort")


def validate_registered_artifact(
    run_dir: Path,
    manifest: dict[str, Any],
    logical_name: str,
    *,
    expected_path: Path | None = None,
) -> Path:
    record = manifest.get("artifacts", {}).get(logical_name)
    if not isinstance(record, dict):
        raise ValidationError(f"Artifact is not registered: {logical_name}")
    path = (run_dir / str(record.get("path", ""))).resolve()
    try:
        path.relative_to(run_dir)
    except ValueError as exc:
        raise ValidationError(
            f"Registered artifact escapes run: {logical_name}"
        ) from exc
    if expected_path is not None and path != expected_path.resolve():
        raise ValidationError(f"Artifact path mismatch: {logical_name}")
    if not path.is_file():
        raise ValidationError(f"Registered artifact is missing: {logical_name}")
    if record.get("sha256") != sha256_file(path):
        raise ValidationError(f"Artifact checksum mismatch: {logical_name}")
    if record.get("size_bytes") != path.stat().st_size:
        raise ValidationError(f"Artifact size mismatch: {logical_name}")
    return path


def require_publishable_evaluations(
    manifest: dict[str, Any], methods: Iterable[str]
) -> str:
    evaluations = manifest.get("evaluations", {})
    completed = set(manifest.get("completed_methods", []))
    extraction_ids: set[str] = set()
    for method in methods:
        if method not in completed:
            raise ValidationError(f"Method is not marked complete: {method}")
        profile = evaluations.get(method)
        if not isinstance(profile, dict):
            raise ValidationError(f"Evaluation profile is missing: {method}")
        if profile.get("publishable_profile") is not True:
            raise ValidationError(f"Evaluation is not publishable: {method}")
        if set(profile.get("genes", [])) != set(GENES):
            raise ValidationError(f"Evaluation gene profile mismatch: {method}")
        if profile.get("inner_folds") != 5 or profile.get("seed") != 42:
            raise ValidationError(f"Evaluation CV profile mismatch: {method}")
        extraction_id = str(profile.get("extraction_id", ""))
        if not extraction_id:
            raise ValidationError(f"Evaluation extraction_id is missing: {method}")
        extraction_ids.add(extraction_id)

        if method in ("LongNet", "MeanPool"):
            from classical_models import model_specs

            expected_models = {spec.name for spec in model_specs()}
            if set(profile.get("reductions", [])) != set(REDUCTION_CONFIGS):
                raise ValidationError(
                    f"Classical reduction profile mismatch: {method}"
                )
            if set(profile.get("models", [])) != expected_models:
                raise ValidationError(f"Classical model profile mismatch: {method}")
        else:
            from mil_models import PORT_PROFILE, REFERENCE_COMMITS

            if profile.get("max_epochs") != 50 or profile.get("patience") != 10:
                raise ValidationError(f"MIL training profile mismatch: {method}")
            if profile.get("reference_commit") != REFERENCE_COMMITS[method]:
                raise ValidationError(f"MIL reference commit mismatch: {method}")
            if profile.get("port_profile") != PORT_PROFILE:
                raise ValidationError(f"MIL feature-port profile mismatch: {method}")
            if not str(profile.get("device", "")).startswith("cuda"):
                raise ValidationError(f"MIL did not run on CUDA: {method}")
            if (
                method == "TransMIL"
                and profile.get("nystrom_attention_version") != "0.0.14"
            ):
                raise ValidationError(
                    "TransMIL nystrom-attention version mismatch"
                )
    if len(extraction_ids) != 1:
        raise ValidationError(
            "Methods do not share exactly one extraction_id"
        )
    return next(iter(extraction_ids))


def validate_run(
    run_dir: str | Path,
    *,
    required_methods: Iterable[str] = METHODS,
    required_genes: Iterable[str] = GENES,
    repo_root: str | Path = ".",
    allow_draft: bool = False,
) -> dict[str, Any]:
    root = Path(repo_root).resolve()
    run_dir, manifest = load_run_manifest(run_dir, root)
    cohort_path = root / manifest["cohort_path"]
    if sha256_file(cohort_path) != manifest.get("cohort_sha256"):
        raise ValidationError("Cohort file changed after run creation")
    cohort, cohort_id = load_cohort(cohort_path)
    if cohort_id != manifest.get("cohort_id"):
        raise ValidationError("Run manifest cohort_id is invalid")

    methods = tuple(required_methods)
    genes = tuple(required_genes)
    unknown_methods = sorted(set(methods) - set(METHODS))
    unknown_genes = sorted(set(genes) - set(GENES))
    if unknown_methods or unknown_genes:
        raise ValidationError(
            f"Unknown methods={unknown_methods}, genes={unknown_genes}"
        )
    profile_extraction_id = require_publishable_evaluations(manifest, methods)
    extraction_provenance = validate_extraction(
        profile_extraction_id,
        cohort=cohort,
        cohort_id=cohort_id,
        repo_root=root,
    )
    if (
        extraction_provenance.get("code", {}).get("commit")
        != manifest.get("code", {}).get("commit")
    ):
        raise ValidationError(
            "Extraction and run were created from different Git commits"
        )

    validated: list[str] = []
    observed_extraction_ids: set[str] = set()
    for gene in genes:
        for method in methods:
            path = run_dir / "oof" / f"{gene}_{method}_oof.csv"
            if not path.exists():
                raise ValidationError(f"Required OOF artifact is missing: {path}")
            frame = pd.read_csv(path)
            validate_oof_frame(
                frame,
                cohort=cohort,
                cohort_id=cohort_id,
                run_id=run_dir.name,
                gene=gene,
                method=method,
            )
            observed_extraction_ids.update(
                frame["extraction_id"].astype(str).unique()
            )
            logical_name = f"oof:{gene}:{method}"
            validate_registered_artifact(
                run_dir,
                manifest,
                logical_name,
                expected_path=path,
            )
            validated.append(logical_name)

    if observed_extraction_ids != {profile_extraction_id}:
        raise ValidationError(
            "OOF extraction_id does not match evaluation profiles"
        )
    for method in methods:
        expected_tables = {
            "selection": run_dir / "models" / f"{method}_selection.csv",
            "candidates": (
                run_dir / "models" / f"{method}_inner_candidates.csv"
            ),
        }
        for category, expected_path in expected_tables.items():
            logical_name = f"{category}:{method}"
            validate_registered_artifact(
                run_dir,
                manifest,
                logical_name,
                expected_path=expected_path,
            )
            validated.append(logical_name)
        if method in ("LongNet", "MeanPool"):
            logical_name = f"failures:{method}"
            validate_registered_artifact(
                run_dir,
                manifest,
                logical_name,
                expected_path=(
                    run_dir
                    / "logs"
                    / f"{method}_candidate_failures.csv"
                ),
            )
            validated.append(logical_name)
        extension = "joblib" if method in ("LongNet", "MeanPool") else "pt"
        for gene in genes:
            for fold in range(5):
                stem = f"{gene}_{method}_fold{fold}"
                logical_name = f"checkpoint:{stem}"
                expected_path = run_dir / "models" / f"{stem}.{extension}"
                validate_registered_artifact(
                    run_dir,
                    manifest,
                    logical_name,
                    expected_path=expected_path,
                )
                validated.append(logical_name)

    if not allow_draft and manifest.get("status") != "complete":
        raise ValidationError(
            f"Run status is {manifest.get('status')!r}, not 'complete'"
        )
    if not allow_draft:
        require_clean_code_state(manifest.get("code", {}), label="Run code")
        require_current_code_state(
            manifest.get("code", {}),
            repo_root=root,
            label="Run code",
            allowed_dirty_paths=("poster/validated_results.tex",),
        )
    return {
        "run_id": run_dir.name,
        "cohort_id": cohort_id,
        "n_patients": len(cohort),
        "validated_artifacts": validated,
        "status": manifest.get("status"),
    }

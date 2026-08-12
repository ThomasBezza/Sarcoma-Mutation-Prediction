#!/usr/bin/env python3
"""Build the 343- and 471-patient TCGA-LUAD datasets."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from validation import (
    GENES,
    atomic_write_csv,
    atomic_write_json,
    compute_cohort_id,
    sha256_file,
    utc_now,
    validate_cohort,
)


def load_patient_ids(path: str | Path) -> list[str]:
    frame = pd.read_csv(path)
    candidates = [column for column in ("patient_id", "slide_id") if column in frame]
    if len(candidates) != 1:
        raise ValueError(
            f"{path} must contain exactly one of patient_id or slide_id"
        )
    ids = frame[candidates[0]].astype(str).tolist()
    if len(ids) != len(set(ids)):
        raise ValueError("Patient list contains duplicates")
    return sorted(ids)


def validate_label_table(frame: pd.DataFrame) -> pd.DataFrame:
    required = {"patient_id"}
    required.update(GENES)
    required.update(f"{gene}_profiled" for gene in GENES)
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"Mutation label table missing columns: {missing}")
    if frame["patient_id"].isna().any() or frame["patient_id"].duplicated().any():
        raise ValueError("Mutation labels require unique non-null patient IDs")
    for gene in GENES:
        if not frame[f"{gene}_profiled"].astype(bool).all():
            raise ValueError(f"Mutation table contains unprofiled {gene} patients")
        if frame[gene].isna().any() or not frame[gene].isin([0, 1]).all():
            raise ValueError(f"{gene} labels are not complete binary values")
    return frame.copy()


def validate_slide_table(frame: pd.DataFrame) -> pd.DataFrame:
    required = {
        "patient_id",
        "slide_uuid",
        "filename",
        "md5",
        "size",
        "state",
        "sample_type",
        "preservation_method",
    }
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"Selected slide table missing columns: {missing}")
    if frame["patient_id"].isna().any() or frame["patient_id"].duplicated().any():
        raise ValueError("Selected slide table violates one-patient/one-slide")
    if frame["slide_uuid"].isna().any() or frame["slide_uuid"].duplicated().any():
        raise ValueError("Selected slide UUIDs must be unique and non-null")
    if not frame["sample_type"].eq("Primary Tumor").all():
        raise ValueError("Selected slide table contains a non-primary sample")
    if not frame["preservation_method"].eq("FFPE").all():
        raise ValueError("Selected slide table contains a non-FFPE sample")
    return frame.copy()


def assign_gene_folds(
    frame: pd.DataFrame,
    *,
    n_splits: int,
    seed: int,
    fixed_folds: pd.DataFrame | None = None,
) -> pd.DataFrame:
    output = frame.sort_values("patient_id").reset_index(drop=True).copy()
    fixed = None
    if fixed_folds is not None:
        required = {"patient_id"} | {f"{gene}_fold" for gene in GENES}
        missing = sorted(required - set(fixed_folds))
        if missing:
            raise ValueError(f"Fixed fold table is missing columns: {missing}")
        if fixed_folds["patient_id"].duplicated().any():
            raise ValueError("Fixed fold table contains duplicate patients")
        unknown = set(fixed_folds["patient_id"]) - set(output["patient_id"])
        if unknown:
            raise ValueError(
                f"Fixed fold table contains unknown patients: {sorted(unknown)}"
            )
        fixed = fixed_folds.set_index("patient_id")

    for gene_index, gene in enumerate(GENES):
        labels = output[f"{gene}_label"].astype(int).to_numpy()
        if min(int((labels == 0).sum()), int((labels == 1).sum())) < n_splits:
            raise ValueError(f"{gene} has too few samples for {n_splits} folds")
        fold_ids = pd.Series(-1, index=output.index, dtype=int)
        if fixed is None:
            splitter = StratifiedKFold(
                n_splits=n_splits, shuffle=True, random_state=seed
            )
            for fold, (_, test_index) in enumerate(
                splitter.split(output["patient_id"], labels)
            ):
                fold_ids.iloc[test_index] = fold
        else:
            fixed_values = output["patient_id"].map(fixed[f"{gene}_fold"])
            fixed_mask = fixed_values.notna()
            fold_ids.loc[fixed_mask] = fixed_values.loc[fixed_mask].astype(int)
            if not fold_ids.loc[fixed_mask].isin(range(n_splits)).all():
                raise ValueError(f"Fixed {gene} folds are outside 0..{n_splits - 1}")

            rng = np.random.default_rng(seed + gene_index)
            for label in (0, 1):
                unassigned = np.flatnonzero(
                    (labels == label) & (fold_ids.to_numpy() < 0)
                )
                unassigned = rng.permutation(unassigned)
                for index in unassigned:
                    label_counts = [
                        int(
                            (
                                (fold_ids.to_numpy() == fold)
                                & (labels == label)
                            ).sum()
                        )
                        for fold in range(n_splits)
                    ]
                    total_counts = [
                        int((fold_ids.to_numpy() == fold).sum())
                        for fold in range(n_splits)
                    ]
                    selected_fold = min(
                        range(n_splits),
                        key=lambda fold: (
                            label_counts[fold],
                            total_counts[fold],
                            fold,
                        ),
                    )
                    fold_ids.iloc[index] = selected_fold
        if (fold_ids < 0).any():
            raise RuntimeError(f"Failed to assign every {gene} fold")
        output[f"{gene}_fold"] = fold_ids
    return output


def build_cohort(
    merged: pd.DataFrame,
    patient_ids: set[str],
    *,
    cohort_name: str,
    fold_seed: int,
    fixed_folds: pd.DataFrame | None = None,
) -> pd.DataFrame:
    cohort = merged[merged["patient_id"].isin(patient_ids)].copy()
    missing = sorted(patient_ids - set(cohort["patient_id"]))
    if missing:
        raise ValueError(
            f"{cohort_name} is missing {len(missing)} patients: {missing[:10]}"
        )
    if cohort["slide_uuid"].isna().any():
        missing_slide = cohort.loc[
            cohort["slide_uuid"].isna(), "patient_id"
        ].tolist()
        raise ValueError(
            f"{cohort_name} contains patients without selected slides: {missing_slide}"
        )
    rename = {gene: f"{gene}_label" for gene in GENES}
    cohort = cohort.rename(columns=rename)
    cohort["cohort_name"] = cohort_name
    cohort["included"] = True
    cohort["exclusion_reason"] = ""
    cohort["slide_path"] = cohort["filename"].map(
        lambda filename: f"data/slides/{filename}"
    )
    cohort["fold_seed"] = fold_seed
    cohort["label_source"] = "cBioPortal:luad_tcga_pan_can_atlas_2018"
    cohort["slide_source"] = "GDC:TCGA-LUAD:Diagnostic Slide:Primary Tumor:FFPE"
    keep = [
        "patient_id",
        "slide_uuid",
        "filename",
        "slide_path",
        "md5",
        "size",
        "state",
        "sample_type",
        "preservation_method",
        "cohort_name",
        "included",
        "exclusion_reason",
        "label_source",
        "slide_source",
        "fold_seed",
    ]
    keep += [f"{gene}_label" for gene in GENES]
    cohort = assign_gene_folds(
        cohort[keep],
        n_splits=5,
        seed=fold_seed,
        fixed_folds=fixed_folds,
    )
    cohort_id = compute_cohort_id(cohort)
    cohort.insert(0, "cohort_id", cohort_id)
    return cohort


def make_audit_table(
    merged: pd.DataFrame,
    cohort_343_ids: set[str],
    cohort_471_ids: set[str],
) -> pd.DataFrame:
    audit = merged.copy()
    audit["in_cohort_343"] = audit["patient_id"].isin(cohort_343_ids)
    audit["in_cohort_471"] = audit["patient_id"].isin(cohort_471_ids)

    def reason(row: pd.Series) -> str:
        if pd.isna(row["slide_uuid"]):
            return "no_primary_ffpe_diagnostic_slide"
        if not row["in_cohort_343"]:
            return "not_in_cohort_343_patient_list"
        return ""

    audit["cohort_343_exclusion_reason"] = audit.apply(reason, axis=1)
    audit["cohort_471_exclusion_reason"] = audit["slide_uuid"].map(
        lambda value: "no_primary_ffpe_diagnostic_slide"
        if pd.isna(value)
        else ""
    )
    return audit.sort_values("patient_id").reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mutations",
        default="data/mutations/labels.csv",
    )
    parser.add_argument(
        "--slides",
        default="data/slides/selected.csv",
    )
    parser.add_argument(
        "--patients-343",
        default="data/cohorts/patients_343.csv",
    )
    parser.add_argument(
        "--cohort-343-output",
        default="data/cohorts/cohort_343.csv",
    )
    parser.add_argument(
        "--cohort-471-output",
        default="data/cohorts/cohort_471.csv",
    )
    parser.add_argument(
        "--audit-output",
        default="data/cohorts/audit.csv",
    )
    parser.add_argument(
        "--provenance-output",
        default="data/cohorts/provenance.json",
    )
    parser.add_argument("--fold-seed", type=int, default=42)
    args = parser.parse_args()

    mutations_path = Path(args.mutations)
    slides_path = Path(args.slides)
    patients_343_path = Path(args.patients_343)
    labels = validate_label_table(pd.read_csv(mutations_path))
    slides = validate_slide_table(pd.read_csv(slides_path))
    cohort_343_ids = set(load_patient_ids(patients_343_path))

    merged = labels.merge(
        slides,
        on="patient_id",
        how="left",
        validate="one_to_one",
    )
    cohort_471_ids = set(merged.loc[merged["slide_uuid"].notna(), "patient_id"])
    cohort_343 = build_cohort(
        merged,
        cohort_343_ids,
        cohort_name="cohort_343",
        fold_seed=args.fold_seed,
    )
    cohort_471 = build_cohort(
        merged,
        cohort_471_ids,
        cohort_name="cohort_471",
        fold_seed=args.fold_seed,
        fixed_folds=cohort_343,
    )
    cohort_343_id = validate_cohort(
        cohort_343, expected_n=343, expected_triple_wt=109
    )
    cohort_471_id = validate_cohort(cohort_471, expected_n=471)

    expected_343_counts = {"TP53": 214, "PIK3CA": 27, "NTRK3": 39}
    observed_343_counts = {
        gene: int(cohort_343[f"{gene}_label"].sum()) for gene in GENES
    }
    if observed_343_counts != expected_343_counts:
        raise ValueError(
            "Cohort 343 label counts changed: "
            f"expected {expected_343_counts}, found {observed_343_counts}"
        )
    expected_471_counts = {"TP53": 245, "PIK3CA": 27, "NTRK3": 39}
    observed_471_counts = {
        gene: int(cohort_471[f"{gene}_label"].sum()) for gene in GENES
    }
    if observed_471_counts != expected_471_counts:
        raise ValueError(
            "Cohort 471 label counts changed: "
            f"expected {expected_471_counts}, found {observed_471_counts}"
        )

    audit = make_audit_table(merged, cohort_343_ids, cohort_471_ids)
    atomic_write_csv(args.cohort_343_output, cohort_343)
    atomic_write_csv(args.cohort_471_output, cohort_471)
    atomic_write_csv(args.audit_output, audit)
    provenance = {
        "schema_version": 1,
        "created_at": utc_now(),
        "fold_seed": args.fold_seed,
        "fold_strategy": (
            "cohort_343 uses stratified 5-fold splits; cohort_471 preserves "
            "those splits and balances added patients"
        ),
        "cohort_471_preserves_cohort_343_folds": True,
        "cohort_343": {
            "cohort_id": cohort_343_id,
            "n": len(cohort_343),
            "positive_counts": observed_343_counts,
            "triple_wt": int(
                cohort_343[[f"{gene}_label" for gene in GENES]]
                .sum(axis=1)
                .eq(0)
                .sum()
            ),
            "sha256": sha256_file(args.cohort_343_output),
        },
        "cohort_471": {
            "cohort_id": cohort_471_id,
            "n": len(cohort_471),
            "positive_counts": observed_471_counts,
            "sha256": sha256_file(args.cohort_471_output),
        },
        "sources": {
            "mutations": {
                "path": str(mutations_path),
                "sha256": sha256_file(mutations_path),
            },
            "slides": {
                "path": str(slides_path),
                "sha256": sha256_file(slides_path),
            },
            "patients_343": {
                "path": str(patients_343_path),
                "sha256": sha256_file(patients_343_path),
            },
        },
        "audit_sha256": sha256_file(args.audit_output),
    }
    atomic_write_json(args.provenance_output, provenance)
    print(json.dumps(provenance, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

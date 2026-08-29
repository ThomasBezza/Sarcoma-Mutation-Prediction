#!/usr/bin/env python3
"""Build the 335- and 462-patient TCGA-LUAD datasets.

The 335 cohort is the June-21 343-patient matched set minus eight slides
that carry no resolution metadata (downscaled derivatives whose scale is
unverifiable, listed in data/slides/excluded_no_mpp.csv); the 462 cohort
is every labeled patient with a usable slide under the same exclusion.
Besides the primary stratified random folds, every cohort carries
site-grouped folds (no TCGA tissue source site spans two folds) for the
site-confound analysis, and the provenance records chi-square tests of
label balance for every exclusion step. When EGFR/STK11 sanity labels
exist, a cohort-bound sanity table is emitted as well.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency
from sklearn.model_selection import StratifiedKFold

from validation import (
    GENES,
    SANITY_GENES,
    atomic_write_csv,
    atomic_write_json,
    compute_cohort_id,
    load_sanity_table,
    sha256_file,
    tissue_source_site,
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


def load_no_mpp_exclusions(path: str | Path) -> tuple[set[str], pd.DataFrame]:
    """Load slides excluded because their physical scale is unverifiable."""
    frame = pd.read_csv(path)
    required = {"patient_id", "slide_uuid", "reason", "evidence"}
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"No-MPP exclusion table missing columns: {missing}")
    if frame["patient_id"].isna().any() or frame["patient_id"].duplicated().any():
        raise ValueError("No-MPP exclusion table requires unique patient IDs")
    if frame["reason"].isna().any() or (frame["reason"] == "").any():
        raise ValueError("No-MPP exclusion table has empty reasons")
    return set(frame["patient_id"].astype(str)), frame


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


def site_grouped_folds(
    labels: np.ndarray,
    sites: np.ndarray,
    *,
    n_splits: int,
    fixed_site_to_fold: dict[str, int] | None = None,
) -> np.ndarray:
    """Assign whole sites to folds, balancing positives then patients.

    The assignment is a deterministic greedy pass over sites ordered by
    descending positive count, descending size, then site code. When a fixed
    site-to-fold map is given (471 preserving 343), those sites keep their
    folds and only new sites are placed.
    """
    labels = np.asarray(labels, dtype=int)
    sites = np.asarray(sites, dtype=str)
    fold_ids = np.full(len(labels), -1, dtype=int)
    fixed = dict(fixed_site_to_fold or {})
    for site, fold in fixed.items():
        fold_ids[sites == site] = fold

    summaries = []
    for site in np.unique(sites):
        if site in fixed:
            continue
        members = sites == site
        summaries.append(
            (int(labels[members].sum()), int(members.sum()), site)
        )
    summaries.sort(key=lambda item: (-item[0], -item[1], item[2]))
    for site_positives, site_total, site in summaries:
        positive_counts = [
            int(labels[(fold_ids == fold)].sum()) for fold in range(n_splits)
        ]
        total_counts = [
            int((fold_ids == fold).sum()) for fold in range(n_splits)
        ]
        selected = min(
            range(n_splits),
            key=lambda fold: (positive_counts[fold], total_counts[fold], fold),
        )
        fold_ids[sites == site] = selected
    if (fold_ids < 0).any():
        raise RuntimeError("Failed to assign every site fold")
    for fold in range(n_splits):
        fold_labels = labels[fold_ids == fold]
        if len(np.unique(fold_labels)) != 2:
            raise ValueError(
                f"Site-grouped fold {fold} lacks both classes; "
                "site grouping is infeasible for this gene"
            )
    return fold_ids


def assign_site_folds(
    frame: pd.DataFrame,
    *,
    n_splits: int,
    fixed_site_maps: dict[str, dict[str, int]] | None = None,
) -> tuple[pd.DataFrame, dict[str, dict[str, int]]]:
    output = frame.copy()
    site_maps: dict[str, dict[str, int]] = {}
    for gene in GENES:
        labels = output[f"{gene}_label"].astype(int).to_numpy()
        sites = output["tissue_source_site"].astype(str).to_numpy()
        fixed = (fixed_site_maps or {}).get(gene)
        fold_ids = site_grouped_folds(
            labels, sites, n_splits=n_splits, fixed_site_to_fold=fixed
        )
        output[f"{gene}_site_fold"] = fold_ids
        site_maps[gene] = {
            site: int(fold_ids[sites == site][0]) for site in np.unique(sites)
        }
    return output, site_maps


def build_cohort(
    merged: pd.DataFrame,
    patient_ids: set[str],
    *,
    cohort_name: str,
    fold_seed: int,
    fixed_folds: pd.DataFrame | None = None,
    fixed_site_maps: dict[str, dict[str, int]] | None = None,
) -> tuple[pd.DataFrame, dict[str, dict[str, int]]]:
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
    cohort["tissue_source_site"] = cohort["patient_id"].astype(str).map(
        tissue_source_site
    )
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
        "tissue_source_site",
    ]
    keep += [f"{gene}_label" for gene in GENES]
    cohort = assign_gene_folds(
        cohort[keep],
        n_splits=5,
        seed=fold_seed,
        fixed_folds=fixed_folds,
    )
    cohort, site_maps = assign_site_folds(
        cohort, n_splits=5, fixed_site_maps=fixed_site_maps
    )
    cohort_id = compute_cohort_id(cohort)
    cohort.insert(0, "cohort_id", cohort_id)
    return cohort, site_maps


def make_audit_table(
    merged: pd.DataFrame,
    cohort_335_ids: set[str],
    cohort_462_ids: set[str],
    no_mpp_ids: set[str],
) -> pd.DataFrame:
    audit = merged.copy()
    audit["in_cohort_335"] = audit["patient_id"].isin(cohort_335_ids)
    audit["in_cohort_462"] = audit["patient_id"].isin(cohort_462_ids)

    def small_cohort_reason(row: pd.Series) -> str:
        if pd.isna(row["slide_uuid"]):
            return "no_primary_ffpe_diagnostic_slide"
        if row["patient_id"] in no_mpp_ids:
            return "slide_no_mpp_metadata"
        if not row["in_cohort_335"]:
            return "not_in_anchor_patient_list"
        return ""

    def large_cohort_reason(row: pd.Series) -> str:
        if pd.isna(row["slide_uuid"]):
            return "no_primary_ffpe_diagnostic_slide"
        if row["patient_id"] in no_mpp_ids:
            return "slide_no_mpp_metadata"
        return ""

    audit["cohort_335_exclusion_reason"] = audit.apply(
        small_cohort_reason, axis=1
    )
    audit["cohort_462_exclusion_reason"] = audit.apply(
        large_cohort_reason, axis=1
    )
    return audit.sort_values("patient_id").reset_index(drop=True)


def exclusion_chi_square(
    merged: pd.DataFrame,
    included_ids: set[str],
    excluded_ids: set[str],
) -> list[dict[str, float | int | str]]:
    """Chi-square label balance between included and excluded patients."""
    results: list[dict[str, float | int | str]] = []
    included = merged[merged["patient_id"].isin(included_ids)]
    excluded = merged[merged["patient_id"].isin(excluded_ids)]
    for gene in GENES:
        table = np.asarray(
            [
                [
                    int((included[gene] == 1).sum()),
                    int((included[gene] == 0).sum()),
                ],
                [
                    int((excluded[gene] == 1).sum()),
                    int((excluded[gene] == 0).sum()),
                ],
            ]
        )
        chi2, p_value, dof, _ = chi2_contingency(table, correction=True)
        results.append(
            {
                "gene": gene,
                "chi2": round(float(chi2), 6),
                "p_value": round(float(p_value), 6),
                "dof": int(dof),
                "n_included": int(len(included)),
                "n_excluded": int(len(excluded)),
                "positives_included": int(table[0, 0]),
                "positives_excluded": int(table[1, 0]),
            }
        )
    return results


def build_sanity_table(
    sanity_labels_path: Path,
    cohort: pd.DataFrame,
    cohort_id: str,
    *,
    fold_seed: int,
) -> pd.DataFrame:
    """Bind EGFR/STK11 labels to the analysis cohort with stratified folds."""
    frame = pd.read_csv(sanity_labels_path)
    required = {"patient_id"}
    required.update(SANITY_GENES)
    required.update(f"{gene}_profiled" for gene in SANITY_GENES)
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"Sanity label table missing columns: {missing}")
    if frame["patient_id"].duplicated().any():
        raise ValueError("Sanity label table duplicates patients")
    cohort_ids = cohort["patient_id"].astype(str)
    subset = frame[frame["patient_id"].isin(cohort_ids)].copy()
    uncovered = sorted(set(cohort_ids) - set(subset["patient_id"].astype(str)))
    if uncovered:
        raise ValueError(
            f"Sanity labels miss {len(uncovered)} cohort patients: {uncovered[:10]}"
        )
    for gene in SANITY_GENES:
        if not subset[f"{gene}_profiled"].astype(bool).all():
            raise ValueError(f"Sanity table contains unprofiled {gene} patients")
        if subset[gene].isna().any() or not subset[gene].isin([0, 1]).all():
            raise ValueError(f"{gene} sanity labels are not complete binary values")

    output = subset.sort_values("patient_id").reset_index(drop=True)
    output = output.rename(columns={gene: f"{gene}_label" for gene in SANITY_GENES})
    for gene_index, gene in enumerate(SANITY_GENES):
        labels = output[f"{gene}_label"].astype(int).to_numpy()
        if min(int((labels == 0).sum()), int((labels == 1).sum())) < 5:
            raise ValueError(f"{gene} has too few samples for five folds")
        splitter = StratifiedKFold(
            n_splits=5, shuffle=True, random_state=fold_seed + 500 + gene_index
        )
        fold_ids = np.full(len(output), -1, dtype=int)
        for fold, (_, test_index) in enumerate(
            splitter.split(output["patient_id"], labels)
        ):
            fold_ids[test_index] = fold
        output[f"{gene}_fold"] = fold_ids
    keep = ["patient_id"]
    for gene in SANITY_GENES:
        keep += [f"{gene}_label", f"{gene}_fold"]
    output = output[keep]
    output.insert(0, "cohort_id", cohort_id)
    return output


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
        help="June-21 anchor patient list; no-MPP exclusions are subtracted",
    )
    parser.add_argument(
        "--no-mpp-exclusions",
        default="data/slides/excluded_no_mpp.csv",
        help="Slides without verifiable scale, excluded from both cohorts",
    )
    parser.add_argument(
        "--cohort-335-output",
        default="data/cohorts/cohort_335.csv",
    )
    parser.add_argument(
        "--cohort-462-output",
        default="data/cohorts/cohort_462.csv",
    )
    parser.add_argument(
        "--audit-output",
        default="data/cohorts/audit.csv",
    )
    parser.add_argument(
        "--provenance-output",
        default="data/cohorts/provenance.json",
    )
    parser.add_argument(
        "--sanity-mutations",
        default="data/mutations/sanity_labels.csv",
        help="Optional EGFR/STK11 labels; skipped when the file is absent",
    )
    parser.add_argument(
        "--sanity-output",
        default="data/cohorts/sanity_335.csv",
    )
    parser.add_argument("--fold-seed", type=int, default=42)
    args = parser.parse_args()

    mutations_path = Path(args.mutations)
    slides_path = Path(args.slides)
    patients_343_path = Path(args.patients_343)
    no_mpp_path = Path(args.no_mpp_exclusions)
    labels = validate_label_table(pd.read_csv(mutations_path))
    slides = validate_slide_table(pd.read_csv(slides_path))
    anchor_ids = set(load_patient_ids(patients_343_path))
    no_mpp_ids, no_mpp_table = load_no_mpp_exclusions(no_mpp_path)

    merged = labels.merge(
        slides,
        on="patient_id",
        how="left",
        validate="one_to_one",
    )
    slide_holder_ids = set(
        merged.loc[merged["slide_uuid"].notna(), "patient_id"]
    )
    unknown_exclusions = no_mpp_ids - slide_holder_ids
    if unknown_exclusions:
        raise ValueError(
            "No-MPP exclusions name patients without labeled slides: "
            f"{sorted(unknown_exclusions)}"
        )
    cohort_335_ids = anchor_ids - no_mpp_ids
    cohort_462_ids = slide_holder_ids - no_mpp_ids
    cohort_335, site_maps_335 = build_cohort(
        merged,
        cohort_335_ids,
        cohort_name="cohort_335",
        fold_seed=args.fold_seed,
    )
    cohort_462, _ = build_cohort(
        merged,
        cohort_462_ids,
        cohort_name="cohort_462",
        fold_seed=args.fold_seed,
        fixed_folds=cohort_335,
        fixed_site_maps=site_maps_335,
    )
    cohort_335_id = validate_cohort(
        cohort_335, expected_n=335, expected_triple_wt=106
    )
    cohort_462_id = validate_cohort(cohort_462, expected_n=462)

    expected_335_counts = {"TP53": 209, "PIK3CA": 27, "NTRK3": 38}
    observed_335_counts = {
        gene: int(cohort_335[f"{gene}_label"].sum()) for gene in GENES
    }
    if observed_335_counts != expected_335_counts:
        raise ValueError(
            "Cohort 335 label counts changed: "
            f"expected {expected_335_counts}, found {observed_335_counts}"
        )
    expected_462_counts = {"TP53": 240, "PIK3CA": 27, "NTRK3": 38}
    observed_462_counts = {
        gene: int(cohort_462[f"{gene}_label"].sum()) for gene in GENES
    }
    if observed_462_counts != expected_462_counts:
        raise ValueError(
            "Cohort 462 label counts changed: "
            f"expected {expected_462_counts}, found {observed_462_counts}"
        )

    audit = make_audit_table(
        merged, cohort_335_ids, cohort_462_ids, no_mpp_ids
    )
    atomic_write_csv(args.cohort_335_output, cohort_335)
    atomic_write_csv(args.cohort_462_output, cohort_462)
    atomic_write_csv(args.audit_output, audit)

    labeled_ids = set(merged["patient_id"].astype(str))
    exclusion_balance = {
        "cohort_335_vs_rest_of_cohort_462": exclusion_chi_square(
            merged, cohort_335_ids, cohort_462_ids - cohort_335_ids
        ),
        "cohort_462_vs_labeled_without_slides": exclusion_chi_square(
            merged, cohort_462_ids, labeled_ids - cohort_462_ids
        ),
        "no_mpp_excluded_vs_cohort_462": exclusion_chi_square(
            merged, cohort_462_ids, no_mpp_ids
        ),
    }

    sanity_path = Path(args.sanity_mutations)
    sanity_provenance: dict[str, object] | None = None
    if sanity_path.exists():
        sanity = build_sanity_table(
            sanity_path,
            cohort_335,
            cohort_335_id,
            fold_seed=args.fold_seed,
        )
        atomic_write_csv(args.sanity_output, sanity)
        load_sanity_table(
            args.sanity_output,
            cohort=cohort_335,
            cohort_id=cohort_335_id,
        )
        sanity_provenance = {
            "path": str(args.sanity_output),
            "sha256": sha256_file(args.sanity_output),
            "source_labels": {
                "path": str(sanity_path),
                "sha256": sha256_file(sanity_path),
            },
            "positive_counts": {
                gene: int(sanity[f"{gene}_label"].sum())
                for gene in SANITY_GENES
            },
            "n": len(sanity),
        }

    provenance = {
        "schema_version": 1,
        "created_at": utc_now(),
        "fold_seed": args.fold_seed,
        "fold_strategy": (
            "cohort_335 uses stratified 5-fold splits; cohort_462 preserves "
            "those splits and balances added patients"
        ),
        "site_fold_strategy": (
            "deterministic greedy site-grouped folds; no tissue source site "
            "spans two folds; cohort_462 preserves cohort_335 site placements"
        ),
        "no_mpp_exclusion": {
            "path": str(no_mpp_path),
            "sha256": sha256_file(no_mpp_path),
            "n_listed": len(no_mpp_ids),
            "n_in_anchor_list": len(anchor_ids & no_mpp_ids),
            "patient_ids": sorted(no_mpp_ids),
            "note": (
                "Slides are downscaled derivatives (10000px long axis, no "
                "openslide.mpp-x, no aperio.AppMag, no objective power); "
                "their physical scale is unverifiable so they cannot be "
                "placed at the 0.5 um/px extraction contract"
            ),
        },
        "exclusion_balance_chi_square": exclusion_balance,
        "sanity_table": sanity_provenance,
        "cohort_462_preserves_cohort_335_folds": True,
        "cohort_335": {
            "cohort_id": cohort_335_id,
            "n": len(cohort_335),
            "positive_counts": observed_335_counts,
            "triple_wt": int(
                cohort_335[[f"{gene}_label" for gene in GENES]]
                .sum(axis=1)
                .eq(0)
                .sum()
            ),
            "sha256": sha256_file(args.cohort_335_output),
        },
        "cohort_462": {
            "cohort_id": cohort_462_id,
            "n": len(cohort_462),
            "positive_counts": observed_462_counts,
            "sha256": sha256_file(args.cohort_462_output),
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
            "no_mpp_exclusions": {
                "path": str(no_mpp_path),
                "sha256": sha256_file(no_mpp_path),
            },
        },
        "audit_sha256": sha256_file(args.audit_output),
    }
    atomic_write_json(args.provenance_output, provenance)
    print(json.dumps(provenance, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

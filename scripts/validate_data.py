#!/usr/bin/env python3
"""Validate both cohorts and their API-to-data hash chain."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd

from validation import (
    GENES,
    SANITY_GENES,
    load_cohort,
    load_sanity_table,
    sha256_file,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def resolve_repo_path(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else REPO_ROOT / path


def require_hash(path: Path, expected: str, label: str) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"Missing {label}: {path}")
    actual = sha256_file(path)
    if actual != expected:
        raise ValueError(
            f"{label} hash mismatch for {path}: expected {expected}, got {actual}"
        )


def load_json(path: Path, label: str) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Missing {label}: {path}")
    with path.open() as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise ValueError(f"{label} must contain a JSON object: {path}")
    return payload


def validate_source_chain(provenance: dict[str, Any]) -> None:
    sources = provenance.get("sources")
    if not isinstance(sources, dict):
        raise ValueError("Data provenance is missing sources")
    for source_name in (
        "mutations",
        "slides",
        "patients_343",
        "no_mpp_exclusions",
    ):
        source = sources.get(source_name)
        if not isinstance(source, dict) or not {"path", "sha256"} <= set(source):
            raise ValueError(
                f"Data provenance has invalid {source_name} source metadata"
            )
        require_hash(
            resolve_repo_path(source["path"]),
            str(source["sha256"]),
            source_name,
        )

    labels = resolve_repo_path(sources["mutations"]["path"])
    mutation_provenance = load_json(
        labels.parent / "provenance.json", "mutation API provenance"
    )
    if mutation_provenance.get("source") != "https://www.cbioportal.org/api":
        raise ValueError("Mutation labels are not tied to the cBioPortal API")
    if mutation_provenance.get("output_sha256") != sources["mutations"]["sha256"]:
        raise ValueError("Mutation API provenance does not hash to label source")

    selected_slides = resolve_repo_path(sources["slides"]["path"])
    gdc_provenance = load_json(
        selected_slides.parent / "provenance.json",
        "GDC API provenance",
    )
    endpoint = gdc_provenance.get("query", {}).get("endpoint")
    if endpoint != "https://api.gdc.cancer.gov/files":
        raise ValueError("Selected slides are not tied to the GDC files API")
    if (
        gdc_provenance.get("selected_sha256")
        != sources["slides"]["sha256"]
    ):
        raise ValueError("GDC API provenance does not hash to selected slides")


def validate_exclusion_balance(provenance: dict[str, Any]) -> None:
    balance = provenance.get("exclusion_balance_chi_square")
    if not isinstance(balance, dict):
        raise ValueError("Provenance is missing exclusion chi-square tests")
    for key in (
        "cohort_335_vs_rest_of_cohort_462",
        "cohort_462_vs_labeled_without_slides",
        "no_mpp_excluded_vs_cohort_462",
    ):
        rows = balance.get(key)
        if not isinstance(rows, list) or {row.get("gene") for row in rows} != set(
            GENES
        ):
            raise ValueError(f"Exclusion chi-square block is invalid: {key}")
        for row in rows:
            if not all(
                isinstance(row.get(field), (int, float))
                for field in ("chi2", "p_value", "dof")
            ):
                raise ValueError(f"Exclusion chi-square row is invalid: {row}")


def validate_sanity_chain(
    provenance: dict[str, Any], cohort_335: pd.DataFrame, cohort_335_id: str
) -> dict[str, Any] | None:
    record = provenance.get("sanity_table")
    if record is None:
        return None
    sanity_path = resolve_repo_path(record["path"])
    require_hash(sanity_path, str(record["sha256"]), "sanity table")
    source = record.get("source_labels", {})
    source_path = resolve_repo_path(source["path"])
    require_hash(source_path, str(source["sha256"]), "sanity source labels")
    api_provenance = load_json(
        source_path.parent / "sanity_provenance.json",
        "sanity API provenance",
    )
    if api_provenance.get("source") != "https://www.cbioportal.org/api":
        raise ValueError("Sanity labels are not tied to the cBioPortal API")
    if api_provenance.get("output_sha256") != source["sha256"]:
        raise ValueError("Sanity API provenance does not hash to sanity labels")
    if set(api_provenance.get("genes", {})) != set(SANITY_GENES):
        raise ValueError("Sanity API provenance covers the wrong genes")
    sanity = load_sanity_table(
        sanity_path, cohort=cohort_335, cohort_id=cohort_335_id
    )
    return {
        "n": len(sanity),
        "positive_counts": {
            gene: int(sanity[f"{gene}_label"].sum()) for gene in SANITY_GENES
        },
    }


def validate_tmb_chain(
    tmb_path: Path, cohort_335: pd.DataFrame
) -> dict[str, Any] | None:
    if not tmb_path.exists():
        return None
    api_provenance = load_json(
        tmb_path.parent / "tmb_provenance.json", "TMB API provenance"
    )
    if api_provenance.get("source") != "https://www.cbioportal.org/api":
        raise ValueError("TMB values are not tied to the cBioPortal API")
    require_hash(
        tmb_path, str(api_provenance.get("output_sha256", "")), "TMB table"
    )
    tmb = pd.read_csv(tmb_path)
    if tmb["patient_id"].duplicated().any():
        raise ValueError("TMB table duplicates patients")
    cohort_ids = set(cohort_335["patient_id"].astype(str))
    covered = tmb[tmb["patient_id"].isin(cohort_ids)]
    missing = cohort_ids - set(covered["patient_id"].astype(str))
    if missing:
        raise ValueError(
            f"TMB table misses {len(missing)} cohort patients: "
            f"{sorted(missing)[:10]}"
        )
    if covered["tmb_nonsynonymous"].isna().any():
        raise ValueError("TMB table has null TMB for cohort patients")
    return {"n_cohort_patients": len(covered)}


def validate_shared_rows(
    cohort_335: pd.DataFrame, cohort_462: pd.DataFrame
) -> None:
    if not set(cohort_335["patient_id"]) <= set(cohort_462["patient_id"]):
        raise ValueError("cohort_335 is not a patient subset of cohort_462")
    shared_columns = [
        "patient_id",
        "slide_uuid",
        "filename",
        "md5",
        *[f"{gene}_label" for gene in GENES],
        *[f"{gene}_fold" for gene in GENES],
    ]
    left = cohort_335[shared_columns].sort_values("patient_id").reset_index(drop=True)
    right = (
        cohort_462[
            cohort_462["patient_id"].isin(cohort_335["patient_id"])
        ][shared_columns]
        .sort_values("patient_id")
        .reset_index(drop=True)
    )
    pd.testing.assert_frame_equal(left, right, check_dtype=False)


def validate_all(
    *,
    provenance_path: Path,
    cohort_335_path: Path,
    cohort_462_path: Path,
    audit_path: Path,
    tmb_path: Path,
    expected_335: int,
    expected_462: int,
    expected_triple_wt: int,
) -> dict[str, Any]:
    provenance = load_json(provenance_path, "data provenance")
    validate_source_chain(provenance)
    validate_exclusion_balance(provenance)
    require_hash(
        cohort_335_path,
        provenance["cohort_335"]["sha256"],
        "cohort 335",
    )
    require_hash(
        cohort_462_path,
        provenance["cohort_462"]["sha256"],
        "cohort 462",
    )
    require_hash(audit_path, provenance["audit_sha256"], "cohort audit")

    cohort_335, cohort_335_id = load_cohort(
        cohort_335_path, expected_n=expected_335
    )
    cohort_462, cohort_462_id = load_cohort(
        cohort_462_path, expected_n=expected_462
    )
    if cohort_335_id != provenance["cohort_335"]["cohort_id"]:
        raise ValueError("cohort_335 cohort_id does not match provenance")
    if cohort_462_id != provenance["cohort_462"]["cohort_id"]:
        raise ValueError("cohort_462 cohort_id does not match provenance")
    validate_shared_rows(cohort_335, cohort_462)

    triple_wt = int(
        (
            cohort_335[[f"{gene}_label" for gene in GENES]].sum(axis=1)
            == 0
        ).sum()
    )
    if triple_wt != expected_triple_wt:
        raise ValueError(
            f"Expected {expected_triple_wt} triple-WT controls, got {triple_wt}"
        )
    expected_counts = {
        "cohort_335": {"TP53": 209, "PIK3CA": 27, "NTRK3": 38},
        "cohort_462": {"TP53": 240, "PIK3CA": 27, "NTRK3": 38},
    }
    for name, frame in (
        ("cohort_335", cohort_335),
        ("cohort_462", cohort_462),
    ):
        observed = {
            gene: int(frame[f"{gene}_label"].sum()) for gene in GENES
        }
        if observed != expected_counts[name]:
            raise ValueError(
                f"{name} positive counts changed: "
                f"expected {expected_counts[name]}, got {observed}"
            )
    if provenance.get("cohort_462_preserves_cohort_335_folds") is not True:
        raise ValueError("Provenance does not lock shared 335-to-462 folds")

    sanity_report = validate_sanity_chain(provenance, cohort_335, cohort_335_id)
    tmb_report = validate_tmb_chain(tmb_path, cohort_335)

    return {
        "status": "valid",
        "cohort_335": {
            "cohort_id": cohort_335_id,
            "n": len(cohort_335),
            "triple_wt": triple_wt,
        },
        "cohort_462": {"cohort_id": cohort_462_id, "n": len(cohort_462)},
        "sanity_genes": sanity_report,
        "tmb": tmb_report,
        "exclusion_chi_square": provenance["exclusion_balance_chi_square"],
        "api_sources": ["cBioPortal", "GDC"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--provenance",
        default="data/cohorts/provenance.json",
    )
    parser.add_argument("--cohort-335", default="data/cohorts/cohort_335.csv")
    parser.add_argument("--cohort-462", default="data/cohorts/cohort_462.csv")
    parser.add_argument(
        "--audit", default="data/cohorts/audit.csv"
    )
    parser.add_argument("--tmb", default="data/mutations/tmb.csv")
    parser.add_argument("--expected-335", type=int, default=335)
    parser.add_argument("--expected-462", type=int, default=462)
    parser.add_argument("--expected-triple-wt", type=int, default=106)
    args = parser.parse_args()

    try:
        result = validate_all(
            provenance_path=resolve_repo_path(args.provenance),
            cohort_335_path=resolve_repo_path(args.cohort_335),
            cohort_462_path=resolve_repo_path(args.cohort_462),
            audit_path=resolve_repo_path(args.audit),
            tmb_path=resolve_repo_path(args.tmb),
            expected_335=args.expected_335,
            expected_462=args.expected_462,
            expected_triple_wt=args.expected_triple_wt,
        )
    except (FileNotFoundError, KeyError, TypeError, ValueError, AssertionError) as exc:
        raise SystemExit(f"INVALID DATA: {exc}") from exc
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

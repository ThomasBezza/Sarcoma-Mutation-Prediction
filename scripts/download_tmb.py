#!/usr/bin/env python3
"""Download per-patient tumor mutational burden from cBioPortal.

TMB values come from the study's validated clinical attributes
(``TMB_NONSYNONYMOUS`` and ``MUTATION_COUNT``) for the sequenced sample
list, so they share provenance with the mutation labels. When a patient
has several sequenced samples the deterministic maximum is kept.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import pandas as pd

from download_mutations import (
    CBIOPORTAL_API,
    get_sequenced_sample_ids,
    post_json,
    request_session,
    sample_to_patient,
)
from validation import atomic_write_csv, atomic_write_json, sha256_file, utc_now


TMB_ATTRIBUTES = ("TMB_NONSYNONYMOUS", "MUTATION_COUNT")

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s"
)
log = logging.getLogger(__name__)


def fetch_clinical_values(
    session, study: str, sample_ids: list[str]
) -> pd.DataFrame:
    url = f"{CBIOPORTAL_API}/studies/{study}/clinical-data/fetch"
    rows = post_json(
        session,
        url,
        {"attributeIds": list(TMB_ATTRIBUTES), "ids": sample_ids},
        params={"clinicalDataType": "SAMPLE", "projection": "SUMMARY"},
    )
    if not isinstance(rows, list) or not rows:
        raise RuntimeError("cBioPortal returned no clinical TMB data")
    frame = pd.DataFrame(rows)
    required = {"sampleId", "clinicalAttributeId", "value"}
    if not required <= set(frame.columns):
        raise RuntimeError("Unexpected clinical-data response schema")
    frame = frame[frame["clinicalAttributeId"].isin(TMB_ATTRIBUTES)].copy()
    frame["value"] = pd.to_numeric(frame["value"], errors="raise")
    wide = frame.pivot_table(
        index="sampleId",
        columns="clinicalAttributeId",
        values="value",
        aggfunc="first",
    ).reset_index()
    wide.columns.name = None
    return wide


def patient_level(wide: pd.DataFrame) -> pd.DataFrame:
    wide = wide.copy()
    wide["patient_id"] = wide["sampleId"].map(sample_to_patient)
    rows = []
    for patient_id, group in wide.groupby("patient_id", sort=True):
        group = group.sort_values("sampleId")
        rows.append(
            {
                "patient_id": patient_id,
                "n_sequenced_samples": int(len(group)),
                "sample_ids": ";".join(group["sampleId"].astype(str)),
                "tmb_nonsynonymous": float(
                    group["TMB_NONSYNONYMOUS"].max()
                )
                if "TMB_NONSYNONYMOUS" in group
                else float("nan"),
                "mutation_count": float(group["MUTATION_COUNT"].max())
                if "MUTATION_COUNT" in group
                else float("nan"),
            }
        )
    frame = pd.DataFrame(rows)
    if frame["patient_id"].duplicated().any():
        raise RuntimeError("Patient-level TMB table duplicates patients")
    return frame


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="data/mutations/tmb.csv")
    parser.add_argument(
        "--provenance-output", default="data/mutations/tmb_provenance.json"
    )
    parser.add_argument("--study", default="luad_tcga_pan_can_atlas_2018")
    args = parser.parse_args()

    session = request_session()
    sample_ids = get_sequenced_sample_ids(session, args.study)
    wide = fetch_clinical_values(session, args.study, sample_ids)
    patients = patient_level(wide)
    missing_tmb = int(patients["tmb_nonsynonymous"].isna().sum())
    if missing_tmb:
        log.warning(
            "%d patients lack TMB_NONSYNONYMOUS; they stay in the table "
            "and are surfaced by the confound analysis",
            missing_tmb,
        )

    output_path = Path(args.output)
    atomic_write_csv(output_path, patients)
    provenance = {
        "schema_version": 1,
        "created_at": utc_now(),
        "source": CBIOPORTAL_API,
        "study_id": args.study,
        "endpoint": f"{CBIOPORTAL_API}/studies/{args.study}/clinical-data/fetch",
        "clinical_data_type": "SAMPLE",
        "attribute_ids": list(TMB_ATTRIBUTES),
        "sample_list_id": f"{args.study}_sequenced",
        "n_samples": len(sample_ids),
        "n_patients": len(patients),
        "n_missing_tmb_nonsynonymous": missing_tmb,
        "patient_aggregation": "deterministic maximum across samples",
        "output_sha256": sha256_file(output_path),
    }
    atomic_write_json(args.provenance_output, provenance)
    log.info("Saved TMB for %d patients to %s", len(patients), output_path)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Download auditable patient-level mutation labels from cBioPortal.

A wild-type label is emitted only when at least one sample for the patient was
profiled for the gene. Missing profiling is represented explicitly and is
dropped from the analysis-ready output by default.
"""

from __future__ import annotations

import argparse
import json
import logging
from collections import defaultdict
from pathlib import Path
from typing import Any

import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from validation import atomic_write_csv, atomic_write_json, sha256_file, utc_now


CBIOPORTAL_API = "https://www.cbioportal.org/api"
REQUEST_TIMEOUT = 120
ENTREZ_GENE_IDS = {
    "PIK3CA": 5290,
    "TP53": 7157,
    "NTRK3": 4916,
    # Sanity-check genes for the Coudray comparison.
    "EGFR": 1956,
    "STK11": 6794,
}

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s"
)
log = logging.getLogger(__name__)


def request_session() -> requests.Session:
    retry = Retry(
        total=5,
        connect=5,
        read=5,
        backoff_factor=1.0,
        status_forcelist=(429, 500, 502, 503, 504),
        allowed_methods=frozenset({"GET", "POST"}),
    )
    session = requests.Session()
    session.headers.update({"Accept": "application/json"})
    session.mount("https://", HTTPAdapter(max_retries=retry))
    return session


def get_json(
    session: requests.Session, url: str, *, params: dict[str, Any] | None = None
) -> Any:
    response = session.get(url, params=params, timeout=REQUEST_TIMEOUT)
    response.raise_for_status()
    return response.json()


def post_json(
    session: requests.Session,
    url: str,
    body: dict[str, Any],
    *,
    params: dict[str, Any] | None = None,
) -> Any:
    response = session.post(
        url,
        json=body,
        params=params,
        headers={"Content-Type": "application/json"},
        timeout=REQUEST_TIMEOUT,
    )
    response.raise_for_status()
    return response.json()


def get_sequenced_sample_ids(
    session: requests.Session, study: str
) -> list[str]:
    sample_list_id = f"{study}_sequenced"
    url = f"{CBIOPORTAL_API}/sample-lists/{sample_list_id}/sample-ids"
    sample_ids = sorted(set(get_json(session, url)))
    if not sample_ids:
        raise RuntimeError(f"cBioPortal returned no samples for {sample_list_id}")
    log.info("Found %d unique sequenced samples", len(sample_ids))
    return sample_ids


def fetch_mutations_for_gene(
    session: requests.Session,
    study: str,
    entrez_id: int,
    gene_name: str,
    *,
    page_size: int = 1000,
) -> list[dict[str, Any]]:
    """Fetch every page even though each target is normally below one page."""
    profile = f"{study}_mutations"
    url = f"{CBIOPORTAL_API}/molecular-profiles/{profile}/mutations/fetch"
    body = {
        "sampleListId": f"{study}_sequenced",
        "entrezGeneIds": [entrez_id],
    }
    rows: list[dict[str, Any]] = []
    page_number = 0
    while True:
        page = post_json(
            session,
            url,
            body,
            params={
                "projection": "DETAILED",
                "pageSize": page_size,
                "pageNumber": page_number,
            },
        )
        if not isinstance(page, list):
            raise RuntimeError(f"Unexpected mutation response for {gene_name}")
        rows.extend(page)
        if len(page) < page_size:
            break
        page_number += 1
    log.info(
        "%s: %d calls across %d unique samples",
        gene_name,
        len(rows),
        len({row["sampleId"] for row in rows}),
    )
    return rows


def get_gene_panel_coverage(
    session: requests.Session, study: str, sample_ids: list[str]
) -> dict[str, str | None]:
    profile = f"{study}_mutations"
    url = f"{CBIOPORTAL_API}/molecular-profiles/{profile}/gene-panel-data/fetch"
    rows = post_json(session, url, {"sampleIds": sample_ids})
    coverage: dict[str, str | None] = {}
    for entry in rows:
        sample_id = entry["sampleId"]
        if not entry.get("profiled", True):
            coverage[sample_id] = None
        else:
            coverage[sample_id] = entry.get("genePanelId") or "WES"
    return coverage


def get_gene_panel_genes(
    session: requests.Session, panel_id: str
) -> set[int]:
    panel = get_json(session, f"{CBIOPORTAL_API}/gene-panels/{panel_id}")
    return {int(gene["entrezGeneId"]) for gene in panel.get("genes", [])}


def sample_to_patient(sample_id: str) -> str:
    parts = str(sample_id).split("-")
    if len(parts) < 3:
        raise ValueError(f"Cannot derive TCGA patient barcode from {sample_id!r}")
    return "-".join(parts[:3])


def build_patient_labels(
    sample_ids: list[str],
    mutation_rows: dict[str, list[dict[str, Any]]],
    coverage: dict[str, str | None],
    panel_genes: dict[str, set[int]],
    genes: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    samples_by_patient: dict[str, list[str]] = defaultdict(list)
    for sample_id in sample_ids:
        samples_by_patient[sample_to_patient(sample_id)].append(sample_id)

    mutated_samples = {
        gene: {row["sampleId"] for row in rows}
        for gene, rows in mutation_rows.items()
    }
    sample_rows: list[dict[str, Any]] = []
    for sample_id in sample_ids:
        row: dict[str, Any] = {
            "sample_id": sample_id,
            "patient_id": sample_to_patient(sample_id),
            "gene_panel_id": coverage.get(sample_id),
        }
        panel_id = coverage.get(sample_id)
        for gene in genes:
            entrez_id = ENTREZ_GENE_IDS[gene]
            profiled = bool(
                panel_id == "WES"
                or (panel_id is not None and entrez_id in panel_genes.get(panel_id, set()))
            )
            row[f"{gene}_profiled"] = profiled
            row[f"{gene}_mutated"] = sample_id in mutated_samples[gene]
        sample_rows.append(row)
    sample_audit = pd.DataFrame(sample_rows).sort_values("sample_id")

    patient_rows: list[dict[str, Any]] = []
    for patient_id, patient_samples in sorted(samples_by_patient.items()):
        row = {"patient_id": patient_id, "n_sequenced_samples": len(patient_samples)}
        patient_sample_rows = sample_audit[
            sample_audit["sample_id"].isin(patient_samples)
        ]
        for gene in genes:
            profiled = bool(patient_sample_rows[f"{gene}_profiled"].any())
            mutated = bool(patient_sample_rows[f"{gene}_mutated"].any())
            if mutated and not profiled:
                raise RuntimeError(
                    f"{patient_id}/{gene} has a mutation call but no profiling record"
                )
            row[f"{gene}_profiled"] = profiled
            row[gene] = int(mutated) if profiled else pd.NA
        patient_rows.append(row)
    patient_labels = pd.DataFrame(patient_rows).sort_values("patient_id")
    return patient_labels, sample_audit


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", default="data/mutations/labels.csv"
    )
    parser.add_argument(
        "--audit-output",
        default="",
        help="Defaults to sample_audit.csv beside the output",
    )
    parser.add_argument(
        "--provenance-output",
        default="",
        help="Defaults to provenance.json beside the output",
    )
    parser.add_argument("--genes", default="PIK3CA,TP53,NTRK3")
    parser.add_argument("--study", default="luad_tcga_pan_can_atlas_2018")
    parser.add_argument(
        "--include-incomplete",
        action="store_true",
        help="Keep patients lacking profiling for one or more requested genes",
    )
    args = parser.parse_args()

    genes = [gene.strip().upper() for gene in args.genes.split(",") if gene.strip()]
    unknown = sorted(set(genes) - set(ENTREZ_GENE_IDS))
    if unknown:
        raise ValueError(f"Unknown genes: {unknown}")

    session = request_session()
    sample_ids = get_sequenced_sample_ids(session, args.study)
    mutation_rows = {
        gene: fetch_mutations_for_gene(
            session, args.study, ENTREZ_GENE_IDS[gene], gene
        )
        for gene in genes
    }
    coverage = get_gene_panel_coverage(session, args.study, sample_ids)
    panel_ids = sorted({panel for panel in coverage.values() if panel not in (None, "WES")})
    panel_genes = {
        panel_id: get_gene_panel_genes(session, panel_id)
        for panel_id in panel_ids
    }
    patient_labels, sample_audit = build_patient_labels(
        sample_ids, mutation_rows, coverage, panel_genes, genes
    )

    if not args.include_incomplete:
        complete = patient_labels[[f"{gene}_profiled" for gene in genes]].all(axis=1)
        dropped = int((~complete).sum())
        if dropped:
            log.warning("Dropping %d patients with incomplete gene profiling", dropped)
        patient_labels = patient_labels[complete].copy()

    output_path = Path(args.output)
    audit_path = (
        Path(args.audit_output)
        if args.audit_output
        else output_path.parent / "sample_audit.csv"
    )
    provenance_path = (
        Path(args.provenance_output)
        if args.provenance_output
        else output_path.parent / "provenance.json"
    )
    atomic_write_csv(output_path, patient_labels)
    atomic_write_csv(audit_path, sample_audit)
    provenance = {
        "schema_version": 1,
        "created_at": utc_now(),
        "source": CBIOPORTAL_API,
        "study_id": args.study,
        "molecular_profile_id": f"{args.study}_mutations",
        "sample_list_id": f"{args.study}_sequenced",
        "genes": {gene: ENTREZ_GENE_IDS[gene] for gene in genes},
        "n_sequenced_samples": len(sample_ids),
        "n_complete_patients": len(patient_labels),
        "mutation_call_counts": {
            gene: len(mutation_rows[gene]) for gene in genes
        },
        "output_sha256": sha256_file(output_path),
        "sample_audit_sha256": sha256_file(audit_path),
    }
    atomic_write_json(provenance_path, provenance)

    log.info("Saved %d complete patient labels to %s", len(patient_labels), output_path)
    for gene in genes:
        positives = int(pd.to_numeric(patient_labels[gene]).sum())
        log.info("%s: %d mutated", gene, positives)


if __name__ == "__main__":
    main()

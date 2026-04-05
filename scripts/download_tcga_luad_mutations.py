#!/usr/bin/env python3
"""Download binary mutation labels (PIK3CA, TP53, NTRK3) for TCGA-LUAD patients
from the cBioPortal REST API. Outputs a CSV with 1 = Mutated, 0 = Wild-Type."""

import argparse
import json
import logging
from pathlib import Path

import pandas as pd
import requests

CBIOPORTAL_API = "https://www.cbioportal.org/api"

ENTREZ_GENE_IDS = {
    "PIK3CA": 5290,
    "TP53": 7157,
    "NTRK3": 4916,
}

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
log = logging.getLogger(__name__)


def get_sequenced_sample_ids(study: str) -> list[str]:
    sample_list_id = f"{study}_sequenced"
    url = f"{CBIOPORTAL_API}/sample-lists/{sample_list_id}/sample-ids"
    log.info("Fetching sequenced sample IDs from %s ...", url)
    resp = requests.get(url, headers={"Accept": "application/json"})
    resp.raise_for_status()
    sample_ids = resp.json()
    log.info("Found %d sequenced samples", len(sample_ids))
    return sample_ids


def fetch_mutations_for_gene(study: str, entrez_id: int, gene_name: str) -> set[str]:
    mol_profile = f"{study}_mutations"
    sample_list = f"{study}_sequenced"
    url = f"{CBIOPORTAL_API}/molecular-profiles/{mol_profile}/mutations/fetch"
    body = {
        "sampleListId": sample_list,
        "entrezGeneIds": [entrez_id],
    }
    log.info("Fetching mutations for %s (Entrez %d)...", gene_name, entrez_id)
    resp = requests.post(url, json=body, headers={"Content-Type": "application/json", "Accept": "application/json"})
    resp.raise_for_status()
    mutations = resp.json()
    mutated_samples = {m["sampleId"] for m in mutations}
    log.info("  %s: %d mutation calls across %d unique samples", gene_name, len(mutations), len(mutated_samples))
    return mutated_samples


def get_gene_panel_coverage(study: str, sample_ids: list[str]) -> dict[str, str | None]:
    mol_profile = f"{study}_mutations"
    url = f"{CBIOPORTAL_API}/molecular-profiles/{mol_profile}/gene-panel-data/fetch"
    body = {"sampleIds": sample_ids}
    log.info("Fetching gene panel data for %d samples...", len(sample_ids))
    resp = requests.post(url, json=body, headers={"Content-Type": "application/json", "Accept": "application/json"})
    resp.raise_for_status()
    panel_data = resp.json()
    coverage = {}
    for entry in panel_data:
        sid = entry["sampleId"]
        panel_id = entry.get("genePanelId")
        profiled = entry.get("profiled", True)
        if not profiled:
            coverage[sid] = None
        else:
            coverage[sid] = panel_id if panel_id else "WES"
    return coverage


def get_gene_panel_genes(panel_id: str) -> set[int]:
    url = f"{CBIOPORTAL_API}/gene-panels/{panel_id}"
    resp = requests.get(url, headers={"Accept": "application/json"})
    resp.raise_for_status()
    panel = resp.json()
    return {g["entrezGeneId"] for g in panel.get("genes", [])}


def get_patient_ids(study: str, sample_ids: list[str]) -> dict[str, str]:
    url = f"{CBIOPORTAL_API}/studies/{study}/samples"
    resp = requests.get(url, params={"projection": "SUMMARY"}, headers={"Accept": "application/json"})
    resp.raise_for_status()
    all_samples = resp.json()
    return {s["sampleId"]: s["patientId"] for s in all_samples if s["sampleId"] in set(sample_ids)}


def sample_to_patient(sample_id: str) -> str:
    parts = sample_id.split("-")
    if len(parts) >= 3:
        return "-".join(parts[:3])
    return sample_id


def main():
    parser = argparse.ArgumentParser(description="Download binary mutation labels for TCGA-LUAD from cBioPortal")
    parser.add_argument("--output", default="data/raw/mutations/tcga_luad_mutation_labels.csv")
    parser.add_argument("--genes", default="PIK3CA,TP53,NTRK3")
    parser.add_argument("--study", default="luad_tcga_pan_can_atlas_2018")
    args = parser.parse_args()

    gene_names = [g.strip() for g in args.genes.split(",")]
    for g in gene_names:
        if g not in ENTREZ_GENE_IDS:
            raise ValueError(f"Unknown gene '{g}'. Add its Entrez ID to ENTREZ_GENE_IDS dict.")

    sample_ids = get_sequenced_sample_ids(args.study)

    labels = pd.DataFrame({"sample_id": sample_ids})
    for gene in gene_names:
        mutated = fetch_mutations_for_gene(args.study, ENTREZ_GENE_IDS[gene], gene)
        labels[gene] = labels["sample_id"].apply(lambda s, m=mutated: int(s in m))

    coverage = get_gene_panel_coverage(args.study, sample_ids)
    target_entrez = {ENTREZ_GENE_IDS[g] for g in gene_names}
    panel_gene_cache: dict[str, set[int]] = {}

    samples_to_drop = set()
    for sid, panel_id in coverage.items():
        if panel_id is None:
            samples_to_drop.add(sid)
            continue
        if panel_id == "WES":
            continue
        if panel_id not in panel_gene_cache:
            panel_gene_cache[panel_id] = get_gene_panel_genes(panel_id)
        panel_genes = panel_gene_cache[panel_id]
        if not target_entrez.issubset(panel_genes):
            samples_to_drop.add(sid)

    before = len(labels)
    labels = labels[~labels["sample_id"].isin(samples_to_drop)].copy()
    log.info("Removed %d samples with incomplete gene panel coverage (%d -> %d)", before - len(labels), before, len(labels))

    labels["patient_id"] = labels["sample_id"].apply(sample_to_patient)

    patient_labels = labels.groupby("patient_id")[gene_names].max().reset_index()

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    patient_labels.to_csv(output_path, index=False)
    log.info("Saved mutation labels for %d patients to %s", len(patient_labels), output_path)

    for gene in gene_names:
        n_mut = patient_labels[gene].sum()
        log.info("  %s: %d mutated (%.1f%%)", gene, n_mut, 100 * n_mut / len(patient_labels))


if __name__ == "__main__":
    main()

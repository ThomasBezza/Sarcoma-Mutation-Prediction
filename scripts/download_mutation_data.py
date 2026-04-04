"""Download TP53, NTRK1, and PIK3CA mutation status for TCGA-LUAD from cBioPortal."""

import json
import sys
from pathlib import Path

import pandas as pd
import requests

BASE_URL = "https://www.cbioportal.org/api"
STUDY_ID = "luad_tcga_pan_can_atlas_2018"
MOLECULAR_PROFILE_ID = f"{STUDY_ID}_mutations"
SAMPLE_LIST_ID = f"{STUDY_ID}_sequenced"

TARGET_GENES = {
    "TP53": 7157,
    "NTRK1": 4914,
    "PIK3CA": 5290,
}

HEADERS = {"Accept": "application/json", "Content-Type": "application/json"}
OUTPUT_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"


def api_get(endpoint: str, params: dict | None = None) -> list:
    url = f"{BASE_URL}{endpoint}"
    resp = requests.get(url, headers=HEADERS, params=params, timeout=60)
    resp.raise_for_status()
    return resp.json()


def api_post(endpoint: str, body: dict) -> list:
    url = f"{BASE_URL}{endpoint}"
    resp = requests.post(url, headers=HEADERS, json=body, timeout=120)
    resp.raise_for_status()
    return resp.json()


def fetch_sequenced_samples() -> pd.DataFrame:
    data = api_get(
        f"/studies/{STUDY_ID}/samples",
        params={"projection": "SUMMARY", "pageSize": 10_000},
    )
    df = pd.DataFrame(data)[["sampleId", "patientId"]]

    sequenced_ids = set(
        api_get(f"/sample-lists/{SAMPLE_LIST_ID}/sample-ids")
    )
    df = df[df["sampleId"].isin(sequenced_ids)].reset_index(drop=True)
    print(f"Sequenced samples: {len(df)}")
    return df


def fetch_mutations() -> pd.DataFrame:
    entrez_ids = list(TARGET_GENES.values())
    body = {
        "entrezGeneIds": entrez_ids,
        "sampleListId": SAMPLE_LIST_ID,
    }
    data = api_post(
        f"/molecular-profiles/{MOLECULAR_PROFILE_ID}/mutations/fetch",
        body=body,
    )
    if not data:
        print("WARNING: No mutations returned from API.")
        return pd.DataFrame()

    df = pd.DataFrame(data)
    print(f"Total mutation calls returned: {len(df)}")
    return df


def fetch_gene_panel_data() -> pd.DataFrame:
    body = {"sampleListId": SAMPLE_LIST_ID}
    data = api_post(
        f"/molecular-profiles/{MOLECULAR_PROFILE_ID}/gene-panel-data/fetch",
        body=body,
    )
    return pd.DataFrame(data)


def get_genes_in_panel(panel_id: str) -> set[int]:
    data = api_get(f"/gene-panels/{panel_id}")
    return {g["entrezGeneId"] for g in data.get("genes", [])}


def identify_samples_with_complete_coverage(
    panel_df: pd.DataFrame,
) -> set[str]:
    required_entrez = set(TARGET_GENES.values())
    panel_cache: dict[str, set[int]] = {}
    covered_samples: set[str] = set()

    for _, row in panel_df.iterrows():
        sample_id = row["sampleId"]
        panel_id = row.get("genePanelId")

        if pd.isna(panel_id) or panel_id == "" or panel_id is None:
            covered_samples.add(sample_id)
            continue

        if panel_id not in panel_cache:
            panel_cache[panel_id] = get_genes_in_panel(panel_id)

        if required_entrez.issubset(panel_cache[panel_id]):
            covered_samples.add(sample_id)

    return covered_samples


def build_binary_labels(
    samples_df: pd.DataFrame,
    mutations_df: pd.DataFrame,
    covered_samples: set[str],
) -> pd.DataFrame:
    entrez_to_gene = {v: k for k, v in TARGET_GENES.items()}

    samples_df = samples_df[samples_df["sampleId"].isin(covered_samples)].copy()

    all_patients = samples_df["patientId"].unique()
    print(f"Patients with at least one covered sample: {len(all_patients)}")

    gene_cols = [f"{g}_mutated" for g in TARGET_GENES]
    records = []

    for patient_id in all_patients:
        patient_samples = samples_df.loc[
            samples_df["patientId"] == patient_id, "sampleId"
        ].tolist()

        row = {"patient_id": patient_id}
        for gene_name, entrez_id in TARGET_GENES.items():
            col = f"{gene_name}_mutated"
            if mutations_df.empty:
                row[col] = 0
                continue
            has_mut = mutations_df[
                (mutations_df["sampleId"].isin(patient_samples))
                & (mutations_df["entrezGeneId"] == entrez_id)
            ].shape[0] > 0
            row[col] = int(has_mut)
        records.append(row)

    labels_df = pd.DataFrame(records, columns=["patient_id"] + gene_cols)
    labels_df.sort_values("patient_id", inplace=True)
    labels_df.reset_index(drop=True, inplace=True)
    return labels_df


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("Downloading TCGA-LUAD mutation data from cBioPortal")
    print("=" * 60)

    print("\n[1/5] Fetching sequenced sample list ...")
    samples_df = fetch_sequenced_samples()

    print("\n[2/5] Fetching mutations for TP53, NTRK1, PIK3CA ...")
    mutations_df = fetch_mutations()

    print("\n[3/5] Fetching gene panel data to validate coverage ...")
    panel_df = fetch_gene_panel_data()
    print(f"Gene panel records returned: {len(panel_df)}")

    print("\n[4/5] Checking gene coverage and removing missing calls ...")
    covered_samples = identify_samples_with_complete_coverage(panel_df)
    n_total = len(samples_df)
    n_covered = len(
        samples_df[samples_df["sampleId"].isin(covered_samples)]
    )
    n_dropped = n_total - n_covered
    print(f"Samples with complete coverage: {n_covered}/{n_total}")
    print(f"Samples dropped (missing calls): {n_dropped}")

    print("\n[5/5] Building patient-level binary labels ...")
    labels_df = build_binary_labels(samples_df, mutations_df, covered_samples)

    print(f"\nFinal patient count: {len(labels_df)}")
    for gene in TARGET_GENES:
        col = f"{gene}_mutated"
        n_mut = labels_df[col].sum()
        pct = 100 * n_mut / len(labels_df) if len(labels_df) > 0 else 0
        print(f"  {gene}: {n_mut}/{len(labels_df)} mutated ({pct:.1f}%)")

    status_path = OUTPUT_DIR / "luad_tcga_mutation_status.csv"
    labels_df.to_csv(status_path, index=False)
    print(f"\nSaved binary labels -> {status_path}")

    if not mutations_df.empty:
        detail_path = OUTPUT_DIR / "luad_tcga_mutations_detailed.csv"
        mutations_df.to_csv(detail_path, index=False)
        print(f"Saved detailed mutations -> {detail_path}")

    print("\nDone.")


if __name__ == "__main__":
    main()

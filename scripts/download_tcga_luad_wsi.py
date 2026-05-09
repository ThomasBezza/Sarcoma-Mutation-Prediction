#!/usr/bin/env python3
"""Download TCGA-LUAD diagnostic FFPE whole slide images (.svs) from the GDC portal,
deduplicated to one representative slide per patient."""

import argparse
import json
import logging
import time
from pathlib import Path

import pandas as pd
import requests
from tqdm import tqdm
import re

GDC_FILES_ENDPOINT = "https://api.gdc.cancer.gov/files"
GDC_DATA_ENDPOINT = "https://api.gdc.cancer.gov/data"

def load_labeled_patient_ids(labels_csv: str, target_gene: str | None = None) -> set[str]:
    df = pd.read_csv(labels_csv)

    if "patient_id" not in df.columns:
        raise ValueError(f"'patient_id' column not found in {labels_csv}")

    if target_gene is not None:
        if target_gene not in df.columns:
            raise ValueError(f"'{target_gene}' column not found in {labels_csv}")
        df = df[df[target_gene] == 1].copy()

    return set(df["patient_id"].astype(str).unique())

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
log = logging.getLogger(__name__)


def query_diagnostic_slides() -> list[dict]:
    filters = {
        "op": "and",
        "content": [
            {
                "op": "in",
                "content": {
                    "field": "cases.project.project_id",
                    "value": ["TCGA-LUAD"],
                },
            },
            {
                "op": "in",
                "content": {
                    "field": "files.data_type",
                    "value": ["Slide Image"],
                },
            },
            {
                "op": "in",
                "content": {
                    "field": "files.experimental_strategy",
                    "value": ["Diagnostic Slide"],
                },
            },
            {
                "op": "in",
                "content": {
                    "field": "files.data_format",
                    "value": ["SVS"],
                },
            },
        ],
    }

    fields = [
        "file_id",
        "file_name",
        "md5sum",
        "file_size",
        "state",
        "cases.submitter_id",
        "cases.case_id",
    ]

    params = {
        "filters": filters,
        "fields": ",".join(fields),
        "format": "JSON",
        "size": "10000",
    }

    log.info("Querying GDC for TCGA-LUAD diagnostic slides...")
    resp = requests.post(
        GDC_FILES_ENDPOINT,
        headers={"Content-Type": "application/json"},
        json=params,
        timeout=120,
    )
    resp.raise_for_status()

    data = resp.json()["data"]
    hits = data["hits"]
    total = data["pagination"]["total"]
    log.info("GDC returned %d files (pagination total: %d)", len(hits), total)
    if len(hits) < total:
        log.warning(
            "GDC returned only %d of %d total files — results are INCOMPLETE. "
            "Increase the 'size' parameter or add pagination.",
            len(hits), total,
        )
    return hits


def parse_hits(hits: list[dict]) -> pd.DataFrame:
    rows = []
    for h in hits:
        cases = h.get("cases", [{}])
        case = cases[0] if cases else {}
        rows.append(
            {
                "id": h["file_id"],
                "filename": h.get("file_name", ""),
                "md5": h.get("md5sum", ""),
                "size": h.get("file_size", 0),
                "state": h.get("state", ""),
                "patient_id": case.get("submitter_id", ""),
                "case_id": case.get("case_id", ""),
            }
        )
    return pd.DataFrame(rows)

def slide_priority(filename: str) -> tuple[int, int, str]:

    name = filename.upper()
    sample_type_rank = 1

    if "-01Z-" in name:
        sample_type_rank = 0
    dx_match = re.search(r"-DX(\d+)", name)
    if dx_match:
        dx_rank = int(dx_match.group(1))
    else:
        dx_rank = 999
    return (sample_type_rank, dx_rank, name)

def deduplicate_per_patient(df: pd.DataFrame) -> pd.DataFrame:

    before = len(df)

    df = df.copy()
    df["slide_priority"] = df["filename"].apply(slide_priority)
    df = df.sort_values(by=["patient_id", "slide_priority", "size"], ascending=[True, True, False],)
    df = df.drop_duplicates(subset="patient_id", keep="first")
    df = df.drop(columns=["slide_priority"])
    df = df.sort_values("patient_id").reset_index(drop=True)

    removed = before - len(df)
    log.info("Deduplicated: %d slides -> %d unique patients (%d duplicates removed)", before, len(df), removed)

    return df


def download_file(id: str, filename: str, expected_size: int, output_dir: Path, retries: int = 3):
    dest = output_dir / filename
    if dest.exists() and dest.stat().st_size == expected_size:
        return True

    url = f"{GDC_DATA_ENDPOINT}/{id}"
    for attempt in range(1, retries + 1):
        try:
            with requests.get(url, stream=True, timeout=300) as r:
                r.raise_for_status()
                total = int(r.headers.get("Content-Length", 0)) or expected_size
                with open(dest, "wb") as f, tqdm(
                    total=total,
                    unit="B",
                    unit_scale=True,
                    desc=filename,
                    leave=False,
                ) as pbar:
                    for chunk in r.iter_content(chunk_size=8192 * 16):
                        f.write(chunk)
                        pbar.update(len(chunk))
            return True
        except (requests.RequestException, IOError) as exc:
            log.warning("Attempt %d/%d failed for %s: %s", attempt, retries, filename, exc)
            if attempt < retries:
                time.sleep(2 ** attempt)
            else:
                log.error("Failed to download %s after %d attempts", filename, retries)
                if dest.exists():
                    dest.unlink()
                return False


def main():
    parser = argparse.ArgumentParser(description="Download TCGA-LUAD diagnostic FFPE WSIs from GDC")
    parser.add_argument("--output-dir", default="data/raw/tcga_luad_wsi")
    parser.add_argument("--manifest-only", action="store_true")
    parser.add_argument("--max-files", type=int, default=None)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--labels-csv", default="data/raw/mutations/tcga_luad_mutation_labels.csv", help="CSV file containing labeled patient IDs to keep",)
    parser.add_argument("--target-gene",default=None,help="Optional gene column in labels CSV to restrict to mutated patients only",)
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    hits = query_diagnostic_slides()
    df = parse_hits(hits)
    labeled_patient_ids = load_labeled_patient_ids(args.labels_csv, args.target_gene)
    before = len(df)
    df = df[df["patient_id"].isin(labeled_patient_ids)].copy()
    log.info("Filtered slides to labeled patients: %d -> %d rows", before, len(df),)
    df = deduplicate_per_patient(df)

    manifest_suffix = args.target_gene if args.target_gene else "all_labeled"

    manifest_path = output_dir / f"manifest_{manifest_suffix}.csv"
    metadata_path = output_dir / f"metadata_{manifest_suffix}.csv"

    manifest_cols = ["id", "filename", "md5", "size", "state"]
    metadata_cols = ["patient_id", "case_id", "id", "filename", "md5", "size", "state"]

    df[manifest_cols].to_csv(manifest_path, index=False, sep="\t")
    df[metadata_cols].to_csv(metadata_path, index=False, sep="\t")

    log.info("Manifest saved to %s (%d slides)", manifest_path, len(df))
    log.info("Metadata saved to %s (%d slides)", metadata_path, len(df))

    if args.manifest_only:
        log.info("--manifest-only set; skipping downloads.")
        return

    to_download = df
    if args.max_files is not None:
        to_download = df.head(args.max_files)

    if args.dry_run:
        total_gb = to_download["size"].sum() / 1e9
        log.info("Dry run: would download %d files (%.1f GB total)", len(to_download), total_gb)
        for _, row in to_download.iterrows():
            print(f"  {row['filename']}  ({row['size'] / 1e6:.0f} MB)")
        return

    log.info("Downloading %d SVS files...", len(to_download))
    success, fail = 0, 0
    for _, row in tqdm(to_download.iterrows(), total=len(to_download), desc="Overall"):
        ok = download_file(row["id"], row["filename"], row["size"], output_dir)
        if ok:
            success += 1
        else:
            fail += 1

    log.info("Done. %d succeeded, %d failed.", success, fail)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Download TCGA-LUAD diagnostic FFPE whole slide images (.svs) from the GDC portal,
deduplicated to one representative slide per patient."""

import argparse
import json
import logging
import os
import time
from pathlib import Path

import pandas as pd
import requests
from tqdm import tqdm

GDC_FILES_ENDPOINT = "https://api.gdc.cancer.gov/files"
GDC_DATA_ENDPOINT = "https://api.gdc.cancer.gov/data"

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
        "file_size",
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
    )
    resp.raise_for_status()

    data = resp.json()["data"]
    hits = data["hits"]
    log.info("GDC returned %d files (pagination total: %d)", len(hits), data["pagination"]["total"])
    return hits


def parse_hits(hits: list[dict]) -> pd.DataFrame:
    rows = []
    for h in hits:
        cases = h.get("cases", [{}])
        case = cases[0] if cases else {}
        rows.append(
            {
                "file_id": h["file_id"],
                "file_name": h.get("file_name", ""),
                "file_size_bytes": h.get("file_size", 0),
                "patient_id": case.get("submitter_id", ""),
                "case_id": case.get("case_id", ""),
            }
        )
    return pd.DataFrame(rows)


def deduplicate_per_patient(df: pd.DataFrame) -> pd.DataFrame:
    before = len(df)
    df = df.sort_values("file_size_bytes", ascending=False)
    df = df.drop_duplicates(subset="patient_id", keep="first")
    df = df.sort_values("patient_id").reset_index(drop=True)
    removed = before - len(df)
    log.info(
        "Deduplicated: %d slides -> %d unique patients (%d duplicates removed)",
        before,
        len(df),
        removed,
    )
    return df


def download_file(file_id: str, file_name: str, expected_size: int, output_dir: Path, retries: int = 3):
    dest = output_dir / file_name
    if dest.exists() and dest.stat().st_size == expected_size:
        return True

    url = f"{GDC_DATA_ENDPOINT}/{file_id}"
    for attempt in range(1, retries + 1):
        try:
            with requests.get(url, stream=True, timeout=300) as r:
                r.raise_for_status()
                total = int(r.headers.get("Content-Length", 0)) or expected_size
                with open(dest, "wb") as f, tqdm(
                    total=total,
                    unit="B",
                    unit_scale=True,
                    desc=file_name,
                    leave=False,
                ) as pbar:
                    for chunk in r.iter_content(chunk_size=8192 * 16):
                        f.write(chunk)
                        pbar.update(len(chunk))
            return True
        except (requests.RequestException, IOError) as exc:
            log.warning("Attempt %d/%d failed for %s: %s", attempt, retries, file_name, exc)
            if attempt < retries:
                time.sleep(2 ** attempt)
            else:
                log.error("Failed to download %s after %d attempts", file_name, retries)
                if dest.exists():
                    dest.unlink()
                return False


def main():
    parser = argparse.ArgumentParser(description="Download TCGA-LUAD diagnostic FFPE WSIs from GDC")
    parser.add_argument("--output-dir", default="data/raw/tcga_luad_wsi")
    parser.add_argument("--manifest-only", action="store_true")
    parser.add_argument("--max-files", type=int, default=None)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    hits = query_diagnostic_slides()
    df = parse_hits(hits)
    df = deduplicate_per_patient(df)

    manifest_path = output_dir / "manifest.csv"
    df.to_csv(manifest_path, index=False)
    log.info("Manifest saved to %s (%d slides)", manifest_path, len(df))

    if args.manifest_only:
        log.info("--manifest-only set; skipping downloads.")
        return

    to_download = df
    if args.max_files is not None:
        to_download = df.head(args.max_files)

    if args.dry_run:
        total_gb = to_download["file_size_bytes"].sum() / 1e9
        log.info("Dry run: would download %d files (%.1f GB total)", len(to_download), total_gb)
        for _, row in to_download.iterrows():
            print(f"  {row['file_name']}  ({row['file_size_bytes'] / 1e6:.0f} MB)")
        return

    log.info("Downloading %d SVS files...", len(to_download))
    success, fail = 0, 0
    for _, row in tqdm(to_download.iterrows(), total=len(to_download), desc="Overall"):
        ok = download_file(row["file_id"], row["file_name"], row["file_size_bytes"], output_dir)
        if ok:
            success += 1
        else:
            fail += 1

    log.info("Done. %d succeeded, %d failed.", success, fail)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Query and download one deterministic diagnostic FFPE WSI per TCGA-LUAD patient."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import re
import time
from pathlib import Path
from typing import Any

import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from tqdm import tqdm
from urllib3.util.retry import Retry

from validation import atomic_write_csv, atomic_write_json, sha256_file, utc_now


GDC_FILES_ENDPOINT = "https://api.gdc.cancer.gov/files"
GDC_DATA_ENDPOINT = "https://api.gdc.cancer.gov/data"
REQUEST_TIMEOUT = 120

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
    session.mount("https://", HTTPAdapter(max_retries=retry))
    return session


def gdc_filters() -> dict[str, Any]:
    return {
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
            {
                "op": "in",
                "content": {
                    "field": "cases.samples.sample_type",
                    "value": ["Primary Tumor"],
                },
            },
            {
                "op": "in",
                "content": {
                    "field": "cases.samples.preservation_method",
                    "value": ["FFPE"],
                },
            },
        ],
    }


def query_diagnostic_slides(
    session: requests.Session, *, page_size: int = 200
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    fields = [
        "file_id",
        "file_name",
        "md5sum",
        "file_size",
        "state",
        "cases.submitter_id",
        "cases.case_id",
        "cases.samples.sample_type",
        "cases.samples.preservation_method",
    ]
    filters = gdc_filters()
    hits: list[dict[str, Any]] = []
    offset = 0
    total: int | None = None
    while total is None or offset < total:
        payload = {
            "filters": filters,
            "fields": ",".join(fields),
            "format": "JSON",
            "size": str(page_size),
            "from": str(offset),
            "sort": "file_id:asc",
        }
        response = session.post(
            GDC_FILES_ENDPOINT,
            headers={"Content-Type": "application/json"},
            json=payload,
            timeout=REQUEST_TIMEOUT,
        )
        response.raise_for_status()
        data = response.json()["data"]
        page = data["hits"]
        page_total = int(data["pagination"]["total"])
        if total is None:
            total = page_total
        elif page_total != total:
            raise RuntimeError(
                f"GDC result count changed during pagination: {total} -> {page_total}"
            )
        hits.extend(page)
        if not page:
            break
        offset += len(page)
    if total is None or len(hits) != total:
        raise RuntimeError(f"Incomplete GDC query: fetched {len(hits)} of {total}")
    ids = [hit["file_id"] for hit in hits]
    if len(ids) != len(set(ids)):
        raise RuntimeError("GDC pagination returned duplicate file IDs")
    query_metadata = {
        "endpoint": GDC_FILES_ENDPOINT,
        "filters": filters,
        "fields": fields,
        "page_size": page_size,
        "total": total,
    }
    log.info("Fetched all %d eligible GDC files", total)
    return hits, query_metadata


def parse_hits(hits: list[dict[str, Any]]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for hit in hits:
        cases = hit.get("cases", [])
        if len(cases) != 1:
            raise RuntimeError(
                f"Expected one case for GDC file {hit.get('file_id')}, found {len(cases)}"
            )
        case = cases[0]
        samples = case.get("samples", [])
        eligible_samples = [
            sample
            for sample in samples
            if sample.get("sample_type") == "Primary Tumor"
            and sample.get("preservation_method") == "FFPE"
        ]
        if not eligible_samples:
            raise RuntimeError(
                f"GDC filter returned non-primary/non-FFPE file {hit.get('file_id')}"
            )
        rows.append(
            {
                "patient_id": case.get("submitter_id"),
                "case_id": case.get("case_id"),
                "slide_uuid": hit["file_id"],
                "filename": hit["file_name"],
                "md5": hit["md5sum"],
                "size": int(hit["file_size"]),
                "state": hit["state"],
                "sample_type": "Primary Tumor",
                "preservation_method": "FFPE",
            }
        )
    frame = pd.DataFrame(rows)
    required = [
        "patient_id",
        "case_id",
        "slide_uuid",
        "filename",
        "md5",
        "size",
        "state",
    ]
    if frame[required].isna().any().any():
        raise RuntimeError("GDC response contains missing required slide metadata")
    return frame


def slide_priority(row: pd.Series) -> tuple[int, int, int, str, str]:
    name = str(row["filename"]).upper()
    dx_match = re.search(r"-DX(\d+)", name)
    dx_rank = int(dx_match.group(1)) if dx_match else 999
    sample_rank = 0 if "-01Z-" in name else 1
    state_rank = 0 if str(row["state"]).lower() == "released" else 1
    return state_rank, sample_rank, dx_rank, name, str(row["slide_uuid"])


def deduplicate_per_patient(frame: pd.DataFrame) -> pd.DataFrame:
    if frame["patient_id"].isna().any():
        raise RuntimeError("Cannot deduplicate slides with missing patient IDs")
    ranked = frame.copy()
    ranked["_priority"] = ranked.apply(slide_priority, axis=1)
    ranked = ranked.sort_values(["patient_id", "_priority"])
    selected = (
        ranked.drop_duplicates("patient_id", keep="first")
        .drop(columns="_priority")
        .sort_values("patient_id")
        .reset_index(drop=True)
    )
    if selected["patient_id"].duplicated().any():
        raise RuntimeError("One-patient/one-slide selection failed")
    log.info(
        "Selected %d patients from %d candidate slides",
        len(selected),
        len(frame),
    )
    return selected


def load_patient_ids(csv_path: str | Path) -> set[str]:
    frame = pd.read_csv(csv_path)
    if "patient_id" not in frame.columns:
        raise ValueError(f"'patient_id' column not found in {csv_path}")
    if frame["patient_id"].isna().any() or frame["patient_id"].duplicated().any():
        raise ValueError("Mutation label table must contain unique non-null patient IDs")
    return set(frame["patient_id"].astype(str))


def md5_file(path: str | Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.md5()
    with Path(path).open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def valid_download(
    path: Path, expected_size: int, expected_md5: str
) -> bool:
    return (
        path.is_file()
        and path.stat().st_size == int(expected_size)
        and md5_file(path).lower() == str(expected_md5).lower()
    )


def download_file(
    session: requests.Session,
    slide_uuid: str,
    filename: str,
    expected_size: int,
    expected_md5: str,
    output_dir: Path,
    *,
    retries: int = 3,
) -> bool:
    destination = output_dir / filename
    temporary = destination.with_suffix(destination.suffix + ".part")
    if destination.exists():
        if valid_download(destination, expected_size, expected_md5):
            return True
        raise RuntimeError(
            f"Existing download failed integrity validation: {destination}"
        )

    url = f"{GDC_DATA_ENDPOINT}/{slide_uuid}"
    for attempt in range(1, retries + 1):
        try:
            with session.get(url, stream=True, timeout=600) as response:
                response.raise_for_status()
                total = int(response.headers.get("Content-Length", 0)) or expected_size
                with temporary.open("wb") as handle, tqdm(
                    total=total,
                    unit="B",
                    unit_scale=True,
                    desc=filename,
                    leave=False,
                ) as progress:
                    for chunk in response.iter_content(chunk_size=1024 * 1024):
                        if chunk:
                            handle.write(chunk)
                            progress.update(len(chunk))
            if not valid_download(temporary, expected_size, expected_md5):
                raise IOError("downloaded file failed size or MD5 validation")
            os.replace(temporary, destination)
            return True
        except (requests.RequestException, OSError) as exc:
            temporary.unlink(missing_ok=True)
            log.warning(
                "Attempt %d/%d failed for %s: %s",
                attempt,
                retries,
                filename,
                exc,
            )
            if attempt < retries:
                time.sleep(2**attempt)
    return False


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default="data/slides")
    parser.add_argument("--manifest-only", action="store_true")
    parser.add_argument("--max-files", type=int)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--mutations",
        default="data/mutations/labels.csv",
        help="Complete mutation-label CSV used to define eligible patients",
    )
    parser.add_argument(
        "--all-eligible",
        action="store_true",
        help="Do not restrict the GDC manifest to patients in --mutations",
    )
    parser.add_argument(
        "--cohort",
        help=(
            "Optional CSV with patient_id; preserve the complete selected-slide "
            "manifest but download only this cohort"
        ),
    )
    parser.add_argument(
        "--use-existing",
        action="store_true",
        help=(
            "Download from the existing hash-verified selected.csv "
            "without issuing or rewriting the GDC query"
        ),
    )
    parser.add_argument("--page-size", type=int, default=200)
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    session = request_session()
    selected_path = output_dir / "selected.csv"
    manifest_path = output_dir / "manifest.tsv"
    provenance_path = output_dir / "provenance.json"
    candidates_path = output_dir / "candidates.csv"
    if args.use_existing:
        if not selected_path.is_file() or not provenance_path.is_file():
            raise SystemExit(
                "--use-existing requires selected.csv and provenance.json"
            )
        with provenance_path.open() as handle:
            provenance = json.load(handle)
        expected_hash = provenance.get("selected_sha256")
        if not expected_hash or sha256_file(selected_path) != expected_hash:
            raise SystemExit("Existing selected.csv fails its recorded SHA-256")
        selected = pd.read_csv(selected_path)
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
        if not required <= set(selected):
            raise SystemExit("Existing selected.csv is missing required columns")
        if selected["patient_id"].duplicated().any():
            raise SystemExit(
                "Existing selected.csv violates one-patient/one-slide"
            )
        log.info(
            "Using frozen, hash-verified %d-slide manifest", len(selected)
        )
    else:
        hits, query_metadata = query_diagnostic_slides(
            session, page_size=args.page_size
        )
        candidates = parse_hits(hits)
        atomic_write_csv(candidates_path, candidates)

        if not args.all_eligible:
            labeled_ids = load_patient_ids(args.mutations)
            before = len(candidates)
            candidates = candidates[
                candidates["patient_id"].isin(labeled_ids)
            ].copy()
            log.info(
                "Restricted %d -> %d files to profiled patients",
                before,
                len(candidates),
            )
        selected = deduplicate_per_patient(candidates)
        atomic_write_csv(selected_path, selected)
        atomic_write_csv(
            manifest_path,
            selected[["slide_uuid", "filename", "md5", "size", "state"]].rename(
                columns={"slide_uuid": "id"}
            ),
            sep="\t",
        )
        provenance = {
            "schema_version": 1,
            "created_at": utc_now(),
            "query": query_metadata,
            "mutations": None if args.all_eligible else str(args.mutations),
            "n_candidates": len(candidates),
            "n_selected_patients": len(selected),
            "candidates_sha256": sha256_file(candidates_path),
            "selected_sha256": sha256_file(selected_path),
            "manifest_sha256": sha256_file(manifest_path),
        }
        atomic_write_json(provenance_path, provenance)
        log.info(
            "Saved deterministic %d-slide manifest to %s",
            len(selected),
            selected_path,
        )

    to_download = selected
    if args.cohort:
        download_ids = load_patient_ids(args.cohort)
        missing = download_ids - set(selected["patient_id"])
        if missing:
            raise SystemExit(
                f"{len(missing)} requested patients lack selected GDC slides: "
                f"{sorted(missing)}"
            )
        to_download = selected[
            selected["patient_id"].isin(download_ids)
        ].reset_index(drop=True)
    if args.max_files:
        to_download = to_download.head(args.max_files)
    download_plan = {
        "schema_version": 1,
        "created_at": utc_now(),
        "selected_sha256": sha256_file(selected_path),
        "cohort_path": args.cohort,
        "cohort_sha256": (
            sha256_file(args.cohort)
            if args.cohort
            else None
        ),
        "max_files": args.max_files,
        "n_files": len(to_download),
    }
    atomic_write_json(output_dir / "download.json", download_plan)

    if args.manifest_only:
        return
    if args.dry_run:
        log.info(
            "Would download %d files (%.1f GB)",
            len(to_download),
            to_download["size"].sum() / 1e9,
        )
        return

    failures: list[str] = []
    for row in tqdm(
        to_download.itertuples(index=False),
        total=len(to_download),
        desc="Slides",
    ):
        if not download_file(
            session,
            row.slide_uuid,
            row.filename,
            row.size,
            row.md5,
            output_dir,
        ):
            failures.append(row.slide_uuid)
    if failures:
        raise SystemExit(
            f"{len(failures)} downloads failed integrity checks: {failures}"
        )
    log.info("Downloaded and verified all %d requested slides", len(to_download))


if __name__ == "__main__":
    main()

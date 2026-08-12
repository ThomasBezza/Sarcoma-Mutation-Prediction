#!/usr/bin/env python3
"""Validate a training run and its registered artifacts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from validation import GENES, METHODS, ValidationError, validate_run


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", help="Path under results/<run_id>")
    parser.add_argument(
        "--methods",
        default=",".join(METHODS),
        help="Comma-separated required methods",
    )
    parser.add_argument(
        "--genes",
        default=",".join(GENES),
        help="Comma-separated required genes",
    )
    parser.add_argument(
        "--allow-draft",
        action="store_true",
        help="Validate artifacts without requiring manifest status=complete",
    )
    args = parser.parse_args()

    methods = tuple(item.strip() for item in args.methods.split(",") if item.strip())
    genes = tuple(item.strip() for item in args.genes.split(",") if item.strip())
    try:
        report = validate_run(
            Path(args.run_dir),
            required_methods=methods,
            required_genes=genes,
            allow_draft=args.allow_draft,
        )
    except ValidationError as exc:
        raise SystemExit(f"INVALID RUN: {exc}") from exc
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

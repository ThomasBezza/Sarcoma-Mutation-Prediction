#!/usr/bin/env python3
"""Create an empty provenance-locked training run."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from validation import ValidationError, create_run


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_id", help="Unique directory name under results")
    parser.add_argument(
        "--cohort",
        default="data/cohorts/cohort_343.csv",
        help="Validated cohort CSV",
    )
    parser.add_argument("--description", default="")
    args = parser.parse_args()

    try:
        manifest = create_run(
            Path("results") / args.run_id,
            args.cohort,
            description=args.description,
        )
    except ValidationError as exc:
        raise SystemExit(f"Could not create run: {exc}") from exc
    print(json.dumps(manifest, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()

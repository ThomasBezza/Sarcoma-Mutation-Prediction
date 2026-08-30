#!/usr/bin/env python3
"""Standalone paired DeLong for the pre-registered coordinate-shuffle ablation.

The Stage-2 path in docs/prereg_coordinate_shuffle.md needs LongNet vs
LongNetShuffled at a second tile density without re-running all eight methods,
which ``analyze_results.py`` requires before it will compute statistics. This
script reads out-of-fold prediction tables directly and applies exactly the
pre-registered decision logic:

  * paired DeLong, LongNet vs LongNetShuffled, per gene, per permutation seed;
  * Benjamini-Hochberg within the 6-test ``matched_controls`` family
    (3 genes x {MeanPool768, LongNetShuffled}) -- the family is rebuilt per
    seed, so its size never changes;
  * the decision statistic is the LEAST-FAVOURABLE (largest) ``p_bh`` across
    seeds, reported beside the median delta and its min-max range.

It re-uses ``analyze_results`` for the DeLong and BH implementations rather
than reimplementing them, so Stage 1 and Stage 2 cannot silently disagree.

This script decides nothing on its own: it prints the pre-registered verdict
for each gene and writes a table. Written before Stage 1 reported, as the
pre-registration requires.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from analyze_results import bh_adjust, delong_pvalue, paired_delta_interval
from validation import GENES, MATCHED_CONTROL_METHODS, ValidationError

REFERENCE = "LongNet"
SHUFFLED = "LongNetShuffled"
FAMILY_SIZE = len(GENES) * len(MATCHED_CONTROL_METHODS)  # 6, as pre-registered
ALPHA = 0.05


def seed_oof_dir(run_dir: Path, seed: int) -> Path:
    """Where train_classical.py writes the OOF table for one shuffle seed.

    Every seed trains as the registered method ``LongNetShuffled``, so all
    seeds would otherwise collide on one immutable OOF path. Seed 0 is the
    canonical run and writes the primary ``oof/``; seeds > 0 are diagnostic
    profiles and land under ``diagnostics/shuffleseed<N>/oof/`` -- mirroring
    ``train_classical.py``'s descriptor namespacing exactly.
    """
    return (
        run_dir / "oof" if seed == 0
        else run_dir / "diagnostics" / f"shuffleseed{seed}" / "oof"
    )


def load_oof(oof_dir: Path, gene: str, method: str) -> pd.DataFrame:
    path = oof_dir / f"{gene}_{method}_oof.csv"
    if not path.is_file():
        raise ValidationError(f"Missing out-of-fold table: {path}")
    frame = pd.read_csv(path).sort_values("patient_id").reset_index(drop=True)
    for column in ("patient_id", "true_label", "pred_prob"):
        if column not in frame:
            raise ValidationError(f"{path} lacks required column {column!r}")
    return frame


def aligned(reference: pd.DataFrame, other: pd.DataFrame, label: str):
    """Shared patients, identical order, identical labels -- or refuse."""
    if not reference["patient_id"].equals(other["patient_id"]):
        raise ValidationError(f"{label}: patient sets differ from {REFERENCE}")
    labels = reference["true_label"].to_numpy(dtype=int)
    if not np.array_equal(labels, other["true_label"].to_numpy(dtype=int)):
        raise ValidationError(f"{label}: labels differ from {REFERENCE}")
    if len(np.unique(labels)) != 2:
        raise ValidationError(f"{label}: out-of-fold labels are single-class")
    return labels, other["pred_prob"].to_numpy(dtype=float)


def rows_for_seed(
    run_dir: Path, seed: int, n_bootstrap: int, seed_rng: int
) -> list[dict[str, Any]]:
    """One rebuilt 6-test matched_controls family for a single shuffle seed."""
    rows: list[dict[str, Any]] = []
    primary = run_dir / "oof"
    for gene in GENES:
        # LongNet and MeanPool768 are seed-independent: always the primary run.
        reference = load_oof(primary, gene, REFERENCE)
        reference_probability = reference["pred_prob"].to_numpy(dtype=float)
        for baseline in MATCHED_CONTROL_METHODS:
            oof_dir = seed_oof_dir(run_dir, seed) if baseline == SHUFFLED else primary
            label = f"{gene}/{baseline}" + (f" seed{seed}" if baseline == SHUFFLED else "")
            labels, baseline_probability = aligned(
                reference, load_oof(oof_dir, gene, baseline), label
            )
            auc_reference, auc_baseline, p_value = delong_pvalue(
                labels, reference_probability, baseline_probability
            )
            delta, lower, upper = paired_delta_interval(
                labels,
                reference_probability,
                baseline_probability,
                n_bootstrap=n_bootstrap,
                seed=seed_rng,
            )
            rows.append(
                {
                    "shuffle_seed": seed,
                    "gene": gene,
                    "baseline": baseline,
                    "oof_dir": str(oof_dir),
                    "n": len(labels),
                    "n_positive": int(labels.sum()),
                    "auc_longnet": auc_reference,
                    "auc_baseline": auc_baseline,
                    "delta_auc": delta,
                    "delta_auc_ci_lower": lower,
                    "delta_auc_ci_upper": upper,
                    "p_delong": p_value,
                }
            )
    if len(rows) != FAMILY_SIZE:
        raise ValidationError(
            f"matched_controls family must hold {FAMILY_SIZE} tests, built {len(rows)}"
        )
    frame = pd.DataFrame(rows)
    frame["p_bh"] = bh_adjust(frame["p_delong"].to_numpy())
    frame["family_size"] = FAMILY_SIZE
    return frame.to_dict(orient="records")


def verdict(delta_median: float, p_worst: float) -> str:
    """The pre-registered decision rule, including the amended bug arm."""
    if p_worst >= ALPHA:
        return "null"
    return "supports_spatial_claim" if delta_median > 0 else "bug"


def summarize(per_seed: pd.DataFrame) -> pd.DataFrame:
    shuffled = per_seed[per_seed["baseline"] == SHUFFLED]
    summary = []
    for gene in GENES:
        subset = shuffled[shuffled["gene"] == gene]
        deltas = subset["delta_auc"].to_numpy(dtype=float)
        p_worst = float(subset["p_bh"].max())
        delta_median = float(np.median(deltas))
        summary.append(
            {
                "gene": gene,
                "k_seeds": len(subset),
                "delta_median": delta_median,
                "delta_min": float(deltas.min()),
                "delta_max": float(deltas.max()),
                "p_bh_worst": p_worst,
                "p_bh_best": float(subset["p_bh"].min()),
                "family_size": FAMILY_SIZE,
                "alpha": ALPHA,
                "verdict": verdict(delta_median, p_worst),
            }
        )
    return pd.DataFrame(summary)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True)
    parser.add_argument(
        "--shuffle-seeds",
        default="0,1,2,3,4",
        help="Pre-registered K=5 permutation seeds",
    )
    parser.add_argument("--n-bootstrap", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--output-dir",
        default="",
        help="Defaults to <run-dir>/diagnostics/shuffle_delong",
    )
    args = parser.parse_args()

    run_dir = Path(args.run_dir)
    seeds = [int(s.strip()) for s in args.shuffle_seeds.split(",") if s.strip()]
    if not seeds:
        raise SystemExit("--shuffle-seeds must name at least one seed")
    if len(set(seeds)) != len(seeds):
        raise SystemExit(f"--shuffle-seeds repeats a seed: {seeds}")

    try:
        rows = [
            row
            for seed in seeds
            for row in rows_for_seed(run_dir, seed, args.n_bootstrap, args.seed)
        ]
    except ValidationError as exc:
        raise SystemExit(f"Cannot run the shuffle comparison: {exc}") from exc

    per_seed = pd.DataFrame(rows)
    summary = summarize(per_seed)

    output_dir = (
        Path(args.output_dir)
        if args.output_dir
        else run_dir / "diagnostics" / "shuffle_delong"
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    per_seed.to_csv(output_dir / "shuffle_delong_per_seed.csv", index=False)
    summary.to_csv(output_dir / "shuffle_delong_summary.csv", index=False)
    (output_dir / "provenance.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "run_dir": str(run_dir),
                "shuffle_seeds": seeds,
                "family": "matched_controls",
                "family_size": FAMILY_SIZE,
                "decision_statistic": "max p_bh across seeds",
                "alpha": ALPHA,
                "n_bootstrap": args.n_bootstrap,
                "prereg": "docs/prereg_coordinate_shuffle.md",
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    print(summary.to_string(index=False))
    print(f"\nWrote {output_dir}")


if __name__ == "__main__":
    main()

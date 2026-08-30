# Pre-registration — coordinate-shuffle ablation

**Status:** written before extraction and before any ablation number exists.
**Cohort:** `data/cohorts/cohort_335.csv` (335 patients; TP53 209/126, PIK3CA
27/308, NTRK3 38/297).
**Extraction:** 0.5 µm/px, 256-px tiles, fixed 512-px lattice (256 µm spacing).
**Code state at writing:** `5ee8ff9e5b3276804ffa20b8d8e10400309f856c` (branch `prereg-a1-a4`),
which is `origin/Arian` @ `4b9c969f` plus the A1 and A4 prerequisites
below. This document is committed on top of that commit, so the code it
pins predates it and the first ablation number postdates both.

This document fixes the claim, the decision statistic, the decision rule, and
the two-stage density plan before the run. Five amendments (A1–A5) correct
places where an earlier draft was either not executable against the pipeline or
not statistically sound. Each names the code that requires it.

---

## 1. Claim under test

LongNet's rare-gene advantage comes from **spatial context** — the tile
coordinates it consumes — and not from the pretrained aggregator alone.

## 2. Test

`LongNet` vs `LongNetShuffled`: identical tile bags, identical encoder weights,
identical training regime. Only the content↔position pairing is broken, by
permuting coordinates *within* each slide. Permuting within a slide reuses that
slide's own multiset of grid positions, so positional distribution, tile count,
and slide extent are preserved exactly.

Both are members of the `matched_controls` correction family — the only family
from which the spatial-context decision is read
(`origin/Arian:scripts/analyze_results.py:45-58`).

Per gene: `delta = AUC(LongNet) − AUC(LongNetShuffled)`, paired DeLong on the
shared patient set, on pooled out-of-fold predictions.

## 3. Amendments

### A1 — K = 5 permutation seeds, per-seed DeLong (not averaged predictions)

The delta must not be an artifact of one permutation. **K = 5** independent
permutation seeds.

*Statistical form, fixed now:* the paired DeLong test is run **once per
permutation seed** (5 tests per gene). We report the **median delta with the
min–max range across seeds**, and the **least-favourable (largest) p** across
the 5 seeds is the decision statistic.

We explicitly do **not** average the five shuffled prediction vectors into one
predictor. Averaging probabilities across permutations produces a smoother,
better-performing predictor than any single shuffle, which shrinks delta and
biases the test toward the null; it also corresponds to no model we would ever
deploy. Taking the least-favourable p is deliberately conservative.

*Implementation.* **Landed at `5ee8ff9e`.** Before that commit the pipeline
produced exactly **one** permutation per patient — `permuted_coordinates` was
seeded on `sha256("coordinate-permutation-v1" ⁝ patient_id)` with no seed
parameter — so K = 5 was not expressible. The seed now enters the digest, and
the K shuffles are computed from the same cached bag. Extra seeds are written
as sibling tables (`LongNetShuffled_seed<N>_embeddings.csv`) that are **not**
registered methods, and every such table keeps `method = "LongNetShuffled"` in
its method column, so each run trains exactly one LongNetShuffled and the
`matched_controls` family stays at 6 tests as A2 requires.

Cost is modest, not prohibitive: the shuffled vectors are computed from the
saved bag on the resume path, which recomputes slide-level vectors without
re-running the tile encoder (`scripts/extract_embeddings.py:549-559` at
`5ee8ff9e`), so K permutations cost K slide-encoder passes (~1–2 h each), not
K extractions (~40 h).

### A2 — Decision statistic is `p_bh` within `matched_controls` (family size 6)

"p < 0.05" is ambiguous where the pipeline emits `p_delong`, `p_bh`, and
`p_holm` (`origin/Arian:scripts/analyze_results.py:429-434`). The decision
statistic is **`p_bh`**, Benjamini–Hochberg-adjusted within the
`matched_controls` family of **6 tests** (3 genes × 2 baselines: `MeanPool768`
and `LongNetShuffled`), family size asserted at runtime
(`origin/Arian:scripts/analyze_results.py:424-427`).

Raw `p_delong` is not used for the decision. Using it would contradict the
corrected p-values the results table itself reports, and would reintroduce the
ambiguity that prompted the reviewer's family-size request.

Under A1 this is applied as: BH within the 6-test family, per permutation seed;
the decision uses the largest resulting `p_bh` across the 5 seeds.

### A3 — The "bug" arm requires significance

A bare `delta < 0 → bug` rule fires on a coin flip: under a true null, delta is
negative roughly half the time. That would route a genuine null into a
debugging pass ~50% of the time, and a debugging pass that finds nothing invites
re-running until the sign flips — the exact forking path a pre-registration
exists to close.

The bug arm therefore requires the shuffle to *significantly help*.

### A4 — Stage 2 is a full run, not "rerun two methods"

`analyze_results.py` exits unless **all 8 methods** have completed
(`origin/Arian:scripts/analyze_results.py:757-761`); `check_confounds.py:348-349`
has the same requirement. A two-method run yields OOF files but no statistics.

Stage 2 at 181 µm additionally requires editing `TILE_STRIDE = 512 → 362`
(`origin/Arian:scripts/validation.py:77`), which is verified in
`require_extraction_provenance` (`:247-250`) and changes the code hash runs are
pinned to (`require_current_code_state`). Stage 2 is therefore **a code change
plus a fresh extraction plus a full 8-method run** — not a re-analysis.

Of the two available paths — (a) a full 8-method run at 181 µm, or (b) a
minimal standalone paired DeLong over the OOF tables — **we chose (b), and it
is written: `scripts/shuffle_delong.py`, landed at `5ee8ff9e`.** It rebuilds the
6-test `matched_controls` family per seed, BH-adjusts within it, and decides on
the least-favourable `p_bh` across seeds, importing `delong_pvalue`,
`bh_adjust` and `paired_delta_interval` from `analyze_results.py` rather than
reimplementing them so Stage 1 and Stage 2 cannot diverge. It exists before
Stage 1 has reported any number, which is the point: it could not be
improvised after seeing a null.

### A5 — Degenerate permutation guarded

The identity permutation is rejected in code
(`scripts/extract_embeddings.py:124-125` at `5ee8ff9e`), so a "shuffle" that
silently changes nothing cannot occur. Applying the *same* permutation to tile
embeddings and coordinates would also be a no-op for the pairing; the pipeline
permutes coordinates only, against fixed tile order
(`scripts/extract_embeddings.py:444-451` at `5ee8ff9e`). Recorded here so the
control's validity is checkable rather than assumed.

---

## 4. Decision rule (fixed now)

Let `delta` be the median across K = 5 seeds, and `p` the least-favourable
`p_bh` across those seeds within the 6-test `matched_controls` family.

| outcome | condition | reading |
|---|---|---|
| **supports spatial claim** | `delta > 0` AND `p < 0.05` | spatial context carries signal |
| **null** | `p ≥ 0.05` (either sign) | no resolvable spatial effect at this density |
| **bug** | `delta < 0` AND `p < 0.05` | shuffling significantly *helps* — anomalous; debug, do not interpret |

## 5. Two-stage density plan

### Stage 1 — 256 µm (stride 512 px; this run)

- **positive** → spatial context carries signal; the central claim holds. Report.
- **null** → proceed to Stage 2. 256 µm cannot separate "no spatial signal" from
  "too sparse to resolve one" (median bag ≈ 2,070 tiles).
- **bug** → coordinate-handling defect. Fix and re-run Stage 1 before concluding
  anything. No Stage 2 until Stage 1 is clean.

### Stage 2 — 181 µm (stride 362 px; only if Stage 1 is null)

- **null at 181 µm too** → the null is **robust to density**. Reported as a
  sensitivity result: no spatial effect at 256 µm or at 181 µm. The paper
  reframes to "the pretrained aggregator beats from-scratch baselines,"
  mechanism unstated. This is **not** upgraded to "spatial context proven
  irrelevant" — absence of a resolvable effect at two densities is not proof of
  absence.
- **positive at 181 µm** → spatial signal is resolvable only at finer density.
  Reported as a novel finding, with the headline shifted accordingly and the
  density dependence stated as the substance of the result, not a footnote.

## 6. Prerequisites — must land before extraction

1. **A1** — seed parameter on `permuted_coordinates` / `stable_rng` and K = 5
   shuffled vectors. **Landed at `5ee8ff9e`** (`--shuffle-seeds 0,1,2,3,4`;
   default `0` leaves prior behaviour unchanged).
2. **A4 path choice** — resolved to path (b). **`scripts/shuffle_delong.py`
   landed at `5ee8ff9e`.**
3. Extraction into a fresh directory at stride 512, per `README.md`. *Pending —
   this is the run this document precedes.*

Items 1–2 were code and specification changes and are complete as of the commit
this document sits on; item 3 is the run itself. Neither A1 nor A4 has been
exercised on real data at the time of writing — both are compile-checked and
logic-tested only, and their first exercise on the cohort follows this commit.

## 7. Commitments

- We report whichever outcome occurs, including a null at both densities.
- Densities are not selected post hoc: 256 µm and 181 µm, in that order, with
  Stage 2 conditional only on a Stage 1 null.
- K, the decision statistic, the decision rule, and the two-stage plan are fixed
  before any ablation number exists.
- No outcome is re-run in search of a different sign. If Stage 1 returns "bug",
  the fix is to the coordinate handling, and Stage 1 restarts from a clean state
  with the same rule.
- Amendments after this point are appended with date and reason, never edited in
  place.

---

## Amendment 1 — 2026-08-30 — OOF wiring fix (plumbing; no design change)

**Reason.** The K>0 seed tables could not be trained or read as originally
implemented. Two hard blocks: (1) all five seeds resolved to the same OOF path
`{gene}_LongNetShuffled_oof.csv`, because `train_classical` forces
`method="LongNetShuffled"` (`scripts/train_classical.py:319-320`) and the
diagnostic descriptor did not namespace by seed, so seeds >0 aborted on the
"Refusing to overwrite immutable OOF" guard (`:786`); (2) `shuffle_delong`
looked for `{gene}_LongNetShuffled_seed<N>_oof.csv`, a filename the training
path cannot emit under the `:319` constraint (OOF names are built from
`--method` at `:784`).

**Fix** (`origin/prereg-a1-a4` @ `2a55c5fe`):

- `train_classical --shuffle-seed N` (`:637`): seed 0 remains the canonical
  full-grid run writing the primary `oof/`; seeds >0 are diagnostic profiles
  appending `shuffleseed<N>` to the descriptor (`:749`), writing to
  `diagnostics/shuffleseed<N>/oof/`.
- `shuffle_delong.seed_oof_dir()` (`scripts/shuffle_delong.py:44`) resolves the
  same paths; `LongNet` and `MeanPool768` are read from the primary run, both
  being seed-independent.
- `load_embedding_matrix` validates the table's `shuffle_seed` against
  `--shuffle-seed` (`scripts/train_classical.py:334`), so pointing
  `--embeddings` at the wrong seed's CSV fails loud instead of training the
  wrong permutation and reporting it as the right one. Every seed table carries
  `method == "LongNetShuffled"`, so the seed column is the only thing
  distinguishing them.

**Scope of change.** OOF path namespacing, seed validation, and four-seed
training wiring only. Unchanged: the claim, the decision statistic (`p_bh`
within the 6-test `matched_controls` family), K = 5, the per-seed DeLong form,
the least-favourable-p decision rule, and the two-stage density plan.

Verified against the diff rather than asserted: `verdict()` and `summarize()`
are byte-identical between `7067cc54` and `2a55c5fe`; `FAMILY_SIZE`, `ALPHA`,
`REFERENCE`, `SHUFFLED` and the `--shuffle-seeds` default `0,1,2,3,4` are
untouched; `train_classical` changed no analysis-logic line.

No ablation number existed at the time of this amendment.

**Code state.** Base analysis code `5ee8ff9e`; OOF wiring corrected at
`2a55c5fe`. Both predate any computed LongNet-vs-LongNetShuffled delta.

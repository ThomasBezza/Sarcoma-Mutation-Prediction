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

---

## Amendment 2 — 2026-09-01 — gigapath patch reconciliation (substantive; pending Arian's review)

**Reason.** The pinned Prov-GigaPath patch did not run on this box. Three
successive smoke tests (2 slides each) failed before any tile was embedded:

1. `NameError: name 'np' is not defined` at `torchscale/architecture/config.py`,
   where `segment_length` is `eval()`-ed. Under NumPy 2 the scalar repr is
   `np.int64(1024)` rather than `1024`, and pristine `3505f87e` does not import
   `np` at that site.
2. With that fixed, `401 Unauthorized` fetching `slide_encoder.pth` — traced not
   to the patch but to an invalid `HF_TOKEN` (see "Token" below).
3. With a valid token, `RuntimeError: Subtraction with a bool tensor is not
   supported` at `custom_multihead_attention.py`, inside the slide-encoder
   forward pass.

**Finding.** Prov-GigaPath `3505f87e` ships two multihead-attention
implementations. Nothing in the pristine tree imports the `custom_*` one:
`encoder.py` and `custom_dilated_attention.py` both import
`torchscale.component.multihead_attention`. `custom_multihead_attention.py` is
therefore unreachable dead code upstream — which is why its own broken import
(`flash_attn_varlen_func` from a module that does not export it) never mattered.
The previous patch redirected both imports onto that dormant subtree and then
repaired it. On this stack the subtree does not execute: the bool-mask error
above, then `unpad_input` returning 5 values unpacked into 4, then an
`ImportError` when the `custom_*` files alone were reverted.

**Resolution.** Both import redirects and the two `custom_*` attention fixups
were dropped, leaving the attention files pristine. The four hunks that are real
and needed were kept: checkpoint loading (`pipeline.py`, `slide_encoder.py`) and
the NumPy-2 `segment_length` fixes (`config.py`, `LongNet.py`).

**Basis, stated precisely.** The custom attention subtree **does not execute on
this stack**. This is **not** a demonstration that the two attention
implementations compute the same thing: the custom configuration never produced
a vector, so no comparison exists and none is claimed. Supporting provenance is
that pristine attention is the code path behind the box's 335-slide Phase 2 run
(0 failures, `phase2_summary.json`). Verified afterwards that the retained
configuration produces valid, input-responsive slide vectors: two smoke slides
gave distinct 768-d embeddings (cosine 0.899, all 768 dimensions differing;
equal L2 norms are forced by the final LayerNorm, `sqrt(768) = 27.7128`).

**Commits.** `83bcb002` (Arian's regenerated patch, cherry-picked from
`origin/Arian` `36c1af27`) and `0da954c5` (this reconciliation).

**Pinned artifact.** `third_party_patches/prov-gigapath-lambda-local-edits.patch`
moved `ea246c9f...` -> `b4d63657...` -> `282e3e8d...` (4 files, 101 lines).
`validation.py` pins the patch **path**, not a hash constant; the live
`git diff` of the checkout is compared to that file at runtime, so both sides
move together and no constant was "bumped". Verified: live diff and patch file
both hash to `282e3e8d...`, and `load_models`' commit+patch pin passes.

**Also fixed (would have cost the run).** `torch.__version__` is a
`TorchVersion` object, written into every bag's metadata, while every consumer
loads bags with `weights_only=True`. `train_mil.py` (`:126`, `:536`) would have
failed on its first bag **after** the full extraction, and `--resume` would have
been unusable on an interrupted run. The write site now stores `str(...)`; an
`add_safe_globals([TorchVersion])` allowlist keeps bags written before the fix
(including the box's 181 um set) readable.

**Environment dependence.** The pinned patch now encodes NumPy-2-specific
`segment_length` handling, so the artifact is tied to that environment in a way
it previously was not.

**Scope of change.** Third-party model-loading and attention wiring only.
Unchanged and verified against `3c223bf2`: `verdict()` and `summarize()` are
byte-identical (md5 `ef1646d7...` and `7bdc542a...`); `FAMILY_SIZE`, `ALPHA`,
and the `--shuffle-seeds` default `0,1,2,3,4` are untouched. The claim, the
decision statistic (`p_bh` within the 6-test `matched_controls` family), K = 5,
the per-seed DeLong form, the least-favourable-p rule, and the two-stage density
plan are all unchanged.

Unlike Amendment 1 this is recorded as **substantive, not plumbing**: it changes
which attention implementation LongNet uses. It was reconciled here because the
alternative does not run, and it is pending Arian's review.

**Token.** The `HF_TOKEN` on the box was invalid; `~/.bashrc` held four
`export HF_TOKEN=` lines, the last being the literal placeholder
`your_hf_token_here`. The box's August 181 um work therefore never
authenticated — it succeeded because `~/.cache/slide_encoder.pth` (330 MB,
fetched 21 Jun) was already present. The weights are the genuine gated
checkpoint, so this does not affect what LongNet computed; it is recorded as
provenance, not as a defect.

**Verification at the time of this amendment.** Stage 1 clean (2 patients, 9
embedding tables, no errors) and the pre-registered inertness gate passed:
`LongNet` vs `LongNetShuffled` differ, and all 10 pairs of the K = 5 shuffle
tables are distinct. No ablation number exists.

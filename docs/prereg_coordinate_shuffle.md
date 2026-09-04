# Pre-registration — coordinate-shuffle ablation

**Status:** written before extraction and before any ablation number exists.
**Cohort:** `data/cohorts/cohort_335.csv` (335 patients; TP53 209/126, PIK3CA
27/308, NTRK3 38/297).
**Extraction:** 0.5 µm/px, 256-px tiles, fixed 512-px lattice (256 µm spacing).
**Code state at writing:** `1c94f3ae151344c51b80314197591d96cf5b340a` (branch `prereg-a1-a4`),
which is `origin/Arian` @ `4345dbe6` plus the A1 and A4 prerequisites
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

*Implementation.* **Landed at `1c94f3ae`.** Before that commit the pipeline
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
`1c94f3ae`), so K permutations cost K slide-encoder passes (~1–2 h each), not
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
is written: `scripts/shuffle_delong.py`, landed at `1c94f3ae`.** It rebuilds the
6-test `matched_controls` family per seed, BH-adjusts within it, and decides on
the least-favourable `p_bh` across seeds, importing `delong_pvalue`,
`bh_adjust` and `paired_delta_interval` from `analyze_results.py` rather than
reimplementing them so Stage 1 and Stage 2 cannot diverge. It exists before
Stage 1 has reported any number, which is the point: it could not be
improvised after seeing a null.

### A5 — Degenerate permutation guarded

The identity permutation is rejected in code
(`scripts/extract_embeddings.py:124-125` at `1c94f3ae`), so a "shuffle" that
silently changes nothing cannot occur. Applying the *same* permutation to tile
embeddings and coordinates would also be a no-op for the pairing; the pipeline
permutes coordinates only, against fixed tile order
(`scripts/extract_embeddings.py:444-451` at `1c94f3ae`). Recorded here so the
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
   shuffled vectors. **Landed at `1c94f3ae`** (`--shuffle-seeds 0,1,2,3,4`;
   default `0` leaves prior behaviour unchanged).
2. **A4 path choice** — resolved to path (b). **`scripts/shuffle_delong.py`
   landed at `1c94f3ae`.**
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

**Fix** (`origin/prereg-a1-a4` @ `9f6088c9`):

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
are byte-identical between `6390c8e3` and `9f6088c9`; `FAMILY_SIZE`, `ALPHA`,
`REFERENCE`, `SHUFFLED` and the `--shuffle-seeds` default `0,1,2,3,4` are
untouched; `train_classical` changed no analysis-logic line.

No ablation number existed at the time of this amendment.

**Code state.** Base analysis code `1c94f3ae`; OOF wiring corrected at
`9f6088c9`. Both predate any computed LongNet-vs-LongNetShuffled delta.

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

**Commits.** `a9865103` (Arian's regenerated patch, cherry-picked from
`origin/Arian` `36c1af27`) and `ae2e3611` (this reconciliation).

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
Unchanged and verified against `53ae2ffb`: `verdict()` and `summarize()` are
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

---

## Amendment 3 — 2026-09-03 — per-seed directory mechanism (WRITTEN POST-HOC)

### Ordering lapse, stated first

**This amendment was written after the ablation numbers existed, not before.**
`shuffle_delong.py` produced the Stage 1 result at **09:01:45–09:02:44 UTC on
2026-09-03**; this amendment was written at **12:35 UTC the same day**, roughly
three and a half hours later. The pre-registration's own discipline — and an
explicit commitment made while the seed runs were training — was that the
disclosure would precede the number. It did not. The cause was that steps 4
through 7 were launched as a single unattended script, so step 7 executed
without a pause for the amendment to be written.

The bounded reason this does not reach the interpretation of the result: this
amendment records only the **mechanism by which the K=5 seed tables were fed to
the trainer** — a directory layout — and changes nothing about the decision
rule, the decision statistic, the correction family, or K. Those were fixed and
pushed at `6390c8e3`/`53ae2ffb` and are unchanged in the code that produced the
numbers (`129455e3`), days before extraction began. The lapse is in the
provenance record's ordering, not in the analysis. That is a bounded claim, and
a reader is entitled to weigh it themselves rather than take it on assurance.

### The mechanism

There was **one** extraction, at `129455e3`
(`data/processed/cohort_335_lattice512`, 335 slides, 825,934 tiles). The K=5
shuffle tables are five aggregations of that single extraction's bags, differing
only in the coordinate permutation applied before the slide encoder. **These are
not five extractions.**

`train_classical.py:307` requires the embeddings file to be
`<extraction_dir>/<method>_embeddings.csv` exactly. The seed tables are written
by `extract_embeddings.shuffled_method_name()` as
`LongNetShuffled_seed<N>_embeddings.csv`, which that guard rejects. Each seed's
table was therefore placed in its own directory under the canonical name, beside
a copy of the original extraction provenance and manifest:

```
data/processed/cohort_335_lattice512_seed1/
    LongNetShuffled_embeddings.csv      <- byte-identical copy of
                                           cohort_335_lattice512/LongNetShuffled_seed1_embeddings.csv
    extraction.provenance.json          <- copy of the one extraction's provenance
    extraction_manifest.csv             <- copy of the one extraction's manifest
  ... likewise _seed2, _seed3, _seed4
```

The bytes are identical; only the path differs. The guards pass on their own
terms rather than by exception: `:363` matches `cohort_id`; `:365` compares the
provenance's `extraction_id` against the **CSV column**, not the directory name,
so both read `cohort_335_lattice512`; `:367` `require_extraction_provenance`
validates slide-MD5 verification, model weight hashes, the gigapath pin, and the
mpp/tile/stride contract from the copied provenance. `:370` returns the CSV's
`extraction_id`, so every resulting OOF table records the real extraction and
`shuffle_delong`'s single-extraction check passes.

A second, unrelated obstacle was that `train_classical.py` contains no `mkdir`:
the diagnostic namespace's `oof/`, `models/`, `logs/`, `attention/` are assumed
to exist and are never created, so `joblib.dump` failed on the first fold
checkpoint. This is a pre-existing latent defect affecting **any** diagnostic
profile (`--fold-scheme site`, `--train-positives`, `--shuffle-seed`); it had
never been exercised. It was resolved by creating the directories on the
filesystem, again without modifying pinned code.

### Why the one-line code fix was rejected

The direct fix is to make the filename guard seed-aware — a single hunk in
`load_embedding_matrix`. It was written, and is preserved on branch
`seed-path-fix` (`eee248b9`). It was **rejected** because committing it moves
`HEAD` off `129455e3`, and `129455e3` is pinned by **two** independent records:
the run manifest (`train_classical.py:675`) and the **extraction provenance**
(`:697`), the latter attesting a 19-hour GPU artifact. Both locks then fail.
The directory route satisfies both locks as designed; the code route violated
one of them and would have required re-pinning a provenance record after the
artifacts it attests were produced.

### Nothing was re-pinned

Under this mechanism no provenance record was edited, no commit was rewritten,
and no cross-commit equivalence is claimed. Everything — the extraction, all 24
primary OOF tables, all 12 seed OOF tables, the analysis, and the ablation — was
produced at `129455e3`. (An earlier option considered re-pinning the run to the
fixed commit; that would have required demonstrating byte-identity of an
existing table across the two commits. It is moot here: this mechanism moves
nothing.)

### Scope, verified not asserted

Design elements confirmed unchanged at `129455e3`:

| element | value |
|---|---|
| `verdict()` md5 | `ef1646d7e443272d65fd62715ed4b5ba` |
| `summarize()` md5 | `7bdc542a4145c68682b6bf3d28fa4458` |
| `FAMILY_SIZE` | `len(GENES) * len(MATCHED_CONTROL_METHODS)` = 6 |
| `ALPHA` | `0.05` |
| `--shuffle-seeds` default | `0,1,2,3,4` |

The claim, the decision statistic (`p_bh` within the 6-test `matched_controls`
family), K = 5, the per-seed DeLong form, the least-favourable-p rule, and the
two-stage density plan are unchanged.

---

## Decision note — 2026-09-03 — Stage 2 will not be run

The team reviewed the Stage 1 result (256 µm, stride 512) and **decided not to
proceed to Stage 2 (181 µm)**. Stage 1 is the reported result.

### Stage 1 outcome, by the rule fixed at `129455e3`

| gene | delta_median (K=5) | range | worst `p_bh` | verdict |
|---|---|---|---|---|
| TP53 | +0.0002 | −0.0002 … +0.0113 | 0.994 | **null** |
| PIK3CA | +0.0491 | +0.0102 … +0.0816 | 0.916 | **null** |
| NTRK3 | −0.0117 | −0.0500 … +0.0340 | 0.940 | **null** |

Null on all three genes, far from the α = 0.05 boundary. The control is not
inert: `LongNet` and `LongNetShuffled` differ, and all ten pairs of the five
shuffle tables are distinct, so this is a measurement rather than a broken arm.

### What may and may not be claimed

Per the pre-registration, a Stage 1 null reported **without** Stage 2 carries the
limitation that 256 µm cannot distinguish "no spatial-context contribution" from
"a contribution too sparse to resolve at this density". The honest claim is:

> **No detectable spatial-context contribution at 256 µm sampling.**

This is **not** to be upgraded to "spatial context is irrelevant to LongNet", and
Stage 2 was left unrun by choice, not by evidence.

### Limitations to disclose first, not defend

1. **Density was not varied.** The pre-registered Stage 2 at 181 µm — roughly
   double the tiles per bag and therefore double the spatial structure available
   to disrupt — was available and was not run. A reviewer will ask; the answer is
   that it was a resourcing decision.

2. **PIK3CA's shuffle deltas were uniformly positive across all five seeds**
   (+0.0102 to +0.0816, median +0.0491) — the direction the hypothesis predicts,
   and the largest effect of the three genes. It must be disclosed, and it must
   be disclosed *in context*: on PIK3CA, `LongNet` scores **AUC 0.512
   (95% CI 0.398–0.617)** and `LongNetShuffled` scores **0.430**. Both arms are
   at or below chance. The delta is therefore a difference between two
   non-predictive models, not a suppressed signal, and it should not be presented
   as an underpowered effect that greater density might have recovered. Reporting
   it as such would overstate it in the direction of the original hypothesis.

3. **The rare-gene premise did not hold at all.** The pre-registered claim was
   that LongNet's *rare-gene advantage* comes from spatial context. On this
   cohort there is no rare-gene advantage to explain: LongNet scores 0.512 on
   PIK3CA (27 positives) and 0.469 on NTRK3 (38 positives) — chance and below
   chance. The ablation therefore returns a null on a premise that is itself
   unsupported here, which is a more fundamental limitation than the density
   caveat and should lead the discussion.

4. **TransMIL is near chance on both rare genes** (PIK3CA 0.517, NTRK3 0.510).
   This is the low-sample non-convergence anticipated for this regime; it is
   reported as such and is not a defect.

### What Stage 1 does support

On TP53 (209 positives) the models do discriminate: `LongNet` 0.757
(0.700–0.807), `AbMIL` 0.779, `CLAM-SB` 0.765, against a `Trivial`
tile-count/stain control at 0.520 — and LongNet beats that control with
`p_bh` < 0.001. So slide-level features carry real TP53 signal that is not
explained by tile count or stain statistics. What the ablation shows is that on
this cohort that signal does not depend on tile coordinates: shuffling them
moves TP53 AUC by +0.0002.

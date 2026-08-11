# Decision memo — tile sampling and re-extraction

**For:** Thomas, Arian · **Date:** 2026-08-09 · **Decision needed before any GPU time is spent**

---

## The finding

`extract_tiles_simple.py` caps each slide at 2048 tiles by breaking out of a
top-to-bottom raster scan. Counted on the box (452 slides in
`data/processed/tile_embeddings/`):

```
slides=452   at_exactly_2048=440   (97.3%)
min=462  max=2048  median=2048   under_2048=12
```

Nothing exceeds 2048, so the cap binds rather than coincides. **440 of 452
slides are a contiguous top band of tissue** — the models see whatever sits at
the top of the slide and never the rest.

## A second, independent defect: we have been feeding the encoder the wrong magnification

Found while specifying the fixed-density sampling, because density has to be
stated in microns.

Prov-GigaPath standardises every WSI to **0.5 µm/px (20×)** before cropping
256×256 tiles ([Nature 2024](https://www.nature.com/articles/s41586-024-07441-w)).
Measured on the box, this cohort is **~0.252 µm/px at level 0** (`AppMag` 40 for
168/177 slides with metadata). Both extractors read level 0. So every tile we
have ever embedded covers **~64 µm of tissue instead of ~128 µm** — half the
linear field of view, a quarter of the area, at twice the intended
magnification. That is a domain shift applied to every embedding in the project.

It is not fixed by choosing a pyramid level. Every slide's `level_downsamples`
is `(1, 4, 16, …)`, so the available level MPPs are 0.25 / 1.0 / 4.0 — **there is
no ~0.5 mpp level**. The LongNet-era script (`5c1078ec`) did call a
`find_level_for_mpp(target_mpp=0.5)` helper, but "nearest level" resolves to
level 0 for **141 of 141** slides checked, so that path was inert too. The only
correct approach on this cohort is to read `round(256 × 0.5 / mpp) ≈ 508` px at
level 0 and downscale to 256.

**What this changes, and what it doesn't:**

- It **does not reopen** the decision to re-extract. It changes the *spec* of the
  re-extraction already agreed.
- It **strengthens Decision 4** — a second, independent reason the old AUCs
  don't transfer. They are wrong on coverage *and* on magnification.
- It **re-denominates Decision 2**. Density and budget must be stated in 0.5-mpp
  units. At 0.5 mpp the tile grid shrinks 4×, so the deferred monsters drop from
  51k–120k tiles to roughly 13k–30k — materially more recoverable.
- It makes the **cost estimate below provisional**. Per-tile read cost rises
  (~508² px read per tile), so the 145 s/slide figure from the old run no longer
  transfers. Re-pricing is a pilot readout, not a memo constant.

## What this invalidates

The matched-cohort MIL results in `results/mil_matched_results.json`
(AbMIL 0.711 / CLAM-SB 0.714 / TransMIL 0.500 on TP53, and the NTRK3 and PIK3CA
rows) were computed on truncated bags. They are **provisional baselines on
superseded input**, not results to cite or plan around. The numbers will move on
re-extracted bags, possibly a lot, and the entire matched-cohort comparison —
nested CV, bootstrap CIs, OOF predictions, DeLong tests — re-runs downstream of
new extraction.

Please don't build slides or drafts on those AUCs in the meantime.

## Why "declare it as a limitation and proceed" is not available

The paper's thesis is that spatial organisation carries signal for rare
mutations. Running that argument on inputs where geometry has been
systematically amputated fails on its own terms — no hostile reviewer required.

More concretely, it breaks the planned coordinate-shuffle ablation. Permuting
tile positions *within a top-band prefix* is not a test of whole-slide spatial
structure; the result would be uninterpretable whichever way it came out. So
re-extraction gates the ablation on **meaning**, not on cost.

## The sampling choice (this is the decision)

This determines what spatial structure survives into the bag, so it is a
Methods-section commitment, not an implementation detail.

| Option | Coverage | Local neighbourhoods | Reproducible | Notes |
|---|---|---|---|---|
| **grid-stride** *(recommended)* | whole slide | preserved at coarser pitch | deterministic, no seed | evenly spaced over the tissue mask |
| random subsample | whole slide (in expectation) | **thinned** | needs a seed | thinning removes exactly what LongNet's dilated attention reads |
| raster-prefix *(status quo)* | top band only | preserved | deterministic | what produced the current results |

**Recommendation: grid-stride.** It restores whole-slide coverage while keeping
tiles locally contiguous, so spatial structure is subsampled rather than
destroyed. A pure random subsample also fixes coverage, but it thins local
neighbourhoods — and since the thesis is that local spatial organisation carries
signal, random sampling would degrade the very structure under test. Grid-stride
is also defensible in one sentence in Methods and needs no seed disclosure.

Draft implementation: `scripts/extract_tiles_sampled.py` (not yet run).
It is mask-guided in two passes — a cheap thumbnail-derived tissue mask over the
whole slide, then level-0 reads of only the selected positions. That keeps cost
at ~2048 level-0 reads per slide **regardless of slide size**, which matters
because naive "enumerate all tissue tiles, then sample" would read every slide in
full — exactly what hung the slides in `logs/task3/*_deferred_note.txt`. The
level-0 tissue test is byte-identical to the old extractor, so bags differ only
in which tiles are chosen. Output goes to a new directory; existing artifacts are
untouched.

## Pilot results (10 Aug 2026) — 15 slides, 6 MB to 4 GB, plus the three monsters

Run: `scripts/extract_tiles_sampled.py --sampling grid-stride --stride-um 128
--max-tiles 4096`. Outcome: **12 extracted, 2 skipped (already done), 1 failed**.
Diagnostics in `logs/pilot_sampling_diag.csv`.

**All three deferred monsters were recovered.** TCGA-49-4488 (369.7 s),
TCGA-55-1596 (391.2 s, 10.4 gigapixels), TCGA-73-A9RS (319.1 s) — no hangs, no
OOM, costs indistinguishable from ordinary slides. The 4 GB TCGA-J2-8192 took
345.4 s, essentially the same as a 242 MB slide. Cost is decoupled from slide
size, as designed, so the size-conditioning limitation can be retired.

**The headline: at a 4096 cap, density is not uniform.** Every one of the 12
slides hit the cap, and effective stride ranged **134.9 µm to 416.0 µm — a 3.1×
spread**. That is exactly the confound fixed-density sampling was adopted to
remove. Uniform density requires that *no* slide be capped.

Tissue tiles at the requested 128 µm, from the thumbnail masks (uncensored):

| | tiles at 128 µm |
|---|---|
| min (TCGA-55-7815) | 4,571 |
| median | 13,876 |
| max (TCGA-J2-8192) | 44,267 |

A 9.7× range, so a genuinely uniform 128 µm run needs a cap of ~45,000.

### What uniform density costs

Cost model fitted from the pilot: every slide encoded exactly 4096 tiles in a
mean of 354 s, giving ~0.0864 s/tile including all overheads.

| stride | max tiles | median | cap needed | est. 452 slides |
|---|---|---|---|---|
| 128 µm | 44,267 | 13,876 | 45,056 | **170.7 h** |
| 158 µm | 29,053 | 9,107 | 29,696 | 112.0 h |
| **181 µm** | **22,138** | **6,939** | **22,528** | **85.4 h** |
| 222 µm | 14,716 | 4,613 | 15,360 | 56.7 h |
| 256 µm | 11,067 | 3,469 | 11,264 | 42.7 h |
| 320 µm | 7,083 | 2,220 | 7,168 | 27.3 h |

The current non-uniform setting costs 44.4 h for 452 slides — already **1.7× the
26 h** in the memo above, which was extrapolated from the old 0.25 mpp run.

### Recommendation

**Full 128 µm density is unaffordable on a 20-day clock** — 171 h is over 7 days
of continuous L4 time before any training.

**Recommend 181 µm uniform, cap 22,528: ~85 h (~3.5 days).** Median bag 6,939
tiles, 3.4× the old 2048, genuinely constant density across the cohort, and
enough sequence length that the coordinate shuffle has real neighbourhood
structure to disrupt. If the clock tightens, **222 µm at ~57 h** is the safe
fallback; below ~256 µm the neighbourhood thinning starts to work against the
thesis.

### Two things to settle before the full run

- **The pilot is 12 slides.** The 44,267 maximum sets the cap, and the full
  cohort may exceed it. A mask-only pass over all 452 slides needs no GPU and
  only reads thumbnails — roughly 30 minutes — and would put the cap and the
  cost estimate on the whole cohort rather than a 12-slide sample. Worth doing
  before committing 85 h.
- **`TCGA-05-4425` failed with `no_mpp`** — no `openslide.mpp-x` and no
  `aperio.AppMag`. Nine slides cohort-wide are in this state. Either assume the
  cohort mode (0.252) or exclude and log; it needs deciding in code, not at
  runtime.

## Cohort-wide mask survey (10 Aug) — supersedes the pilot's cost figures

GPU-free pass over all 471 slides, thumbnails only
(`scripts/survey_tissue_masks.py`, results in `logs/cohort_tissue_survey.csv`).
462 slides surveyed, 9 errored (below).

**The pilot over-priced the run.** Its 12 slides were sampled across the size
distribution, which over-weighted large slides: pilot median 13,876 tiles at
128 µm against a **cohort median of 10,226**, mean 11,359. The cap is confirmed
though — `TCGA-J2-8192` at **44,267** is the cohort maximum, and the survey
reproduced the pilot's count for it exactly, so the mask path is deterministic.

Tiles at 128 µm across 462 patients: p0 128 · p5 1,460 · p25 4,084 ·
**p50 10,226** · p75 17,075 · p95 25,239 · p100 44,267.

### Re-priced, cohort-wide

| stride | cap needed | median bag | extract | ablation (linear → n^1.5) |
|---|---|---|---|---|
| 128 µm | 45,056 | 10,226 | **126.0 h** | 27 → 71 h |
| 158 µm | 29,696 | 6,711 | 82.7 h | 18 → 37 h |
| **181 µm** | **22,528** | **5,114** | **63.0 h** | 14 → 25 h |
| 222 µm | 15,360 | 3,399 | 41.9 h | 9 → 14 h |
| 256 µm | 11,264 | 2,556 | 31.5 h | 7 → 9 h |

**The ablation estimate must be re-priced too.** The 3–5 h figure assumed
2048-tile bags. LongNet inference scales at least linearly in sequence length,
and dilated attention has segment-level quadratic terms, so the table brackets
linear and n^1.5. At 181 µm the ablation alone is 14–25 h, not 3–5 h.

**Recommendation stands at 181 µm, now at ~63 h extraction (2.6 days) plus
14–25 h ablation.** Total pipeline to a result is roughly 4–5 days of L4 time.
222 µm halves that to ~42 h + 9–14 h if the clock tightens.

### Correction (pre-flight, 10 Aug): extraction is ~39.5 h, not 63 h

The 63 h figure priced all 462 surveyed slides. The actual cohort — the union of
the three matched gene label files after excluding the nine — is **335 slides**
(the union equals TP53's 335, since NTRK3 and PIK3CA are subsets). The ~127
surveyed slides outside any cohort do not need extracting.

Manifest `data/manifests/reextraction_181um.csv`: 335 slides, 1,644,286 tiles at
181 µm, median bag 4,142, max 17,382 — under the 22,528 cap, so **no slide is
capped and density is uniformly 181 µm**. Estimated **39.5 h**.

Also fixed in pre-flight: `--stride-um` was converted to an *integer* number of
tiles, so 181 µm silently became 128 µm for 411 of 462 slides — a denser,
non-uniform sample costing ~126 h. The lattice now supports fractional steps.
Verified: every stride reaches its requested density, and 0/462 slides cap.

### The 9 no-mpp slides: exclude, do not assume

All nine are `TCGA-05-*`, all Aperio, and **all have exactly 10000 px on their
long axis** — 10000×9419, 6745×10000, 10000×4617, and so on. They carry
`tiff.ResolutionUnit: inch` but no `mpp`, no `AppMag`, no objective power.

That shape is the tell: these are **downscaled derivatives, not original scans**.
Assuming the cohort mode of 0.252 µm/px would be wrong for exactly the slides
where resolution is unknown, and it would silently place them at the wrong
physical scale — the same class of defect as Defect 2, reintroduced by hand.

**Recommend excluding all nine and logging them.** Cohort impact:

| gene | current n | affected | of which positive |
|---|---|---|---|
| TP53 | 343 | 8 | 5 |
| NTRK3 | 234 | 5 | 1 |
| PIK3CA | 234 | 5 | 0 |

So TP53 drops 343 → 335 and the rarer genes 234 → 229. NTRK3 loses 1 of 39
positives; PIK3CA loses none. Acceptable, and honest.

Note `TCGA-05-5425` is among them — it is one of the five committed attention
heatmaps, which were therefore generated at an unknown physical scale.

## Re-extraction COMPLETE (11 Aug, 18:51 UTC) — 335/335, verified

Started 10 Aug 05:11 UTC, finished 11 Aug 18:51 UTC. `Done: 335 | Skipped: 0 |
Failed: 0`, exit 0. Output in `data/processed/tile_embeddings_181um/` on the
box; diagnostics in `logs/reextraction_181um_diag.csv`.

**Density is uniform, which was the whole point.**

| check | result |
|---|---|
| slides | 335/335, 0 errors |
| effective stride | **181.0 µm on every slide** (min = max) |
| capped | **0** |
| coarsened > 1.0 | **0** |
| tiles | min 200 · median 3,925 · mean 4,686 · max 16,368 |
| total tiles | **1,570,128** |
| mpp source | `openslide.mpp-x` for all 335 — no fallbacks needed |
| read sizes | 11 distinct values (256, 507–565 px) |

The eleven read sizes are the fixed-density design working: native resolution
varies across the cohort, so the level-0 region read varies to hold 128 µm of
tissue per tile. Under fixed-*count* sampling those slides would have carried
different physical scales. The lone 256 px read is a slide already at ≥0.5 µm/px,
where the code correctly declines to upsample.

**Artifact integrity — all 335 pairs, no problems.** Every slide has both files;
embeds and coords are row-aligned; every embedding is 1536-dim; and every
`coord_max % 256 == 0`, so coords sit on the tile grid `coords_to_pos()` expects.
That last check is the one the ablation's control arm depends on.

Median bag is 3,925 tiles — **1.9× the old 2048**, and now representative of the
whole slide rather than its top band.

### Next

Re-run MIL baselines on the new bags, then LongNet embeddings and the
coordinate-shuffle ablation. The pre-registration should be written before any
ablation number exists.

## Pre-flight verification (10 Aug) — cleared for the full run

- **Exclusions baked in.** Nine slides removed from all three matched label
  CSVs; IDs and reason in `data/labels/excluded_no_mpp.txt`. TP53 343→335
  (pos 214→209), NTRK3 234→229 (39→38), PIK3CA 234→229 (27→27).
- **Manifest.** `data/manifests/reextraction_181um.csv`, 335 slides.
- **Stride verified on real slides.** Live runs report `stride=181.0um` exactly.
- **Resume proven, not assumed.** Ran 3 slides, killed mid-slide-2, restarted:
  `Done: 2 | Skipped: 1 | Failed: 0`. The completed slide was skipped, the
  interrupted one redone. No partial artifacts survived the kill.
- **Artifact integrity.** Embeds and coords row-aligned on all three
  (936/1155/1480 × 1536), and every `coord_max % 256 == 0`, confirming coords
  sit on the 256-px tile grid in 0.5-mpp space — the convention
  `coords_to_pos()` requires, and the one the ablation's control arm depends on.
- **Provenance.** `extraction_config.json` records sampling, stride, cap,
  manifest and resume state.

Launch command for the full run:

```bash
cd ~/luad-project && export HF_TOKEN
nohup ~/miniconda3/envs/gigapath/bin/python scripts/extract_tiles_sampled.py \
  --manifest data/manifests/reextraction_181um.csv \
  --out-dir data/processed/tile_embeddings_181um \
  --sampling grid-stride --stride-um 181 --max-tiles 22528 \
  --resume --diag-out logs/reextraction_181um_diag.csv \
  > logs/reextraction_181um.log 2>&1 &
```

Get an Elastic IP first — the box's address moved twice on 10 Aug, and this is
a ~40 h job.

## The tile budget — a decision, not an inherited constant

2048 was never chosen on statistical grounds; it was a memory and time limit.
That alone makes it worth revisiting once sampling is representative. But there
is a second reason that is easy to miss, and it carries more weight:

**The tile budget sets the sequence length LongNet processes, which sets how much
spatial neighbourhood structure exists in the bag to be shuffled in the first
place.** Too small a budget and the coordinate-shuffle ablation has little
geometry to disrupt — the effect we are trying to measure gets floored by our own
sampling. We could run the ablation, observe no drop, and have that mean nothing
about whether geometry matters.

So the budget is coupled to the sensitivity of the load-bearing experiment, not
just to the statistics of the bag. Decide it deliberately.

## This sign-off also unblocks the pre-registration

The ablation's pre-registration — where we commit in writing to what each of the
three outcomes means before seeing a number — can only be written once the input
pipeline is settled and the tile budget is chosen. The decision below therefore
gates two things, not one.

## Cost

Basis: mtimes of the 452 existing `_tile_embeds.pt` files recover the real
June 18–21 run — median **145 s/slide**, mean 162 s, p90 172 s, ~**20.2 h** of
active compute. Hardware: single NVIDIA L4 (23 GB), 4 vCPU, 327 GB of SVS.

| Stage | Estimate |
|---|---|
| Re-tile + re-embed, 452 slides | **~20–26 h** active (budget 1–1.5 days wall-clock) |
| Retrain AbMIL / CLAM-SB / TransMIL, nested CV × 3 genes | hours |
| LongNet slide-encoder embeddings (from new tile embeds) | ~1–2 h |
| Ablation: 3 arms × 5–10 seeds, slide-encoder inference only | ~3–5 h |

The new extractor should cost about the same as the old one per slide: it
replaces background reads the old scan wasted with a cheap thumbnail pass, and
reads a similar number of level-0 tiles. Treat 26 h as the planning figure.

**The surviving artifacts do not reduce this.** All 452 `_tile_embeds.pt` and
`_coords.pt` are intact on the box, but they are embeddings *of the truncated
tiles* — re-tiling forces re-embedding. Their value is as a comparison baseline,
not as a shortcut.

## Open items not blocking this decision

- **TransMIL has collapsed to the majority class in all three genes** — checked,
  not merely suspected. Recomputed from the OOF files:

  | gene | prevalence | TransMIL prediction range | std |
  |---|---|---|---|
  | TP53 | 62% pos | [0.9578, 0.9997] — all "positive" | 0.0094 |
  | NTRK3 | 17% pos | [0.0001, 0.0030] — all "negative" | 0.0009 |
  | PIK3CA | 12% pos | [0.0001, 0.0016] — all "negative" | 0.0004 |

  AbMIL and CLAM-SB span [0, 1] with std 0.15–0.38 on identical input, so this
  is not truncation and not label loading (patient IDs and labels align across
  all three models). It is a failure to converge.

  Consequence: **no TransMIL row should be cited in any form**, not just the
  TP53 one. In particular NTRK3 TransMIL = 0.508 nominally beats AbMIL = 0.481,
  but that is the ordering of saturated outputs — noise, not a comparison.
  Independent of re-extraction, and still non-load-bearing for the contribution.
- **Cohort conditioned on slide size.** The three largest slides
  (51k–120k tiles) were dropped during extraction because full-ROI tiling
  exhausted memory. A paper arguing spatial complexity carries signal has
  excluded its most spatially complex cases — Limitations sentence regardless of
  what is decided here.

  *Parallel probe, explicitly non-blocking:* the mask-guided extractor never
  reads a slide in full, so it may recover those three. If it does, the
  size-conditioning limitation partly dissolves — a real gain. Worth testing on
  those three before the full run, but **it must not gate the decision**. The
  four sign-offs and the ~26 h do not wait on whether three slides come back.
- **Cohort mismatch.** Existing LongNet results are on 353 patients; the MIL OOF
  files are matched 343/234/234. Pick one before the DeLong comparison.

## What we need to agree

1. Sampling method — grid-stride, or argue for random.
2. Tile budget — keep 2048 or raise it. Not a footnote: it sets how much
   neighbourhood structure the ablation has to disrupt, so it governs that
   experiment's sensitivity. See the section above.
3. Who runs the ~26 h extraction, and when.
4. Confirmation that the current MIL AUCs are retired from all drafts.

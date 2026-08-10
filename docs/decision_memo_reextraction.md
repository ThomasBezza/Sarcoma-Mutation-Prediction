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

# Coordinate-shuffle ablation — scoping notes

**Status: scoping, not pre-registration.** These are settled findings about where
geometry enters LongNet and what the ablation has to control for. The
pre-registration document — the one where Thomas and Arian commit in writing to
what each outcome means before the numbers exist — waits until the input
pipeline question in §5 is resolved.

Scoped against upstream prov-gigapath @ `3505f87e197d167522be491bb3f18fb5a08ca584`
(the commit pinned in `docs/prov_gigapath_lambda_setup.md`), plus the two local
patches in `third_party_patches/`.

---

## 1. Geometry enters through two channels, not one

### Channel A — coordinate → positional embedding (the intended target)

`gigapath/slide_encoder.py`, `LongNetViT`:

```python
def coords_to_pos(self, coords, tile_size: int = 256):
    coords_ = torch.floor(coords / tile_size)
    pos = coords_[..., 0] * self.slide_ngrids + coords_[..., 1]
    return pos.long() + 1          # +1 for the cls token
```

and in `forward`:

```python
x = x + self.pos_embed[:, pos, :].squeeze(0)
```

`pos_embed` is a precomputed 2-D sin-cos table
(`get_2d_sincos_pos_embed(..., self.slide_ngrids, cls_token=True)`).

Coords select *which* positional vector is **added** to each tile embedding.
Permuting the rows of `coords` reassigns which tile receives which positional
vector. **This is a real manipulation, not a silent no-op** — that was the
failure mode worth ruling out, and it is ruled out.

It also has the property the ablation needs: permuting *within* a slide reuses
that slide's own multiset of grid positions, so positional distribution, tile
count, and slide extent are preserved exactly. Only the content↔position pairing
breaks.

The local patch to `gigapath/pipeline.py` only changes tile-encoder checkpoint
loading (switches to an explicit `hf_hub_download` + `load_state_dict`). It does
not touch the coords path.

### Channel B — sequence order (NOT removed by a coords shuffle)

`gigapath/torchscale/component/dilated_attention.py` segments and dilates purely
by **sequence index**:

```python
for sl, dr in zip(self.args.segment_length, self.args.dilated_ratio):
    curr_x = rearrange(curr_x, 'b (n g) h d -> (b n) g h d', g=sl)
```

Nothing re-sorts the sequence by coords. And the tile sequence is built in strict
raster order — `scripts/extract_tiles_simple.py`:

```python
for y in range(0, h - tile_size + 1, tile_size):
    for x in range(0, w - tile_size + 1, tile_size):
        ...
        tiles.append(transform(tile)); coords.append([x, y])
```

(`extract_gigapath_embeddings.py` uses `sorted()` over tile filenames — same
effect.) So **sequence adjacency ≈ spatial adjacency**: consecutive tokens are
usually horizontal neighbours on the slide, and dilated attention groups
consecutive tokens into segments.

**Consequence:** shuffling coords alone leaves the model able to exploit spatial
locality through segment structure. A coords-only shuffle therefore measures a
*lower bound* on geometry's contribution. If it shows no drop, that is **not**
clean evidence for "geometry doesn't matter" — Channel B is still intact.

## 2. Ablation arms

| Arm | tile_embeds order | coords | Removes |
|---|---|---|---|
| `intact` | raster | raster | — (control) |
| `shuffle-coords` | raster | permuted | Channel A only |
| `shuffle-both` | permuted by π | permuted by σ≠π | Channel A + B |

`shuffle-both` is the arm that actually zeroes out geometry. Report
`shuffle-coords` as the headline (minimal, cleanest manipulation) and
`shuffle-both` as the check that Channel B wasn't carrying the result.

Degenerate case to avoid: applying the *same* permutation to tile_embeds and
coords is a pure relabelling for Channel A (pairing preserved) and only scrambles
Channel B. Use independent permutations.

5–10 seeds per arm; report mean ± sd.

Both arms use identically pretrained LongNet weights on identical tile
embeddings, which is the point — pretraining and architecture are held constant,
so any gap is attributable to geometry alone. That is what severs "LongNet wins
because it reads spatial context" from "LongNet wins because it is better
initialised."

## 3. Implementation

Single injection point — `gigapath.pipeline.run_inference_with_slide_encoder`:

```python
slide_embeds = slide_encoder_model(tile_embeds.cuda(), coords.cuda(), all_layer_embed=True)
```

Called from `scripts/extract_gigapath_embeddings.py:216` and
`scripts/generate_heatmaps.py:84`.

Do **not** fork a new script. Add flags to the LongNet extraction path:

```python
if args.shuffle_coords:
    g = torch.Generator().manual_seed(args.shuffle_seed)
    coords = coords[torch.randperm(len(coords), generator=g)]
if args.shuffle_tiles:
    g2 = torch.Generator().manual_seed(args.shuffle_seed + 10_000)
    tile_embeds = tile_embeds[torch.randperm(len(tile_embeds), generator=g2)]
```

Intact and shuffled runs must share every other line.

## 4. Stale state to fix before running

- **`docs/prov_gigapath_lambda_setup.md` is out of date.** It says the slide
  encoder "remains unresolved on Lambda due to fallback attention
  incompatibility" and that Path A (mean-pooled tile embeddings) was used. That
  doc was last touched 2026-04-06; commit `5c1078ec` (2026-04-30) is "ready for
  rerun after long net fix", `embeddings_task3_using_LongNet` results exist, and
  `generate_heatmaps.py` (2026-06-21) runs LongNet successfully.

- **Current `extract_gigapath_embeddings.py` is the AbMIL variant**, not the code
  that produced the LongNet embeddings. It hardcodes
  `slide_encoder = None  # Not needed for AbMIL` (line 281) and only dumps
  `*_tile_embeds.pt` / `*_coords.pt`. Branch the ablation from
  `git show 5c1078ec:scripts/extract_gigapath_embeddings.py`, not from HEAD.

- **Nothing runs locally.** `data/processed/` is fully gitignored and every
  directory is empty; `.venv` is a CPU analysis stack (sklearn/xgboost/umap) with
  no torch and no gigapath. The ablation runs on the GPU box.

- **Cohort decision.** Existing LongNet results are on the 353-patient cohort;
  the new MIL OOF files are matched 343/234/234. The ablation must target the
  matched cohorts for the DeLong comparison to be valid.

## 5. The 2048 tile cap — MEASURED: 97.3% of slides are truncated

> **Result (run 2026-08-09 on the GPU box, 452 slides in
> `data/processed/tile_embeddings/`):**
>
> ```
> slides=452  at_exactly_2048=440  (97.3%)
> min=462  max=2048  median=2048  mean=2018
> under_2048=12
> ```
>
> Nothing exceeds 2048, confirming the cap binds rather than coincides. **440 of
> 452 slides retain only a contiguous top band of tissue.** This is the "dirty"
> branch of the fork: reassess the input pipeline before spending anything on
> the ablation.
>
> Silver lining: all 452 `_tile_embeds.pt` **and** all 452 `_coords.pt` survived
> on the box, so if/when the pipeline is fixed the expensive tile-encoder pass
> is the only thing that must be redone — and if it were *not* being redone, the
> ablation would have been cheap slide-encoder inference.

Detail below.


`extract_tiles_simple.py` caps at 2048 tiles by breaking out of a raster scan:

```python
for y in ...:
    for x in ...:
        ...
        if len(tiles) >= 2048: break
    if len(tiles) >= 2048: break
```

The mechanism is real: a slide exceeding 2048 tissue tiles keeps only tiles
encountered before the break, and because the scan is top-to-bottom that is a
contiguous **top band**, not a sample across the slide. Every downstream result —
the AbMIL/CLAM/TransMIL OOF predictions, and the ablation about to be run — sits
on top of whatever tile sets this produced.

### The five heatmaps do NOT reassure — wrong sample by construction

`scripts/generate_heatmaps.py` reads `emb_dir = data/processed/tile_embeddings`,
exactly where `extract_tiles_simple.py` writes, so the five committed heatmaps in
`results/heatmaps/` are plotted from the capped extraction's own saved coords.
All five (TCGA-05-4250, -4382, -4384, -4395, -5425) show complete tissue
silhouettes — irregular organic boundaries, diagonal edges, tapering lower
margins, interior holes — with no flat horizontal bottom edge, which is the
signature a mid-row break at exactly 2048 would leave. Their grids run ~30–45
tiles wide, well under the cap.

**This was not evidence the cap is harmless, and the count proved it worse than
a sampling problem.** Two things were wrong with the reassuring read:

1. *Selection bias.* `generate_heatmaps.py` selects the *first* n mutant slides
   whose `.pt` files exist — the ones that finished extracting first, hence
   fastest, hence smallest. The sample is selected on precisely the variable
   under test.
2. *The visual diagnostic does not work.* Checked against the real counts:

   | slide | tiles | capped? |
   |---|---|---|
   | TCGA-05-4250 | 2048 | **yes** |
   | TCGA-05-4382 | 2048 | **yes** |
   | TCGA-05-4384 | 1065 | no |
   | TCGA-05-4395 | 2048 | **yes** |
   | TCGA-05-5425 |  715 | no |

   Three of the five heatmaps are drawn from **truncated** slides, yet none
   shows the flat horizontal bottom edge that was supposed to be the
   truncation signature. The "complete organic silhouette" read produced a
   false negative on 3/3 capped slides. Do not use heatmap appearance to
   detect truncation — count tiles.

Nor does deferring the monsters settle it. TCGA-55-1596 (70,559 × 146,818 =
51,133 tiles), TCGA-49-4488 (71,949 × 109,364 = 120k+ tiles) and TCGA-73-A9RS
(85k+) were dropped from the cohort entirely
(`logs/task3/*_deferred_note.txt`) — that handles the extreme tail. The
**~3k–8k-tile middle, which is common in TCGA-LUAD, is exactly what remains
untested.**

So the truncation concern is not weak. It is **unmeasured**, and the only clean
test is the count.

### The count (as run)

Box: `ssh luad-gpu`, user `ec2-user`, key `~/.ssh/luad-key.pem`. The public IP
changes across stop/start — it was `52.202.47.135`, now `100.30.233.35`; update
`HostName` in `~/.ssh/config` when it moves. Project lives at
`~/luad-project`, python at `~/miniconda3/envs/gigapath/bin/python`.

Counted from `_coords.pt` rather than `_tile_embeds.pt` — same N per slide, far
cheaper to load than 1536-dim embeddings.

```bash
python - <<'PY'
import torch, glob, collections
n = collections.Counter()
for f in glob.glob("data/processed/tile_embeddings/*_tile_embeds.pt"):
    n[torch.load(f, map_location="cpu", weights_only=True).shape[0]] += 1
total = sum(n.values())
capped = n[2048]
print(f"slides={total} capped_at_2048={capped} ({100*capped/total:.1f}%)")
print("distribution:", n.most_common(20))
PY
```

A pileup at exactly 2048 is the signature — capped slides have exactly 2048
tiles, uncapped ones strictly fewer. Handful → footnote. Majority → reassess the
input pipeline before investing in the ablation.

## 6. Limitations sentence to bank now

Independent of how the cap count comes out, and true already:

> The three largest slides in the cohort were excluded during extraction because
> full-ROI tiling exhausted memory/time on the available hardware. The analysed
> cohort is therefore conditioned on slide size, and the most spatially complex
> cases are systematically absent.

This belongs in Limitations regardless — a paper arguing that spatial
organisation carries signal has dropped its most spatially complex cases.

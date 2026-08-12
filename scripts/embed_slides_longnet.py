#!/usr/bin/env python
"""Phase 2 -- LongNet slide embeddings from the precomputed 181 um bags.

extract_gigapath_embeddings.py runs tile images -> tile encoder -> slide
encoder and cannot consume the precomputed .pt bags, so this reads the bags
straight off disk and calls the slide encoder directly.

Loading the slide encoder via gigapath.pipeline.load_tile_slide_encoder also
pulls in the tile encoder, which issues a gated-repo HEAD request and 401s
without a valid HF_TOKEN. create_model() alone needs no token once the
checkpoint is cached (see third_party_patches/).

Frozen weights, inference only: the model is eval() and every call is inside
torch.no_grad(). Nothing here trains.

Slides are processed one at a time and released -- loading all 335 at once has
killed the SSH session before.
"""
import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import torch

SLIDE_ENC_HUB = "hf_hub:prov-gigapath/prov-gigapath"
SLIDE_ENC_ARCH = "gigapath_slide_enc12l768d"
IN_CHANS = 1536


def build_slide_encoder(device):
    from gigapath import slide_encoder
    model = slide_encoder.create_model(SLIDE_ENC_HUB, SLIDE_ENC_ARCH, IN_CHANS,
                                       global_pool=False)
    model = model.to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    assert n_train == 0, f"slide encoder is not frozen: {n_train} trainable params"
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bag-dir", default="data/processed/tile_embeddings_181um")
    ap.add_argument("--out-dir", required=True,
                    help="e.g. data/processed/embeddings_181um_89897da9/intact")
    ap.add_argument("--layer", default="last_layer_embed",
                    help="which slide-encoder output to persist")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--limit", type=int, default=0, help="0 = all slides")
    args = ap.parse_args()

    bag_dir = Path(args.bag_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    from gigapath.pipeline import run_inference_with_slide_encoder

    model = build_slide_encoder(device)
    print(f"slide encoder ready on {device}, frozen", flush=True)

    pids = sorted(p.name[: -len("_tile_embeds.pt")]
                  for p in bag_dir.glob("*_tile_embeds.pt"))
    if args.limit:
        pids = pids[: args.limit]
    print(f"{len(pids)} bags in {bag_dir}", flush=True)

    rows, failures = [], []
    t_all = time.time()
    for i, pid in enumerate(pids, 1):
        out_path = out_dir / f"{pid}.npy"
        if args.resume and out_path.exists():
            continue
        try:
            e = torch.load(bag_dir / f"{pid}_tile_embeds.pt", map_location="cpu")
            c = torch.load(bag_dir / f"{pid}_coords.pt", map_location="cpu")
            assert e.shape[0] == c.shape[0], f"{pid}: {e.shape[0]} embeds vs {c.shape[0]} coords"
            assert e.shape[1] == IN_CHANS, f"{pid}: expected {IN_CHANS}-dim tiles, got {e.shape[1]}"

            t0 = time.time()
            with torch.no_grad():
                out = run_inference_with_slide_encoder(
                    tile_embeds=e.to(device),
                    coords=c.to(device),
                    slide_encoder_model=model,
                )
            vec = out[args.layer].squeeze(0).float().cpu().numpy()
            dt = time.time() - t0

            assert vec.shape == (768,), f"{pid}: expected (768,), got {vec.shape}"
            assert np.isfinite(vec).all(), f"{pid}: non-finite values in slide vector"

            np.save(out_path, vec)
            rows.append({"patient_id": pid, "n_tiles": int(e.shape[0]),
                         "dim": int(vec.shape[0]), "sec": round(dt, 3),
                         "l2": round(float(np.linalg.norm(vec)), 4)})
            del e, c, out
        except Exception as exc:  # keep going; report at the end
            failures.append({"patient_id": pid, "error": repr(exc)})
            print(f"  FAIL {pid}: {exc!r}", flush=True)

        if i % 25 == 0:
            print(f"  ...{i}/{len(pids)}  ({time.time()-t_all:.0f}s elapsed)", flush=True)

    if rows:
        with open(out_dir / "slide_embeddings_manifest.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

    summary = {
        "bag_dir": str(bag_dir),
        "out_dir": str(out_dir),
        "layer": args.layer,
        "n_written": len(rows),
        "n_failed": len(failures),
        "failures": failures,
        "wall_clock_sec": round(time.time() - t_all, 1),
        "n_npy_on_disk": len(list(out_dir.glob("*.npy"))),
    }
    with open(out_dir / "phase2_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2), flush=True)
    print("PHASE2_DONE", flush=True)


if __name__ == "__main__":
    main()

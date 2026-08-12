#!/usr/bin/env python
"""Mean-pool slide vectors from the 181 um bags.

The mean-pool arm is the no-spatial-context control: it averages the tile
embeddings and discards coordinates entirely. The existing
embeddings_task3_without_LongNet set is the retired 64 um / raster-truncated
extraction, so a corrected LongNet-vs-mean-pool comparison needs this
recomputed on the same bags LongNet read.

Output is 1536-dim per slide (the tile-encoder width), matching the old
mean-pool arm's dimensionality.
"""
import argparse
import time
from pathlib import Path

import numpy as np
import torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bag-dir", default="data/processed/tile_embeddings_181um")
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    bag_dir = Path(args.bag_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    pids = sorted(p.name[: -len("_tile_embeds.pt")]
                  for p in bag_dir.glob("*_tile_embeds.pt"))
    print(f"{len(pids)} bags in {bag_dir}", flush=True)

    t0 = time.time()
    for i, pid in enumerate(pids, 1):
        e = torch.load(bag_dir / f"{pid}_tile_embeds.pt", map_location="cpu")
        v = e.float().mean(dim=0).numpy()
        assert v.shape == (1536,), f"{pid}: got {v.shape}"
        assert np.isfinite(v).all(), f"{pid}: non-finite mean-pooled vector"
        np.save(out_dir / f"{pid}.npy", v)
        del e
        if i % 100 == 0:
            print(f"  ...{i}/{len(pids)}", flush=True)

    n = len(list(out_dir.glob("*.npy")))
    print(f"wrote {n} vectors in {time.time()-t0:.0f}s -> {out_dir}", flush=True)
    assert n == len(pids), "wrote %d, expected %d" % (n, len(pids))
    print("MEANPOOL_DONE", flush=True)


if __name__ == "__main__":
    main()

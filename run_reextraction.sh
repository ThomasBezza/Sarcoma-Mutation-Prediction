#!/bin/bash
# Full re-extraction at 181 um. Safe to re-run: --resume skips completed slides.
set -u
cd "$HOME/luad-project" || exit 1

# Read the HF token straight from .bashrc rather than sourcing it, so this
# script does not depend on interactive rc behaviour.
HF_TOKEN="$(grep -m1 '^export HF_TOKEN=' "$HOME/.bashrc" | cut -d'=' -f2- | tr -d "\"'")"
export HF_TOKEN
if [ -z "$HF_TOKEN" ]; then
  echo "WARNING: HF_TOKEN empty; relying on the cached checkpoint"
fi

echo "=== started $(date) ==="
echo "=== manifest: $(wc -l < data/manifests/reextraction_181um.csv) lines ==="

"$HOME/miniconda3/envs/gigapath/bin/python" -u scripts/extract_tiles_sampled.py \
  --manifest data/manifests/reextraction_181um.csv \
  --out-dir data/processed/tile_embeddings_181um \
  --sampling grid-stride \
  --stride-um 181 \
  --max-tiles 22528 \
  --resume \
  --diag-out logs/reextraction_181um_diag.csv

echo "=== finished $(date) exit=$? ==="

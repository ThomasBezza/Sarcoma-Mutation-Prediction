#!/bin/bash
cd ~/luad-project
MAX_ATTEMPTS=50
attempt=0

while [ $attempt -lt $MAX_ATTEMPTS ]; do
    attempt=$((attempt + 1))
    count=$(ls data/processed/tile_embeddings/*_tile_embeds.pt 2>/dev/null | wc -l)
    total=434
    echo "=== Attempt $attempt | $count / $total slides done ==="
    
    if [ $count -ge $total ]; then
        echo "All slides processed!"
        break
    fi
    
    # Run extraction — will crash on OOM slides
    python scripts/extract_gigapath_embeddings.py \
        --wsi-dir data/raw/tcga_luad_wsi \
        --manifest data/raw/tcga_luad_wsi/metadata_sorted_by_size.csv \
        --tile-dir data/processed/tiles \
        --output-dir data/processed/tile_embeddings \
        --batch-size 128 \
        --keep-tiles \
        --skip-existing \
        --skip-known-blockers \
        --timeout-minutes 20
    
    exit_code=$?
    echo "Exited with code $exit_code"
    
    if [ $exit_code -eq 0 ]; then
        echo "Completed successfully!"
        break
    fi
    
    # Find which slide killed it and add to blockers
    new_count=$(ls data/processed/tile_embeddings/*_tile_embeds.pt 2>/dev/null | wc -l)
    echo "Progress: $count -> $new_count slides"
    
    echo "Restarting in 5 seconds (memory cleanup)..."
    sleep 5
done

#!/usr/bin/env bash
# Auto-restart TP53 extraction until all slides are done.
# Each round: rebuild manifest, run extraction, add new blockers, repeat.
set -uo pipefail

PY="/home/ubuntu/miniconda3/envs/gigapath-min/bin/python3"
SCRIPT="scripts/extract_gigapath_embeddings.py"
BASE="data/manifests/task3/runs"
MANIFEST="$BASE/metadata_TP53_remaining_final_2026.csv"
NORM_MANIFEST="$BASE/metadata_TP53_normalized.csv"
EMB_DIR="data/processed/embeddings_task3/TP53"
TILE_DIR="data/processed/tiles_task3/TP53"
LOG_DIR="logs/task3"
BLOCKER_LOG="$LOG_DIR/newly_discovered_blockers.log"

cd /home/ubuntu/projects/Sarcoma-Mutation-Prediction

rebuild_manifest() {
    $PY - "$SCRIPT" "$NORM_MANIFEST" "$EMB_DIR" "$MANIFEST" <<'EOF'
import sys, ast, pandas as pd
from pathlib import Path
script, norm, emb_dir, out = sys.argv[1:]
src = open(script).read()
tree = ast.parse(src)
blockers = set()
for node in ast.walk(tree):
    if isinstance(node, ast.Assign):
        for t in node.targets:
            if isinstance(t, ast.Name) and t.id == "KNOWN_BLOCKERS":
                for elt in node.value.elts:
                    val = getattr(elt, "value", None) or getattr(elt, "s", None)
                    if val is not None:
                        blockers.add(val)
completed = {f.stem.replace("_embedding","") for f in Path(emb_dir).glob("*_embedding.csv")}
df = pd.read_csv(norm)
remaining = df[~df["patient_id"].isin(completed) & ~df["patient_id"].isin(blockers)].copy()
# Sort smallest SVS files first — large files OOM/timeout, process safe ones first
wsi_dir = Path(out).parent.parent.parent / "raw" / "tcga_luad_wsi" / "TP53"
remaining["_size"] = remaining.apply(lambda r: (wsi_dir / r["id"] / r["filename"]).stat().st_size if (wsi_dir / r["id"] / r["filename"]).exists() else 0, axis=1)
remaining = remaining.sort_values("_size").drop(columns=["_size"]).reset_index(drop=True)
remaining.to_csv(out, index=False)
print(len(remaining))
EOF
}

add_new_blockers() {
    # Read newly discovered blockers log and add them to KNOWN_BLOCKERS in script
    [ -f "$BLOCKER_LOG" ] || return
    while read -r line; do
        B=$(echo "$line" | grep -oP "TCGA-[A-Z0-9\-]+")
        [ -z "$B" ] && continue
        if ! grep -q "'$B'" "$SCRIPT"; then
            sed -i "s/}\s*$/    '$B',  # auto-detected\n}/" "$SCRIPT"
            echo "[$(date)] Added blocker: $B"
        fi
    done < "$BLOCKER_LOG"
    # Clear log so we don't re-process
    > "$BLOCKER_LOG"
}

cleanup_disk() {
    FREE_GB=$(df / | awk 'NR==2{printf "%d", $4/1024/1024}')
    if [ "$FREE_GB" -lt 30 ]; then
        echo "[$(date)] Low disk (${FREE_GB}GB free) — purging blocker/completed tile dirs..."
        $PY - "$SCRIPT" "$EMB_DIR" "$TILE_DIR" <<'EOF'
import sys, ast, shutil
from pathlib import Path
script, emb_dir, tile_dir = sys.argv[1:]
src = open(script).read()
tree = ast.parse(src)
blockers = set()
for node in ast.walk(tree):
    if isinstance(node, ast.Assign):
        for t in node.targets:
            if isinstance(t, ast.Name) and t.id == "KNOWN_BLOCKERS":
                for elt in node.value.elts:
                    val = getattr(elt, "value", None) or getattr(elt, "s", None)
                    if val is not None:
                        blockers.add(val)
completed = {f.stem.replace("_embedding","") for f in Path(emb_dir).glob("*_embedding.csv")}
freed = 0
td = Path(tile_dir)
if td.is_dir():
    for d in td.iterdir():
        if d.is_dir() and d.name in (blockers | completed):
            freed += sum(f.stat().st_size for f in d.rglob("*") if f.is_file())
            shutil.rmtree(d)
print(f"Freed {freed/1024**3:.1f}GB")
EOF
    fi
}

for ROUND in $(seq 1 300); do
    add_new_blockers
    cleanup_disk
    REMAINING=$(rebuild_manifest)
    echo "[$(date)] Round $ROUND — $REMAINING slides remaining"

    [ "$REMAINING" -eq 0 ] && { echo "[$(date)] DONE — all slides processed."; break; }

    LOG="$LOG_DIR/task3_tp53_auto_$(date +%Y%m%d_%H%M%S).log"
    $PY $SCRIPT \
        --wsi-dir data/raw/tcga_luad_wsi/TP53 \
        --manifest "$MANIFEST" \
        --tile-dir "$TILE_DIR" \
        --output-dir "$EMB_DIR" \
        --batch-size 128 --max-tiles 1024 \
        --skip-existing --timeout-minutes 45 \
        --skip-known-blockers \
        --blocker-log "$BLOCKER_LOG" \
        2>&1 | tee "$LOG" || true

    echo "[$(date)] Round $ROUND extraction finished. Checking for new blockers..."
    # Also scrape blockers directly from this run's log
    grep -oP "(?<=BLOCKER DETECTED: )TCGA-[A-Z0-9\-]+" "$LOG" >> "$BLOCKER_LOG" 2>/dev/null || true
done

import torch, timm, os, gc, time
import pandas as pd
import numpy as np
from pathlib import Path
from torchvision import transforms

# The 4 missing mutant slides to recover (priority order)
TARGET_PATIENTS = [
    "TCGA-53-A4EZ",   # NTRK3 + TP53 mutant — only missing NTRK3 positive
    "TCGA-50-5044",   # PIK3CA mutant
    "TCGA-97-8177",   # PIK3CA mutant
    "TCGA-78-8660",   # TP53 mutant
]

def main():
    wsi_dir = Path("data/raw/tcga_luad_wsi")
    out_dir = Path("data/processed/tile_embeddings")
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load metadata to find filenames
    df = pd.read_csv("data/raw/tcga_luad_wsi/metadata_all_labeled.csv", sep="\t")

    print("Loading tile encoder...")
    encoder = timm.create_model("hf_hub:prov-gigapath/prov-gigapath", pretrained=True)
    encoder = encoder.eval().cuda()
    print("Tile encoder loaded.\n")

    transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    for pid in TARGET_PATIENTS:
        emb_path = out_dir / f"{pid}_tile_embeds.pt"
        if emb_path.exists():
            print(f"[SKIP] {pid}: already has embeddings")
            continue

        # Find the filename for this patient
        rows = df[df["patient_id"] == pid]
        if len(rows) == 0:
            print(f"[FAIL] {pid}: not found in metadata")
            continue
        fname = rows.iloc[0]["filename"]
        fsize_mb = rows.iloc[0]["size"] / 1e6

        svs_path = wsi_dir / fname
        if not svs_path.exists():
            print(f"[FAIL] {pid}: SVS file not found at {svs_path}")
            continue

        print(f"Processing {pid} ({fsize_mb:.0f} MB)...", flush=True)
        t0 = time.time()

        try:
            import openslide
            slide = openslide.OpenSlide(str(svs_path))
            level = 0
            w, h = slide.level_dimensions[level]
            tile_size = 256

            tiles = []
            coords = []
            # Same tissue detection + 2048 cap as the main extraction script
            for y in range(0, h - tile_size + 1, tile_size):
                for x in range(0, w - tile_size + 1, tile_size):
                    tile = slide.read_region((x, y), level, (tile_size, tile_size)).convert("RGB")
                    arr = np.array(tile)
                    if arr.mean() > 220 or arr.std() < 15:
                        continue
                    tiles.append(transform(tile))
                    coords.append([x, y])
                    if len(tiles) >= 2048:
                        break
                if len(tiles) >= 2048:
                    break

            slide.close()

            if len(tiles) == 0:
                print(f"  [FAIL] {pid}: no tissue tiles found")
                continue

            tile_tensor = torch.stack(tiles)
            all_embeds = []
            bs = 128
            with torch.no_grad():
                for b in range(0, len(tile_tensor), bs):
                    batch = tile_tensor[b:b+bs].cuda()
                    emb = encoder(batch)
                    all_embeds.append(emb.cpu())
                    del batch
                    torch.cuda.empty_cache()

            tile_embeds = torch.cat(all_embeds, dim=0)
            coord_tensor = torch.tensor(coords)

            torch.save(tile_embeds, emb_path)
            torch.save(coord_tensor, out_dir / f"{pid}_coords.pt")

            elapsed = time.time() - t0
            print(f"  [OK] {pid}: {len(tiles)} tiles, {tile_embeds.shape}, {elapsed:.1f}s")

        except Exception as e:
            print(f"  [FAIL] {pid}: {e}")

        gc.collect()
        torch.cuda.empty_cache()

    print("\nRecovery complete. Verifying:")
    for pid in TARGET_PATIENTS:
        exists = (out_dir / f"{pid}_tile_embeds.pt").exists()
        print(f"  {pid}: {'✓' if exists else '✗ STILL MISSING'}")

if __name__ == "__main__":
    main()
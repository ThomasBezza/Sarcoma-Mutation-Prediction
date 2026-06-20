import torch, timm, os, sys, gc, time
import pandas as pd
from pathlib import Path
from PIL import Image
from torchvision import transforms

def main():
    wsi_dir = Path("data/raw/tcga_luad_wsi")
    out_dir = Path("data/processed/tile_embeddings")
    tile_dir = Path("data/processed/tiles")
    out_dir.mkdir(parents=True, exist_ok=True)
    tile_dir.mkdir(parents=True, exist_ok=True)

    
    df = pd.read_csv("data/raw/tcga_luad_wsi/metadata_sorted_by_size.csv", sep="\t")
    print(f"Total slides: {len(df)}")

    
    print("Loading tile encoder...")
    encoder = timm.create_model("hf_hub:prov-gigapath/prov-gigapath", pretrained=True)
    encoder = encoder.eval().cuda()
    print("Tile encoder loaded.")

    transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    done = 0
    skipped = 0
    failed = 0

    for i, row in df.iterrows():
        pid = row["patient_id"]
        fname = row["filename"]
        fsize_mb = row["size"] / 1e6
        emb_path = out_dir / f"{pid}_tile_embeds.pt"

        if emb_path.exists():
            skipped += 1
            continue

        svs_path = wsi_dir / fname
        if not svs_path.exists():
            print(f"[SKIP] {pid}: SVS not found")
            skipped += 1
            continue

        if fsize_mb > 2000:
            print(f"[SKIP] {pid}: too large ({fsize_mb:.0f} MB)")
            skipped += 1
            continue

        print(f"[{done+failed+1}] {pid} ({fsize_mb:.0f} MB)...", end=" ", flush=True)
        t0 = time.time()

        try:
            import openslide
            slide = openslide.OpenSlide(str(svs_path))
            level = min(slide.level_count - 1, 0)
            w, h = slide.level_dimensions[level]
            tile_size = 256

            tiles = []
            coords = []
            for y in range(0, h - tile_size + 1, tile_size):
                for x in range(0, w - tile_size + 1, tile_size):
                    tile = slide.read_region((x, y), level, (tile_size, tile_size)).convert("RGB")
                    import numpy as np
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
                print(f"no tissue tiles found")
                failed += 1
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
            print(f"{len(tiles)} tiles, {tile_embeds.shape}, {elapsed:.1f}s")
            done += 1

        except Exception as e:
            print(f"FAILED: {e}")
            failed += 1

        
        gc.collect()
        torch.cuda.empty_cache()

    print(f"\nDone: {done} | Skipped: {skipped} | Failed: {failed}")

if __name__ == "__main__":
    main()

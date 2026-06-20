import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import pandas as pd
import numpy as np
import os, json, math
from pathlib import Path
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score

class TileEmbeddingDataset(Dataset):
    def __init__(self, slide_ids, labels, emb_dir, max_tiles=2048):
        self.slide_ids = slide_ids
        self.labels = labels
        self.emb_dir = Path(emb_dir)
        self.max_tiles = max_tiles

    def __len__(self):
        return len(self.slide_ids)

    def __getitem__(self, idx):
        sid = self.slide_ids[idx]
        label = self.labels[idx]
        emb_path = self.emb_dir / f"{sid}_tile_embeds.pt"
        tiles = torch.load(emb_path, map_location="cpu")
        if len(tiles) > self.max_tiles:
            perm = torch.randperm(len(tiles))[:self.max_tiles]
            tiles = tiles[perm]
        return tiles, torch.tensor(label, dtype=torch.float32), sid

def collate_fn(batch):
    tiles_list, labels, sids = zip(*batch)
    return list(tiles_list), torch.stack(labels), list(sids)

class NystromAttention(nn.Module):
    def __init__(self, dim, heads=8, num_landmarks=64, dropout=0.1):
        super().__init__()
        self.heads = heads
        self.head_dim = dim // heads
        self.scale = self.head_dim ** -0.5
        self.num_landmarks = num_landmarks

        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]

        if N <= self.num_landmarks or self.num_landmarks <= 0:
            # Standard attention for small sequences
            attn = (q @ k.transpose(-2, -1)) * self.scale
            attn = attn.softmax(dim=-1)
            attn = self.dropout(attn)
            x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        else:
            # Nystrom approximation
            m = self.num_landmarks
            # Select landmark points via stride sampling
            stride = N // m
            idx = torch.arange(0, N, stride, device=x.device)[:m]

            q_landmarks = q[:, :, idx, :]
            k_landmarks = k[:, :, idx, :]

            kernel_1 = F.softmax(q @ k_landmarks.transpose(-2, -1) * self.scale, dim=-1)
            kernel_2 = F.softmax(q_landmarks @ k_landmarks.transpose(-2, -1) * self.scale, dim=-1)
            kernel_3 = F.softmax(q_landmarks @ k.transpose(-2, -1) * self.scale, dim=-1)

            kernel_2_inv = torch.linalg.pinv(kernel_2)
            x = (kernel_1 @ kernel_2_inv @ kernel_3 @ v).transpose(1, 2).reshape(B, N, C)

        x = self.proj(x)
        return x

class PPEG(nn.Module):
    """Pyramid Position Encoding Generator"""
    def __init__(self, dim):
        super().__init__()
        self.proj = nn.Conv2d(dim, dim, 3, 1, 1, groups=dim)
        self.proj1 = nn.Conv2d(dim, dim, 5, 1, 2, groups=dim)
        self.proj2 = nn.Conv2d(dim, dim, 7, 1, 3, groups=dim)

    def forward(self, x, H, W):
        B, N, C = x.shape
        cls_token = x[:, :1]
        feat = x[:, 1:]

        feat = feat.transpose(1, 2).view(B, C, H, W)
        feat = self.proj(feat) + feat + self.proj1(feat) + self.proj2(feat)
        feat = feat.flatten(2).transpose(1, 2)

        x = torch.cat([cls_token, feat], dim=1)
        return x

class TransMILBlock(nn.Module):
    def __init__(self, dim, heads=8, num_landmarks=64, dropout=0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = NystromAttention(dim, heads=heads, num_landmarks=num_landmarks, dropout=dropout)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * 4, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x

class TransMIL(nn.Module):
    def __init__(self, input_dim=1536, hidden_dim=512, n_classes=1, dropout=0.25):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )

        self.cls_token = nn.Parameter(torch.randn(1, 1, hidden_dim))
        self.layer1 = TransMILBlock(hidden_dim, heads=8, num_landmarks=64, dropout=0.1)
        self.ppeg = PPEG(hidden_dim)
        self.layer2 = TransMILBlock(hidden_dim, heads=8, num_landmarks=64, dropout=0.1)

        self.norm = nn.LayerNorm(hidden_dim)
        self.classifier = nn.Linear(hidden_dim, n_classes)

    def forward(self, tiles):
        # tiles: [N, input_dim]
        h = self.proj(tiles).unsqueeze(0)  # [1, N, hidden_dim]

        # Add cls token
        cls = self.cls_token.expand(1, -1, -1)
        h = torch.cat([cls, h], dim=1)  # [1, N+1, hidden_dim]

        # Layer 1
        h = self.layer1(h)

        # PPEG - arrange tiles into pseudo-grid
        N = h.shape[1] - 1
        H = W = int(math.ceil(math.sqrt(N)))
        # Pad to fill the grid
        pad_len = H * W - N
        if pad_len > 0:
            pad = torch.zeros(1, pad_len, h.shape[2], device=h.device)
            h = torch.cat([h, pad], dim=1)
        h = self.ppeg(h, H, W)
        if pad_len > 0:
            h = torch.cat([h[:, :N+1], h[:, N+1+pad_len:]], dim=1) if pad_len > 0 else h
            h = h[:, :N+1]

        # Layer 2
        h = self.layer2(h)
        h = self.norm(h)

        # Classify from cls token
        logit = self.classifier(h[:, 0]).squeeze()
        return logit

def train_one_epoch(model, dataloader, optimizer, device):
    model.train()
    total_loss = 0
    for tiles_list, labels, _ in dataloader:
        labels = labels.to(device)
        optimizer.zero_grad()
        batch_loss = 0
        for i, tiles in enumerate(tiles_list):
            tiles = tiles.to(device)
            logit = model(tiles)
            loss = F.binary_cross_entropy_with_logits(logit, labels[i])
            batch_loss += loss
        batch_loss /= len(tiles_list)
        batch_loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        total_loss += batch_loss.item()
    return total_loss / len(dataloader)

@torch.no_grad()
def evaluate(model, dataloader, device):
    model.eval()
    all_probs, all_labels = [], []
    for tiles_list, labels, _ in dataloader:
        for i, tiles in enumerate(tiles_list):
            tiles = tiles.to(device)
            logit = model(tiles)
            prob = torch.sigmoid(logit).cpu().item()
            all_probs.append(prob)
            all_labels.append(labels[i].item())
    all_probs = np.array(all_probs)
    all_labels = np.array(all_labels)
    if len(np.unique(all_labels)) < 2:
        return 0.5
    return roc_auc_score(all_labels, all_probs)

def run_experiment(gene, emb_dir, label_path, n_folds=5, epochs=30, lr=2e-5, device="cuda"):
    print(f"\n{'='*60}")
    print(f"  {gene} — TransMIL — {n_folds}-fold cross-validation")
    print(f"{'='*60}")

    df = pd.read_csv(label_path)
    slide_ids = df["slide_id"].values
    labels = df["label"].values
    print(f"  Samples: {len(df)} ({labels.sum():.0f} mutant, {(1-labels).sum():.0f} WT)")

    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=42)
    fold_aucs = []

    for fold, (train_idx, val_idx) in enumerate(skf.split(slide_ids, labels)):
        train_ds = TileEmbeddingDataset(slide_ids[train_idx], labels[train_idx], emb_dir)
        val_ds = TileEmbeddingDataset(slide_ids[val_idx], labels[val_idx], emb_dir)
        train_dl = DataLoader(train_ds, batch_size=1, shuffle=True, collate_fn=collate_fn, num_workers=0)
        val_dl = DataLoader(val_ds, batch_size=1, shuffle=False, collate_fn=collate_fn, num_workers=0)

        model = TransMIL(input_dim=1536, hidden_dim=512).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

        best_auc = 0
        patience_counter = 0
        for epoch in range(epochs):
            loss = train_one_epoch(model, train_dl, optimizer, device)
            auc = evaluate(model, val_dl, device)
            scheduler.step()
            if auc > best_auc:
                best_auc = auc
                patience_counter = 0
            else:
                patience_counter += 1
                if patience_counter >= 7:
                    break

        fold_aucs.append(best_auc)
        print(f"  Fold {fold+1}: AUC = {best_auc:.4f}")

        del model, optimizer, scheduler
        torch.cuda.empty_cache()

    mean_auc = np.mean(fold_aucs)
    std_auc = np.std(fold_aucs)
    print(f"\n  {gene} Result: AUC = {mean_auc:.4f} ± {std_auc:.4f}")
    return {"gene": gene, "mean_auc": mean_auc, "std_auc": std_auc, "fold_aucs": fold_aucs}

if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    emb_dir = "data/processed/tile_embeddings"
    results = []

    for gene in ["TP53", "PIK3CA", "NTRK3"]:
        label_path = f"data/labels/clam_labels_{gene}.csv"
        result = run_experiment(gene, emb_dir, label_path, device=device)
        results.append(result)

    print(f"\n{'='*60}")
    print(f"  FINAL RESULTS — TransMIL")
    print(f"{'='*60}")
    for r in results:
        print(f"  {r['gene']}: AUC = {r['mean_auc']:.4f} ± {r['std_auc']:.4f}")

    os.makedirs("results", exist_ok=True)
    with open("results/transmil_results.json", "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to results/transmil_results.json")

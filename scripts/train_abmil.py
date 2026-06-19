import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import pandas as pd
import numpy as np
import os, sys, json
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

class AbMIL(nn.Module):
    def __init__(self, input_dim=1536, hidden_dim=256, dropout=0.25):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.attention = nn.Sequential(
            nn.Linear(hidden_dim, 128),
            nn.Tanh(),
            nn.Linear(128, 1),
        )
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, tiles):
        h = self.proj(tiles)
        a = self.attention(h)
        a = F.softmax(a, dim=0)
        slide_rep = (a * h).sum(dim=0, keepdim=True)
        logit = self.classifier(slide_rep)
        return logit.squeeze(), a.squeeze()

class GatedAbMIL(nn.Module):
    def __init__(self, input_dim=1536, hidden_dim=256, dropout=0.25):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.att_v = nn.Sequential(nn.Linear(hidden_dim, 128), nn.Tanh())
        self.att_u = nn.Sequential(nn.Linear(hidden_dim, 128), nn.Sigmoid())
        self.att_w = nn.Linear(128, 1)
        self.classifier = nn.Linear(hidden_dim, 1)

    def forward(self, tiles):
        h = self.proj(tiles)
        a = self.att_w(self.att_v(h) * self.att_u(h))
        a = F.softmax(a, dim=0)
        slide_rep = (a * h).sum(dim=0, keepdim=True)
        logit = self.classifier(slide_rep)
        return logit.squeeze(), a.squeeze()

def train_one_epoch(model, dataloader, optimizer, device):
    model.train()
    total_loss = 0
    for tiles_list, labels, _ in dataloader:
        labels = labels.to(device)
        optimizer.zero_grad()
        batch_loss = 0
        for i, tiles in enumerate(tiles_list):
            tiles = tiles.to(device)
            logit, _ = model(tiles)
            loss = F.binary_cross_entropy_with_logits(logit, labels[i])
            batch_loss += loss
        batch_loss /= len(tiles_list)
        batch_loss.backward()
        optimizer.step()
        total_loss += batch_loss.item()
    return total_loss / len(dataloader)

@torch.no_grad()
def evaluate(model, dataloader, device):
    model.eval()
    all_probs, all_labels = [], []
    for tiles_list, labels, _ in dataloader:
        labels = labels.to(device)
        for i, tiles in enumerate(tiles_list):
            tiles = tiles.to(device)
            logit, _ = model(tiles)
            prob = torch.sigmoid(logit).cpu().item()
            all_probs.append(prob)
            all_labels.append(labels[i].cpu().item())
    all_probs = np.array(all_probs)
    all_labels = np.array(all_labels)
    if len(np.unique(all_labels)) < 2:
        return 0.5, all_probs, all_labels
    auc = roc_auc_score(all_labels, all_probs)
    return auc, all_probs, all_labels

def run_experiment(gene, emb_dir, label_path, n_folds=5, epochs=30, lr=1e-4, device="cuda"):
    print(f"\n{'='*60}")
    print(f"  {gene} — {n_folds}-fold cross-validation")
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

        model = GatedAbMIL(input_dim=1536).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)

        best_auc = 0
        patience_counter = 0
        for epoch in range(epochs):
            loss = train_one_epoch(model, train_dl, optimizer, device)
            auc, _, _ = evaluate(model, val_dl, device)
            if auc > best_auc:
                best_auc = auc
                patience_counter = 0
            else:
                patience_counter += 1
                if patience_counter >= 7:
                    break

        fold_aucs.append(best_auc)
        print(f"  Fold {fold+1}: AUC = {best_auc:.4f}")

        del model, optimizer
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
    print(f"  FINAL RESULTS")
    print(f"{'='*60}")
    for r in results:
        print(f"  {r['gene']}: AUC = {r['mean_auc']:.4f} ± {r['std_auc']:.4f}")

    os.makedirs("results", exist_ok=True)
    with open("results/abmil_results.json", "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to results/abmil_results.json")

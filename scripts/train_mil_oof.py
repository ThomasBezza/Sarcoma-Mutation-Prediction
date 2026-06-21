"""MIL baselines with OOF predictions + bootstrap CIs matching the paper's methodology."""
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
        tiles = torch.load(self.emb_dir / f"{sid}_tile_embeds.pt", map_location="cpu")
        if len(tiles) > self.max_tiles:
            perm = torch.randperm(len(tiles))[:self.max_tiles]
            tiles = tiles[perm]
        return tiles, torch.tensor(label, dtype=torch.float32), sid

def collate_fn(batch):
    tiles_list, labels, sids = zip(*batch)
    return list(tiles_list), torch.stack(labels), list(sids)

# ── Models ──────────────────────────────────────────────────
class GatedAbMIL(nn.Module):
    def __init__(self, input_dim=1536, hidden_dim=256, dropout=0.25):
        super().__init__()
        self.proj = nn.Sequential(nn.Linear(input_dim, hidden_dim), nn.ReLU(), nn.Dropout(dropout))
        self.att_v = nn.Sequential(nn.Linear(hidden_dim, 128), nn.Tanh())
        self.att_u = nn.Sequential(nn.Linear(hidden_dim, 128), nn.Sigmoid())
        self.att_w = nn.Linear(128, 1)
        self.classifier = nn.Linear(hidden_dim, 1)
    def forward(self, tiles, **kwargs):
        h = self.proj(tiles)
        a = self.att_w(self.att_v(h) * self.att_u(h))
        a = F.softmax(a, dim=0)
        slide_rep = (a * h).sum(dim=0, keepdim=True)
        return self.classifier(slide_rep).squeeze(), a.squeeze()

class CLAM_SB(nn.Module):
    def __init__(self, input_dim=1536, hidden_dim=256, dropout=0.25, k_sample=8):
        super().__init__()
        self.k_sample = k_sample
        self.proj = nn.Sequential(nn.Linear(input_dim, hidden_dim), nn.ReLU(), nn.Dropout(dropout))
        self.att_v = nn.Sequential(nn.Linear(hidden_dim, 128), nn.Tanh())
        self.att_u = nn.Sequential(nn.Linear(hidden_dim, 128), nn.Sigmoid())
        self.att_w = nn.Linear(128, 1)
        self.classifier = nn.Linear(hidden_dim, 1)
        self.inst_classifier = nn.Linear(hidden_dim, 2)
    def forward(self, tiles, label=None, return_inst_loss=False):
        h = self.proj(tiles)
        a = self.att_w(self.att_v(h) * self.att_u(h))
        a = F.softmax(a, dim=0)
        slide_rep = (a * h).sum(dim=0, keepdim=True)
        logit = self.classifier(slide_rep).squeeze()
        inst_loss = torch.tensor(0.0, device=tiles.device)
        if return_inst_loss and label is not None:
            k = min(self.k_sample, a.shape[0])
            att_scores = a.squeeze()
            _, top_idx = torch.topk(att_scores, k)
            _, bot_idx = torch.topk(att_scores, k, largest=False)
            top_targets = torch.ones(k, dtype=torch.long, device=h.device) if int(label.item()) == 1 else torch.zeros(k, dtype=torch.long, device=h.device)
            bot_targets = torch.zeros(k, dtype=torch.long, device=h.device)
            inst_loss = (F.cross_entropy(self.inst_classifier(h[top_idx]), top_targets) + F.cross_entropy(self.inst_classifier(h[bot_idx]), bot_targets)) / 2
        return logit, a.squeeze(), inst_loss

class NystromAttention(nn.Module):
    def __init__(self, dim, heads=8, num_landmarks=64, dropout=0.1):
        super().__init__()
        self.heads = heads; self.head_dim = dim // heads; self.scale = self.head_dim ** -0.5
        self.num_landmarks = num_landmarks
        self.qkv = nn.Linear(dim, dim * 3); self.proj = nn.Linear(dim, dim); self.dropout = nn.Dropout(dropout)
    def forward(self, x):
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        if N <= self.num_landmarks:
            attn = (q @ k.transpose(-2, -1)) * self.scale
            x = (attn.softmax(dim=-1) @ v).transpose(1, 2).reshape(B, N, C)
        else:
            m = self.num_landmarks; stride = N // m; idx = torch.arange(0, N, stride, device=x.device)[:m]
            q_l, k_l = q[:,:,idx,:], k[:,:,idx,:]
            k1 = F.softmax(q @ k_l.transpose(-2,-1) * self.scale, dim=-1)
            k2 = F.softmax(q_l @ k_l.transpose(-2,-1) * self.scale, dim=-1)
            k3 = F.softmax(q_l @ k.transpose(-2,-1) * self.scale, dim=-1)
            x = (k1 @ torch.linalg.pinv(k2) @ k3 @ v).transpose(1, 2).reshape(B, N, C)
        return self.proj(x)

class PPEG(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.proj = nn.Conv2d(dim, dim, 3, 1, 1, groups=dim)
        self.proj1 = nn.Conv2d(dim, dim, 5, 1, 2, groups=dim)
        self.proj2 = nn.Conv2d(dim, dim, 7, 1, 3, groups=dim)
    def forward(self, x, H, W):
        B, N, C = x.shape; cls = x[:,:1]; feat = x[:,1:]
        feat = feat.transpose(1,2).view(B, C, H, W)
        feat = self.proj(feat) + feat + self.proj1(feat) + self.proj2(feat)
        return torch.cat([cls, feat.flatten(2).transpose(1,2)], dim=1)

class TransMIL(nn.Module):
    def __init__(self, input_dim=1536, hidden_dim=512, dropout=0.25):
        super().__init__()
        self.proj = nn.Sequential(nn.Linear(input_dim, hidden_dim), nn.ReLU(), nn.Dropout(dropout))
        self.cls_token = nn.Parameter(torch.randn(1, 1, hidden_dim))
        self.norm1 = nn.LayerNorm(hidden_dim); self.attn1 = NystromAttention(hidden_dim)
        self.mlp1 = nn.Sequential(nn.Linear(hidden_dim, hidden_dim*4), nn.GELU(), nn.Dropout(0.1), nn.Linear(hidden_dim*4, hidden_dim))
        self.ppeg = PPEG(hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim); self.attn2 = NystromAttention(hidden_dim)
        self.mlp2 = nn.Sequential(nn.Linear(hidden_dim, hidden_dim*4), nn.GELU(), nn.Dropout(0.1), nn.Linear(hidden_dim*4, hidden_dim))
        self.norm_out = nn.LayerNorm(hidden_dim); self.classifier = nn.Linear(hidden_dim, 1)
    def forward(self, tiles, **kwargs):
        h = self.proj(tiles).unsqueeze(0)
        h = torch.cat([self.cls_token.expand(1,-1,-1), h], dim=1)
        h = h + self.attn1(self.norm1(h)); h = h + self.mlp1(h)
        N = h.shape[1] - 1; H = W = int(math.ceil(math.sqrt(N)))
        pad = H*W - N
        if pad > 0: h = torch.cat([h, torch.zeros(1, pad, h.shape[2], device=h.device)], dim=1)
        h = self.ppeg(h, H, W)
        if pad > 0: h = h[:, :N+1]
        h = h + self.attn2(self.norm2(h)); h = h + self.mlp2(h)
        return self.classifier(self.norm_out(h)[:, 0]).squeeze(), None

# ── Training ────────────────────────────────────────────────
def train_epoch(model, dl, opt, device, model_name):
    model.train(); total = 0
    for tiles_list, labels, _ in dl:
        labels = labels.to(device); opt.zero_grad(); loss = 0
        for i, t in enumerate(tiles_list):
            t = t.to(device)
            if model_name == "CLAM-SB":
                logit, _, inst = model(t, label=labels[i], return_inst_loss=True)
                loss += F.binary_cross_entropy_with_logits(logit, labels[i]) + 0.3 * inst
            else:
                logit, _ = model(t)
                loss += F.binary_cross_entropy_with_logits(logit, labels[i])
        (loss / len(tiles_list)).backward(); opt.step(); total += loss.item() / len(tiles_list)
    return total / len(dl)

@torch.no_grad()
def predict(model, dl, device):
    model.eval(); probs, labels = [], []
    for tiles_list, lbl, _ in dl:
        for i, t in enumerate(tiles_list):
            t = t.to(device)
            logit, _ = model(t) if not isinstance(model, CLAM_SB) else (model(t)[0], None)
            probs.append(torch.sigmoid(logit).cpu().item())
            labels.append(lbl[i].item())
    return np.array(probs), np.array(labels)

def bootstrap_auc(y_true, y_prob, n=1000, seed=42):
    rng = np.random.default_rng(seed)
    auc = roc_auc_score(y_true, y_prob)
    aucs = []
    for _ in range(n):
        idx = rng.integers(0, len(y_true), size=len(y_true))
        if len(np.unique(y_true[idx])) < 2: continue
        aucs.append(roc_auc_score(y_true[idx], y_prob[idx]))
    return auc, float(np.percentile(aucs, 2.5)), float(np.percentile(aucs, 97.5))

# ── Main ────────────────────────────────────────────────────
MODELS = {
    "AbMIL": lambda: GatedAbMIL(1536),
    "CLAM-SB": lambda: CLAM_SB(1536),
    "TransMIL": lambda: TransMIL(1536),
}
LR = {"AbMIL": 1e-4, "CLAM-SB": 1e-4, "TransMIL": 2e-5}

def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    emb_dir = "data/processed/tile_embeddings"
    outer_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    results = []

    for gene in ["TP53", "PIK3CA", "NTRK3"]:
        df = pd.read_csv(f"data/labels/clam_labels_{gene}.csv")
        sids, labels = df["slide_id"].values, df["label"].values
        n_pos = int(labels.sum())
        print(f"\n{'='*60}\n  {gene}: {len(df)} slides ({n_pos} pos, {len(df)-n_pos} neg)\n{'='*60}")

        for model_name, model_fn in MODELS.items():
            print(f"\n  --- {model_name} ---")
            oof_probs = np.zeros(len(sids))
            oof_labels = np.zeros(len(sids))

            for fold, (train_idx, test_idx) in enumerate(outer_cv.split(sids, labels)):
                # Split training into train/val for early stopping
                inner_split = StratifiedKFold(n_splits=5, shuffle=True, random_state=123)
                tr_inner, val_inner = next(inner_split.split(sids[train_idx], labels[train_idx]))
                actual_train = train_idx[tr_inner]
                actual_val = train_idx[val_inner]

                train_ds = TileEmbeddingDataset(sids[actual_train], labels[actual_train], emb_dir)
                val_ds = TileEmbeddingDataset(sids[actual_val], labels[actual_val], emb_dir)
                test_ds = TileEmbeddingDataset(sids[test_idx], labels[test_idx], emb_dir)

                train_dl = DataLoader(train_ds, batch_size=1, shuffle=True, collate_fn=collate_fn, num_workers=0)
                val_dl = DataLoader(val_ds, batch_size=1, shuffle=False, collate_fn=collate_fn, num_workers=0)
                test_dl = DataLoader(test_ds, batch_size=1, shuffle=False, collate_fn=collate_fn, num_workers=0)

                model = model_fn().to(device)
                opt = torch.optim.Adam(model.parameters(), lr=LR[model_name], weight_decay=1e-5)
                best_state = None; best_val_auc = 0; patience = 0

                for epoch in range(30):
                    train_epoch(model, train_dl, opt, device, model_name)
                    val_probs, val_labels = predict(model, val_dl, device)
                    val_auc = roc_auc_score(val_labels, val_probs) if len(np.unique(val_labels)) > 1 else 0.5
                    if val_auc > best_val_auc:
                        best_val_auc = val_auc
                        best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                        patience = 0
                    else:
                        patience += 1
                        if patience >= 7: break

                # Load best model and predict on HELD-OUT test fold
                model.load_state_dict(best_state)
                test_probs, test_labels = predict(model, test_dl, device)
                oof_probs[test_idx] = test_probs
                oof_labels[test_idx] = test_labels

                fold_auc = roc_auc_score(test_labels, test_probs) if len(np.unique(test_labels)) > 1 else 0.5
                print(f"    Fold {fold+1}: test AUC = {fold_auc:.4f} (val AUC = {best_val_auc:.4f})")

                del model, opt, best_state; torch.cuda.empty_cache()

            auc, ci_low, ci_high = bootstrap_auc(oof_labels, oof_probs)
            print(f"  {model_name} → AUC = {auc:.4f} (95% CI: {ci_low:.4f}–{ci_high:.4f})")

            results.append({
                "gene": gene, "model": model_name,
                "auc": round(auc, 4), "ci_lower": round(ci_low, 4), "ci_upper": round(ci_high, 4),
                "n_samples": len(sids), "n_pos": n_pos,
            })

    os.makedirs("results", exist_ok=True)
    with open("results/mil_oof_results.json", "w") as f:
        json.dump(results, f, indent=2)

    print(f"\n{'='*60}\n  FINAL RESULTS (OOF + Bootstrap 95% CI)\n{'='*60}")
    for r in results:
        print(f"  {r['gene']:8s}  {r['model']:10s}  AUC={r['auc']:.4f}  ({r['ci_lower']:.4f}–{r['ci_upper']:.4f})")
    print(f"\nSaved to results/mil_oof_results.json")

if __name__ == "__main__":
    main()

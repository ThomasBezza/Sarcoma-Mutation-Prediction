"""Generate attention heatmaps for LongNet and AbMIL."""
import torch, torch.nn as nn, torch.nn.functional as F
import numpy as np, pandas as pd, os, gc
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, matplotlib.patches as patches
from pathlib import Path

class GatedAbMIL(nn.Module):
    def __init__(self,d=1536,h=256,dr=0.25):
        super().__init__()
        self.proj=nn.Sequential(nn.Linear(d,h),nn.ReLU(),nn.Dropout(dr))
        self.av=nn.Sequential(nn.Linear(h,128),nn.Tanh())
        self.au=nn.Sequential(nn.Linear(h,128),nn.Sigmoid())
        self.aw=nn.Linear(128,1); self.cls=nn.Linear(h,1)
    def forward(self,x):
        h=self.proj(x); a=F.softmax(self.aw(self.av(h)*self.au(h)),dim=0)
        return self.cls((a*h).sum(0,keepdim=True)).squeeze(), a.squeeze()

def plot_heatmap(coords, scores, title, save_path, cmap="viridis"):
    coords=np.array(coords); scores=np.array(scores)
    if scores.max()>scores.min():
        sn=(scores-scores.min())/(scores.max()-scores.min())
    else:
        sn=np.ones_like(scores)*0.5
    ts=256; xn,yn=coords.min(axis=0); xx,yx=coords.max(axis=0)
    fw=max(6,(xx-xn)/(yx-yn+1)*6) if (yx-yn)>0 else 6
    fig,ax=plt.subplots(1,1,figsize=(fw,6))
    cm=plt.get_cmap(cmap)
    for i,(x,y) in enumerate(coords):
        ax.add_patch(patches.Rectangle(((x-xn)/ts,(y-yn)/ts),1,1,facecolor=cm(sn[i]),edgecolor='none',alpha=0.8))
    ax.set_xlim(0,(xx-xn)/ts+1); ax.set_ylim((yx-yn)/ts+1,0); ax.set_aspect('equal')
    ax.set_title(title,fontsize=11); ax.axis('off')
    sm=plt.cm.ScalarMappable(cmap=cm,norm=plt.Normalize(vmin=scores.min(),vmax=scores.max()))
    plt.colorbar(sm,ax=ax,fraction=0.046,pad=0.04,label="Importance")
    plt.tight_layout(); plt.savefig(save_path,dpi=150,bbox_inches='tight'); plt.close()
    print(f"  Saved: {save_path}")

def main():
    dev="cuda" if torch.cuda.is_available() else "cpu"
    emb_dir=Path("data/processed/tile_embeddings")
    out_dir=Path("results/heatmaps"); out_dir.mkdir(parents=True,exist_ok=True)

    # Select patients
    targets={}
    for gene,n in [("NTRK3",3),("TP53",2)]:
        df=pd.read_csv(f"data/labels/matched/labels_{gene}_matched.csv")
        muts=df[df["label"]==1]["slide_id"].values
        picks=[]
        for pid in muts:
            if (emb_dir/f"{pid}_tile_embeds.pt").exists() and (emb_dir/f"{pid}_coords.pt").exists():
                picks.append(pid)
                if len(picks)>=n: break
        targets[gene]=picks
    print("Target patients:")
    for g,p in targets.items(): print(f"  {g}: {p}")

    # Load LongNet
    print("\nLoading encoders...")
    from gigapath.pipeline import load_tile_slide_encoder, run_inference_with_slide_encoder
    tile_enc, slide_enc = load_tile_slide_encoder(global_pool=True)

    # Hook to capture per-tile embeddings before global pooling
    per_tile_cache = {}
    def encoder_hook(module, inp, out):
        if isinstance(out, dict) and 'encoder_states' in out:
            per_tile_cache['emb'] = out['encoder_states'][-1].detach().cpu()
    hook = slide_enc.encoder.register_forward_hook(encoder_hook)
    print("Encoders loaded.\n")

    for gene, pids in targets.items():
        gene_df=pd.read_csv(f"data/labels/matched/labels_{gene}_matched.csv")
        for pid in pids:
            print(f"{'='*60}\n  {pid} ({gene} mutant)\n{'='*60}")
            te=torch.load(emb_dir/f"{pid}_tile_embeds.pt",map_location="cpu",weights_only=True)
            co=torch.load(emb_dir/f"{pid}_coords.pt",map_location="cpu",weights_only=True)
            coords_np=co.numpy()
            print(f"  Tiles: {te.shape[0]}")

            # ── LongNet embedding norm ──
            print("  Running LongNet...")
            try:
                per_tile_cache.clear()
                with torch.no_grad():
                    run_inference_with_slide_encoder(slide_encoder_model=slide_enc,
                        tile_embeds=te.unsqueeze(0), coords=co.unsqueeze(0))
                if 'emb' in per_tile_cache:
                    emb=per_tile_cache['emb'].squeeze(0)
                    norms=torch.norm(emb,dim=-1).numpy()
                    if len(norms)>len(coords_np): norms=norms[1:]  # skip CLS
                    if len(norms)>len(coords_np): norms=norms[:len(coords_np)]
                    plot_heatmap(coords_np,norms,
                        f"LongNet Embedding Importance — {pid} ({gene} mut)",
                        out_dir/f"{pid}_longnet_importance.png","viridis")
            except Exception as e:
                print(f"  LongNet failed: {e}")

            # ── AbMIL attention ──
            print("  Training AbMIL...")
            try:
                mask=gene_df["slide_id"]!=pid
                tr_s,tr_l=gene_df[mask]["slide_id"].values, gene_df[mask]["label"].values
                pw=torch.tensor((tr_l==0).sum()/max((tr_l==1).sum(),1),dtype=torch.float32).to(dev)
                from torch.utils.data import Dataset,DataLoader
                class DS(Dataset):
                    def __init__(s,sids,labs):
                        s.sids=sids;s.labs=labs
                    def __len__(s): return len(s.sids)
                    def __getitem__(s,i):
                        t=torch.load(emb_dir/f"{s.sids[i]}_tile_embeds.pt",map_location="cpu",weights_only=True)
                        if len(t)>2048: t=t[torch.randperm(len(t))[:2048]]
                        return t,torch.tensor(s.labs[i],dtype=torch.float32)
                def col(b): t,l=zip(*b); return list(t),torch.stack(l)
                dl=DataLoader(DS(tr_s,tr_l),batch_size=1,shuffle=True,collate_fn=col,num_workers=0)
                model=GatedAbMIL().to(dev)
                opt=torch.optim.Adam(model.parameters(),lr=1e-4,weight_decay=1e-5)
                model.train()
                for ep in range(15):
                    for tl,lb in dl:
                        lb=lb.to(dev); opt.zero_grad(); loss=0
                        for i,t in enumerate(tl):
                            lo,_=model(t.to(dev))
                            loss+=F.binary_cross_entropy_with_logits(lo,lb[i],pos_weight=pw)
                        (loss/len(tl)).backward(); opt.step()
                model.eval()
                with torch.no_grad():
                    logit,attn=model(te.to(dev))
                    prob=torch.sigmoid(logit).item()
                plot_heatmap(coords_np,attn.cpu().numpy(),
                    f"AbMIL Attention — {pid} ({gene} mut) [p={prob:.3f}]",
                    out_dir/f"{pid}_abmil_attention.png","inferno")
                del model,opt; torch.cuda.empty_cache()
            except Exception as e:
                print(f"  AbMIL failed: {e}")

            gc.collect(); torch.cuda.empty_cache()

    hook.remove()
    print(f"\nAll heatmaps saved to {out_dir}/")
    for f in sorted(out_dir.glob("*.png")): print(f"  {f.name}")

if __name__=="__main__": main()

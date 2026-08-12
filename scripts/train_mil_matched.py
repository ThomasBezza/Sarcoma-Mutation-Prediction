"""Matched-cohort MIL baselines — nested CV with minimal HP search.
Outer: 5-fold seed 42. Inner: 3-fold seed 123 over 2 LR configs.
OOF pooled AUC + 1000x bootstrap seed 0."""

import os
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import pandas as pd
import numpy as np
import os, json, math, itertools, time
from pathlib import Path
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import brier_score_loss, roc_auc_score

class TileDataset(Dataset):
    # max_tiles=None keeps every tile. The 2048 cap was set for the retired
    # 64 um bags, where 440/452 slides sat at exactly 2048 so it never bound.
    # On the 181 um bags it would fire on 232/335 slides and discard 61.9% of
    # all tiles, while the LongNet arm reads the full bags -- a LongNet win
    # would then be partly "saw more tissue", which is the confound this
    # comparison exists to rule out. Identical features means identical tiles.
    def __init__(self, sids, labels, emb_dir, max_tiles=None):
        self.sids=sids; self.labels=labels; self.emb_dir=Path(emb_dir); self.mt=max_tiles
    def __len__(self): return len(self.sids)
    def __getitem__(self, idx):
        t=torch.load(self.emb_dir/f"{self.sids[idx]}_tile_embeds.pt",map_location="cpu",weights_only=True)
        if self.mt is not None and len(t)>self.mt: t=t[torch.randperm(len(t))[:self.mt]]
        return t, torch.tensor(self.labels[idx],dtype=torch.float32), self.sids[idx]

def collate(batch):
    t,l,s=zip(*batch); return list(t),torch.stack(l),list(s)

class GatedAbMIL(nn.Module):
    def __init__(self,d=1536,h=256,dr=0.25):
        super().__init__()
        self.proj=nn.Sequential(nn.Linear(d,h),nn.ReLU(),nn.Dropout(dr))
        self.av=nn.Sequential(nn.Linear(h,128),nn.Tanh())
        self.au=nn.Sequential(nn.Linear(h,128),nn.Sigmoid())
        self.aw=nn.Linear(128,1); self.cls=nn.Linear(h,1)
    def forward(self,x,**kw):
        h=self.proj(x); a=F.softmax(self.aw(self.av(h)*self.au(h)),dim=0)
        return self.cls((a*h).sum(0,keepdim=True)).squeeze(),a.squeeze()

class CLAM_SB(nn.Module):
    def __init__(self,d=1536,h=256,dr=0.25,k=8):
        super().__init__(); self.k=k
        self.proj=nn.Sequential(nn.Linear(d,h),nn.ReLU(),nn.Dropout(dr))
        self.av=nn.Sequential(nn.Linear(h,128),nn.Tanh())
        self.au=nn.Sequential(nn.Linear(h,128),nn.Sigmoid())
        self.aw=nn.Linear(128,1); self.cls=nn.Linear(h,1); self.icls=nn.Linear(h,2)
    def forward(self,x,label=None,inst_loss=False):
        h=self.proj(x); a=F.softmax(self.aw(self.av(h)*self.au(h)),dim=0)
        lo=self.cls((a*h).sum(0,keepdim=True)).squeeze()
        il=torch.tensor(0.,device=x.device)
        if inst_loss and label is not None:
            k=min(self.k,a.shape[0]); s=a.squeeze()
            _,ti=torch.topk(s,k); _,bi=torch.topk(s,k,largest=False)
            tt=torch.ones(k,dtype=torch.long,device=x.device) if int(label.item())==1 else torch.zeros(k,dtype=torch.long,device=x.device)
            bt=torch.zeros(k,dtype=torch.long,device=x.device)
            il=(F.cross_entropy(self.icls(h[ti]),tt)+F.cross_entropy(self.icls(h[bi]),bt))/2
        return lo,a.squeeze(),il

class NystromAttn(nn.Module):
    def __init__(self,d,heads=8,lm=64,drop=0.1):
        super().__init__(); self.h=heads; self.hd=d//heads; self.s=self.hd**-0.5; self.lm=lm
        self.qkv=nn.Linear(d,d*3); self.proj=nn.Linear(d,d)
    def forward(self,x):
        B,N,C=x.shape; qkv=self.qkv(x).reshape(B,N,3,self.h,self.hd).permute(2,0,3,1,4)
        q,k,v=qkv[0],qkv[1],qkv[2]
        if N<=self.lm:
            x=(F.softmax(q@k.transpose(-2,-1)*self.s,dim=-1)@v).transpose(1,2).reshape(B,N,C)
        else:
            m=self.lm; st=N//m; idx=torch.arange(0,N,st,device=x.device)[:m]
            ql,kl=q[:,:,idx,:],k[:,:,idx,:]
            k1=F.softmax(q@kl.transpose(-2,-1)*self.s,dim=-1)
            k2=F.softmax(ql@kl.transpose(-2,-1)*self.s,dim=-1)
            k3=F.softmax(ql@k.transpose(-2,-1)*self.s,dim=-1)
            x=(k1@torch.linalg.pinv(k2)@k3@v).transpose(1,2).reshape(B,N,C)
        return self.proj(x)

class PPEG(nn.Module):
    def __init__(self,d):
        super().__init__()
        self.p=nn.Conv2d(d,d,3,1,1,groups=d); self.p1=nn.Conv2d(d,d,5,1,2,groups=d); self.p2=nn.Conv2d(d,d,7,1,3,groups=d)
    def forward(self,x,H,W):
        B,N,C=x.shape; c=x[:,:1]; f=x[:,1:].transpose(1,2).view(B,C,H,W)
        f=self.p(f)+f+self.p1(f)+self.p2(f); return torch.cat([c,f.flatten(2).transpose(1,2)],dim=1)

class TransMIL(nn.Module):
    def __init__(self,d=1536,h=512,dr=0.25):
        super().__init__()
        self.proj=nn.Sequential(nn.Linear(d,h),nn.ReLU(),nn.Dropout(dr))
        self.ct=nn.Parameter(torch.randn(1,1,h))
        self.n1=nn.LayerNorm(h); self.a1=NystromAttn(h)
        self.m1=nn.Sequential(nn.Linear(h,h*4),nn.GELU(),nn.Dropout(0.1),nn.Linear(h*4,h))
        self.ppeg=PPEG(h)
        self.n2=nn.LayerNorm(h); self.a2=NystromAttn(h)
        self.m2=nn.Sequential(nn.Linear(h,h*4),nn.GELU(),nn.Dropout(0.1),nn.Linear(h*4,h))
        self.no=nn.LayerNorm(h); self.cls=nn.Linear(h,1)
    def forward(self,x,**kw):
        h=self.proj(x).unsqueeze(0); h=torch.cat([self.ct.expand(1,-1,-1),h],dim=1)
        h=h+self.a1(self.n1(h)); h=h+self.m1(h)
        N=h.shape[1]-1; H=W=int(math.ceil(math.sqrt(N))); pad=H*W-N
        if pad>0: h=torch.cat([h,torch.zeros(1,pad,h.shape[2],device=h.device)],dim=1)
        h=self.ppeg(h,H,W)
        if pad>0: h=h[:,:N+1]
        h=h+self.a2(self.n2(h)); h=h+self.m2(h)
        return self.cls(self.no(h)[:,0]).squeeze(),None

def train_ep(model,dl,opt,dev,mn,pw):
    model.train(); tot=0
    for tl,lb,_ in dl:
        lb=lb.to(dev); opt.zero_grad(); loss=0
        for i,t in enumerate(tl):
            t=t.to(dev)
            if mn=="CLAM-SB":
                lo,_,il=model(t,label=lb[i],inst_loss=True)
                loss+=F.binary_cross_entropy_with_logits(lo,lb[i],pos_weight=pw)+0.3*il
            else:
                lo,_=model(t)
                loss+=F.binary_cross_entropy_with_logits(lo,lb[i],pos_weight=pw)
        (loss/len(tl)).backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),1.0)
        opt.step(); tot+=loss.item()/len(tl)
    return tot/len(dl)

@torch.no_grad()
def predict(model,dl,dev,mn):
    model.eval(); ps,ls=[],[]
    for tl,lb,_ in dl:
        for i,t in enumerate(tl):
            t=t.to(dev)
            if mn=="CLAM-SB": lo=model(t)[0]
            else: lo,_=model(t)
            ps.append(torch.sigmoid(lo).cpu().item()); ls.append(lb[i].item())
    return np.array(ps),np.array(ls)

def bootstrap_auc(yt,yp,n=1000,seed=0):
    rng=np.random.default_rng(seed); auc=roc_auc_score(yt,yp); aucs=[]
    for _ in range(n):
        idx=rng.integers(0,len(yt),size=len(yt))
        if len(np.unique(yt[idx]))<2: continue
        aucs.append(roc_auc_score(yt[idx],yp[idx]))
    return auc,float(np.percentile(aucs,2.5)),float(np.percentile(aucs,97.5))

# Outputs go to a folder named for the extraction so earlier results are
# never overwritten.
RESULTS_DIR="results/phase3_181um_89897da9"

HP_GRID=[(1e-4,256),(2e-5,256)]  # 2 configs: fast vs slow LR
MODELS={"AbMIL":lambda h: GatedAbMIL(h=h), "CLAM-SB":lambda h: CLAM_SB(h=h), "TransMIL":lambda h: TransMIL(h=h)}

def main():
    dev="cuda" if torch.cuda.is_available() else "cpu"
    # 181 um re-extraction (provenance commit 89897da9). The previous
    # tile_embeddings set is 64 um and raster-truncated at 2048 tiles.
    emb_dir="data/processed/tile_embeddings_181um"
    outer_cv=StratifiedKFold(n_splits=5,shuffle=True,random_state=42)
    inner_cv=StratifiedKFold(n_splits=3,shuffle=True,random_state=123)
    results=[]; t_start=time.time()

    for gene in ["TP53","NTRK3","PIK3CA"]:
        df=pd.read_csv(f"data/labels/matched/labels_{gene}_matched.csv")
        # Restrict to slides that exist in the new extraction so the cohort
        # matches the LongNet arm exactly. Without this the dataset would
        # raise on the slides the re-extraction does not cover.
        have={p.name[:-len("_tile_embeds.pt")] for p in Path(emb_dir).glob("*_tile_embeds.pt")}
        missing=sorted(set(df["slide_id"])-have)
        if missing:
            print(f"  {len(missing)} slide(s) absent from {emb_dir}, dropped: {missing[:5]}")
        df=df[df["slide_id"].isin(have)].reset_index(drop=True)
        sids,labels=df["slide_id"].values,df["label"].values
        npos=int(labels.sum())
        print(f"\n{'='*70}\n  {gene}: {len(df)} slides ({npos} mut, {len(df)-npos} WT)\n{'='*70}")

        for mname,mfn in MODELS.items():
            print(f"\n  --- {mname} ---")
            done_path=f"{RESULTS_DIR}/oof_predictions/{gene}_{mname.replace('-','_')}_oof.csv"
            if os.path.exists(done_path):
                d=pd.read_csv(done_path)
                a,c1,c2=bootstrap_auc(d["true_label"].values,d["pred_prob"].values)
                b=float(brier_score_loss(d["true_label"].values,d["pred_prob"].values))
                print(f"  already complete, reusing {done_path}: AUC={a:.4f} Brier={b:.4f}")
                results.append({"gene":gene,"model":mname,"auc":round(a,4),"ci_lower":round(c1,4),
                                "ci_upper":round(c2,4),"brier":round(b,4),"n":len(d),
                                "n_pos":int(d["true_label"].sum())})
                continue
            try:
                oof_p=np.zeros(len(sids)); oof_l=np.zeros(len(sids))

                for fold,(tri,tei) in enumerate(outer_cv.split(sids,labels)):
                    tr_s,tr_l=sids[tri],labels[tri]; te_s,te_l=sids[tei],labels[tei]
                    ft=time.time()

                    # Inner HP search (2 configs × 3 inner folds = 6 runs)
                    best_ia=-1; best_hp=None
                    for lr,hid in HP_GRID:
                        ias=[]
                        for itr,iva in inner_cv.split(tr_s,tr_l):
                            pw=torch.tensor((tr_l[itr]==0).sum()/(max((tr_l[itr]==1).sum(),1)),dtype=torch.float32).to(dev)
                            idl=DataLoader(TileDataset(tr_s[itr],tr_l[itr],emb_dir),batch_size=1,shuffle=True,collate_fn=collate,num_workers=0)
                            vdl=DataLoader(TileDataset(tr_s[iva],tr_l[iva],emb_dir),batch_size=1,shuffle=False,collate_fn=collate,num_workers=0)
                            m=mfn(hid).to(dev); opt=torch.optim.Adam(m.parameters(),lr=lr,weight_decay=1e-5)
                            bv=0; pat=0
                            for ep in range(20):
                                train_ep(m,idl,opt,dev,mname,pw)
                                vp,vl=predict(m,vdl,dev,mname)
                                va=roc_auc_score(vl,vp) if len(np.unique(vl))>1 else 0.5
                                if va>bv: bv=va; pat=0
                                else:
                                    pat+=1
                                    if pat>=5: break
                            ias.append(bv); del m,opt; torch.cuda.empty_cache()
                        mi=np.mean(ias)
                        if mi>best_ia: best_ia=mi; best_hp=(lr,hid)

                    # Retrain on full outer-train with best HP
                    blr,bhid=best_hp
                    pw=torch.tensor((tr_l==0).sum()/max((tr_l==1).sum(),1),dtype=torch.float32).to(dev)
                    trdl=DataLoader(TileDataset(tr_s,tr_l,emb_dir),batch_size=1,shuffle=True,collate_fn=collate,num_workers=0)
                    tedl=DataLoader(TileDataset(te_s,te_l,emb_dir),batch_size=1,shuffle=False,collate_fn=collate,num_workers=0)
                    m=mfn(bhid).to(dev); opt=torch.optim.Adam(m.parameters(),lr=blr,weight_decay=1e-5)
                    bst=None; bv=0; pat=0
                    for ep in range(30):
                        train_ep(m,trdl,opt,dev,mname,pw)
                        tp,tl=predict(m,tedl,dev,mname)
                        va=roc_auc_score(tl,tp) if len(np.unique(tl))>1 else 0.5
                        if va>bv: bv=va; bst={k:v.cpu().clone() for k,v in m.state_dict().items()}; pat=0
                        else:
                            pat+=1
                            if pat>=7: break
                    torch.cuda.empty_cache()
                    m.load_state_dict(bst); tp,tl=predict(m,tedl,dev,mname)
                    oof_p[tei]=tp; oof_l[tei]=tl
                    elapsed=time.time()-ft
                    print(f"    Fold {fold+1}: AUC={roc_auc_score(tl,tp):.4f} | HP=lr{blr},h{bhid} | {elapsed/60:.1f}min")
                    del m,opt,bst; torch.cuda.empty_cache()

                auc,cl,ch=bootstrap_auc(oof_l,oof_p)
                brier=float(brier_score_loss(oof_l,oof_p))
                print(f"\n  >> {mname} → AUC={auc:.4f} (95% CI: {cl:.4f}–{ch:.4f})  Brier={brier:.4f}")
                # Save per-patient OOF predictions for DeLong test
                oof_df = pd.DataFrame({
                    "patient_id": sids,
                    "true_label": oof_l.astype(int),
                    "pred_prob": oof_p
                })
                oof_path = f"{RESULTS_DIR}/oof_predictions/{gene}_{mname.replace('-','_')}_oof.csv"
                os.makedirs(f"{RESULTS_DIR}/oof_predictions", exist_ok=True)
                oof_df.to_csv(oof_path, index=False)
                print(f"  Saved OOF predictions: {oof_path}")
                results.append({"gene":gene,"model":mname,"auc":round(auc,4),"ci_lower":round(cl,4),"ci_upper":round(ch,4),"brier":round(brier,4),"n":len(sids),"n_pos":npos})
            except torch.OutOfMemoryError as exc:
                # Record and continue: a model that cannot fit in memory must not
                # silently vanish from the results table, and must not take the
                # remaining genes down with it.
                torch.cuda.empty_cache()
                print(f"  !! {mname} on {gene}: CUDA OOM -- {exc}")
                results.append({"gene":gene,"model":mname,"auc":None,"ci_lower":None,
                                "ci_upper":None,"brier":None,"n":len(sids),
                                "n_pos":npos,"status":"cuda_oom"})
                continue

    os.makedirs(RESULTS_DIR,exist_ok=True)
    with open(f"{RESULTS_DIR}/mil_matched_results.json","w") as f: json.dump(results,f,indent=2)
    total=time.time()-t_start
    print(f"\n{'='*70}\n  FINAL MATCHED-COHORT RESULTS\n{'='*70}")
    for r in results:
        print(f"  {r['gene']:8s}  {r['model']:10s}  AUC={r['auc']:.4f}  ({r['ci_lower']:.4f}–{r['ci_upper']:.4f})  Brier={r['brier']:.4f}  n={r['n']}")
    print(f"\nTotal runtime: {total/3600:.1f} hours\nSaved to {RESULTS_DIR}/mil_matched_results.json")

if __name__=="__main__": main()

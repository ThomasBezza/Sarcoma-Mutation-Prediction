#!/usr/bin/env python
"""Selection-corrected sklearn sweep: pick the configuration inside each fold.

train_models.py runs every (reduction, model) combination over the same outer
folds and reports the best pooled AUC. That maximum is taken over 165-180
candidates scored on the very predictions being reported, so it is optimistically
biased -- the winner is the top of a large draw, not an estimate of what the
chosen configuration would score on unseen patients.

Here the configuration is chosen inside each outer fold, using only the inner
validation folds of that fold's training split. The held-out patients of an
outer fold never influence which configuration is applied to them, so pooling
the outer-fold predictions gives an honest estimate of the whole
select-then-fit procedure.

The selected configuration may differ from fold to fold. That is expected and
is part of what is being estimated: the procedure is "choose by inner CV, then
fit", not any one fixed configuration.

Same protocol as the main sweep: outer 5-fold seed 42, inner 3-fold seed 123.
Works for any arm whose vectors are a flat directory of {patient_id}.npy, so
the LongNet and mean-pool arms run through identical code.
"""
import argparse
import importlib.util
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def load_train_models(path="scripts/train_models.py"):
    """Reuse the reducer factory, model zoo and loaders from the main sweep."""
    spec = importlib.util.spec_from_file_location("train_models", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--embeddings-dir", required=True)
    ap.add_argument("--labels-dir", default="data/labels")
    ap.add_argument("--results-dir", required=True)
    ap.add_argument("--arm", required=True, help="label for this arm, e.g. longnet_intact")
    ap.add_argument("--genes", default="TP53,PIK3CA,NTRK3")
    ap.add_argument("--inner-folds", type=int, default=3)
    args = ap.parse_args()

    tm = load_train_models()
    out_dir = Path(args.results_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    emb = tm.load_all_embeddings(Path(args.embeddings_dir))
    print(f"[{args.arm}] loaded {len(emb)} patients from {args.embeddings_dir}", flush=True)

    models_and_params = tm.get_models_and_params()
    reductions = tm.REDUCTION_CONFIGS
    print(f"[{args.arm}] {len(models_and_params)} models x {len(reductions)} reductions "
          f"= {len(models_and_params)*len(reductions)} candidates per fold", flush=True)

    outer_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    inner_cv = StratifiedKFold(n_splits=args.inner_folds, shuffle=True, random_state=123)

    summary, sel_rows, oof_rows = [], [], []
    t_start = time.time()

    for gene in [g.strip() for g in args.genes.split(",")]:
        data = tm.load_gene_data(gene, emb, Path(args.labels_dir))
        if data is None:
            print(f"[{args.arm}] {gene}: no data, skipping", flush=True)
            continue
        X, y, pids = data
        pids = np.asarray(pids)
        print(f"\n[{args.arm}] {gene}: n={len(y)} pos={int(y.sum())} "
              f"dim={X.shape[1]}", flush=True)

        oof_prob = np.full(len(y), np.nan)

        for fold, (tr, te) in enumerate(outer_cv.split(X, y), 1):
            ft = time.time()
            X_tr, X_te, y_tr, y_te = X[tr], X[te], y[tr], y[te]

            best = None  # (inner_score, reduction, model_name, test_prob)

            for red in reductions:
                method, dim = tm.parse_reduction_config(red)
                if dim >= len(y_tr):
                    continue  # cannot reduce to more components than training samples
                try:
                    reducer = tm.make_reducer(method, dim, len(X_tr), X_tr.shape[1])
                    Xtr_r = reducer.fit_transform(X_tr)
                    Xte_r = reducer.transform(X_te)
                except Exception as exc:
                    print(f"    fold {fold} [{red}] reducer failed: {exc!r}", flush=True)
                    continue

                for mname, (est, grid) in models_and_params.items():
                    try:
                        pipe = Pipeline([("scaler", StandardScaler()), ("clf", clone(est))])
                        if mname == "XGBoost":
                            from collections import Counter
                            c = Counter(y_tr)
                            pipe.set_params(
                                clf__scale_pos_weight=(c.get(0, 0) / c.get(1, 1)) if c.get(1, 0) else 1.0)

                        if grid:
                            gs = GridSearchCV(pipe, grid, cv=inner_cv, scoring="roc_auc",
                                              n_jobs=-1, refit=True)
                            gs.fit(Xtr_r, y_tr)
                            inner_score = float(gs.best_score_)
                            fitted = gs
                        else:
                            inner_score = float(np.mean(cross_val_score(
                                pipe, Xtr_r, y_tr, cv=inner_cv, scoring="roc_auc", n_jobs=-1)))
                            pipe.fit(Xtr_r, y_tr)
                            fitted = pipe

                        if np.isnan(inner_score):
                            continue
                        # Selection uses inner-validation score only. The outer-test
                        # predictions are computed here but never inspected until
                        # after the winner is fixed.
                        if best is None or inner_score > best[0]:
                            best = (inner_score, red, mname,
                                    fitted.predict_proba(Xte_r)[:, 1])
                    except Exception as exc:
                        print(f"    fold {fold} [{red}/{mname}] failed: {exc!r}", flush=True)

            assert best is not None, f"{gene} fold {fold}: no candidate succeeded"
            inner_score, red, mname, prob = best
            oof_prob[te] = prob
            sel_rows.append({"arm": args.arm, "gene": gene, "fold": fold,
                             "selected_reduction": red, "selected_model": mname,
                             "inner_auc": round(inner_score, 4),
                             "fold_test_auc": round(float(roc_auc_score(y_te, prob)), 4)
                             if len(np.unique(y_te)) > 1 else None,
                             "n_test": int(len(te))})
            print(f"    fold {fold}: selected {mname}/{red}  inner={inner_score:.4f}  "
                  f"({(time.time()-ft)/60:.1f} min)", flush=True)

        assert not np.isnan(oof_prob).any(), f"{gene}: unpredicted patients remain"

        auc = float(roc_auc_score(y, oof_prob))
        brier = float(brier_score_loss(y, oof_prob))
        summary.append({"arm": args.arm, "gene": gene, "n": int(len(y)),
                        "n_pos": int(y.sum()), "selection": "nested_inner_cv",
                        "pooled_auc": round(auc, 4), "pooled_brier": round(brier, 4)})
        oof_rows.append(pd.DataFrame({"arm": args.arm, "gene": gene,
                                      "patient_id": pids, "true_label": y,
                                      "pred_prob": oof_prob}))
        print(f"  >> {gene}: selection-corrected AUC={auc:.4f}  Brier={brier:.4f}", flush=True)

    pd.DataFrame(summary).to_csv(out_dir / f"{args.arm}_nested_selection_results.csv", index=False)
    pd.DataFrame(sel_rows).to_csv(out_dir / f"{args.arm}_selected_configs.csv", index=False)
    if oof_rows:
        pd.concat(oof_rows, ignore_index=True).to_csv(
            out_dir / f"{args.arm}_nested_selection_oof.csv", index=False)

    print("\n" + json.dumps(summary, indent=2), flush=True)
    print(f"total {(time.time()-t_start)/60:.1f} min", flush=True)
    print("NESTED_SELECTION_DONE", flush=True)


if __name__ == "__main__":
    main()

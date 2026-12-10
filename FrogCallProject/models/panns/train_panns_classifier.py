#!/usr/bin/env python3
import argparse
import copy
import itertools
import json
import os
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import average_precision_score, f1_score


# ----------------------------------------------------------------------------
# Budgets
# ----------------------------------------------------------------------------
def load_budgets(path):
    """Return {(budget_pct, seed): set(clip_id or recording_id)} and the key type.
    Accepts the team's combined file (seed, budget_percent, clip_id, ...) or a
    directory of per-run files whose names contain 'seed<S>' and '<B>pct'/'budget<B>'."""
    import re
    budgets, key = {}, None
    files = [path] if os.path.isfile(path) else sorted(
        os.path.join(path, f) for f in os.listdir(path) if f.endswith(".csv"))
    for f in files:
        df = pd.read_csv(f)
        k = "clip_id" if "clip_id" in df.columns else "recording_id"
        key = key or k
        if "seed" in df.columns and ("budget_percent" in df.columns or "budget_pct" in df.columns):
            bcol = "budget_percent" if "budget_percent" in df.columns else "budget_pct"
            for (b, s), g in df.groupby([bcol, "seed"]):
                budgets[(int(b), int(s))] = set(g[k].astype(str))
        else:
            name = os.path.basename(f)
            s = re.search(r"seed(\d+)", name)
            b = re.search(r"(?:budget)?(\d+)\s*pct|budget(\d+)", name)
            if not (s and b):
                print(f"[skip] cannot parse seed/budget from {name}")
                continue
            bb = int(b.group(1) or b.group(2))
            budgets[(bb, int(s.group(1)))] = set(df[k].astype(str))
    if not budgets:
        raise SystemExit(f"[error] no budgets found in {path}")
    return budgets, key


# ----------------------------------------------------------------------------
# Metrics
# ----------------------------------------------------------------------------
def per_species_ap(y, s):
    out = []
    for j in range(y.shape[1]):
        out.append(average_precision_score(y[:, j], s[:, j]) if 0 < y[:, j].sum() < len(y) else np.nan)
    return np.array(out)


def best_thresholds(y, s, grid=np.linspace(0.02, 0.98, 49)):
    th = np.full(y.shape[1], 0.5)
    for j in range(y.shape[1]):
        if y[:, j].sum() == 0:
            continue
        f1s = [f1_score(y[:, j], s[:, j] >= t, zero_division=0) for t in grid]
        th[j] = grid[int(np.argmax(f1s))]
    return th


# ----------------------------------------------------------------------------
# Training
# ----------------------------------------------------------------------------
def fit_linear(Xtr, Ytr, Xva, Yva, lr, wd, seed, device, max_epochs=300, patience=25, batch=256):
    torch.manual_seed(seed)
    np.random.seed(seed)
    d, c = Xtr.shape[1], Ytr.shape[1]
    model = nn.Linear(d, c).to(device)
    # pos_weight balances rare species (capped to avoid blow-up at tiny budgets)
    pos = Ytr.sum(0)
    pw = torch.tensor(np.clip((len(Ytr) - pos) / np.maximum(pos, 1), 1, 50), dtype=torch.float32, device=device)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pw)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)

    Xt = torch.tensor(Xtr, device=device); Yt = torch.tensor(Ytr, dtype=torch.float32, device=device)
    Xv = torch.tensor(Xva, device=device)
    g = torch.Generator(device="cpu").manual_seed(seed)
    best, best_score, best_ep, bad = None, -np.inf, 0, 0
    for ep in range(max_epochs):
        model.train()
        for idx in torch.randperm(len(Xt), generator=g).split(batch):
            opt.zero_grad()
            loss_fn(model(Xt[idx]), Yt[idx]).backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            sv = torch.sigmoid(model(Xv)).cpu().numpy()
        score = np.nanmean(per_species_ap(Yva, sv))
        if score > best_score + 1e-4:
            best, best_score, best_ep, bad = copy.deepcopy(model.state_dict()), score, ep + 1, 0
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best)
    return model, best_score, best_ep


def predict(model, X, device):
    model.eval()
    with torch.no_grad():
        return torch.sigmoid(model(torch.tensor(X, device=device))).cpu().numpy()


# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--features", required=True, help="cnn10_features.npz from extract_cnn10_features.py")
    ap.add_argument("--budget-file", required=True, help="budget_audio_files.csv or a folder of budget csvs")
    ap.add_argument("--out", required=True)
    ap.add_argument("--embedding", default="emb_fc1", choices=["emb_fc1", "emb_pool"])
    ap.add_argument("--budgets", type=int, nargs="*", default=None, help="e.g. 10 25 100 (default: all found)")
    ap.add_argument("--seeds", type=int, nargs="*", default=None, help="default: all found")
    ap.add_argument("--lrs", type=float, nargs="+", default=[1e-3, 1e-2])
    ap.add_argument("--wds", type=float, nargs="+", default=[0.0, 1e-4, 1e-2])
    ap.add_argument("--max-epochs", type=int, default=300)
    ap.add_argument("--patience", type=int, default=25)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    d = np.load(args.features, allow_pickle=False)
    X_all = d[args.embedding].astype(np.float32)
    Y_all = d["labels"].astype(np.float32)
    species = [str(s) for s in d["species"]]
    label_cols = [str(s) for s in d["label_cols"]]
    clip_id, rec_id, split = d["clip_id"].astype(str), d["recording_id"].astype(str), d["split"].astype(str)
    ok = d["load_ok"] if "load_ok" in d.files else np.ones(len(clip_id), bool)
    assert Y_all.shape[1] == len(species), f"labels have {Y_all.shape[1]} cols, species.json {len(species)}"
    print(f"[info] {len(clip_id)} clips, {args.embedding} dim={X_all.shape[1]}, "
          f"{len(species)} outputs: {species}  device={device}")
    if (~ok).any():
        print(f"[warn] dropping {(~ok).sum()} clips whose audio failed to load")

    va = (split == "val") & ok
    te = (split == "test") & ok
    budgets, key = load_budgets(args.budget_file)
    ids_for_key = clip_id if key == "clip_id" else rec_id
    runs = sorted(k for k in budgets
                  if (args.budgets is None or k[0] in args.budgets) and (args.seeds is None or k[1] in args.seeds))
    print(f"[info] runs (budget%, seed): {runs}")

    os.makedirs(args.out, exist_ok=True)
    summary = []
    for b, s in runs:
        run_dir = os.path.join(args.out, f"{b}pct_seed{s}")
        os.makedirs(run_dir, exist_ok=True)
        tr = np.isin(ids_for_key, list(budgets[(b, s)])) & (split == "train") & ok
        n_listed = len(budgets[(b, s)])
        found = len(set(ids_for_key[tr]))
        if found < n_listed:
            print(f"[warn] {b}% seed{s}: {n_listed - found} listed {key}s not found in features")
        Xtr, Ytr = X_all[tr], Y_all[tr]

        # standardize with train-subset statistics only
        mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
        norm = lambda X: (X - mu) / sd
        Xtr_n, Xva_n, Xte_n = norm(Xtr), norm(X_all[va]), norm(X_all[te])

        # ---- model selection on validation ----
        t0 = time.time()
        grid = []
        for lr, wd in itertools.product(args.lrs, args.wds):
            m, score, ep = fit_linear(Xtr_n, Ytr, Xva_n, Y_all[va], lr, wd, s, device,
                                      args.max_epochs, args.patience)
            grid.append(dict(lr=lr, weight_decay=wd, val_macro_ap=score, best_epoch=ep, model=m))
        t_search = time.time() - t0
        best = max(grid, key=lambda g: g["val_macro_ap"])
        model = best["model"]

        # ---- thresholds on validation, then score val + test ----
        t0 = time.time()
        s_va, s_te = predict(model, Xva_n, device), predict(model, Xte_n, device)
        t_infer = time.time() - t0
        th = best_thresholds(Y_all[va], s_va)

        def metrics(y, sc):
            ap_ = per_species_ap(y, sc)
            f1 = np.array([f1_score(y[:, j], sc[:, j] >= th[j], zero_division=0) for j in range(len(species))])
            return dict(macro_ap=float(np.nanmean(ap_)), macro_f1=float(f1.mean()),
                        per_species={sp: dict(ap=None if np.isnan(a) else float(a), f1=float(f),
                                              threshold=float(t), n_pos=int(y[:, j].sum()))
                                     for j, (sp, a, f, t) in enumerate(zip(species, ap_, f1, th))})
        m_va, m_te = metrics(Y_all[va], s_va), metrics(Y_all[te], s_te)

        # ---- save ----
        torch.save(dict(state_dict=model.state_dict(), in_dim=X_all.shape[1], species=species,
                        label_cols=label_cols, embedding=args.embedding, feat_mean=mu, feat_std=sd,
                        thresholds=th, lr=best["lr"], weight_decay=best["weight_decay"],
                        best_epoch=best["best_epoch"], budget_pct=b, seed=s),
                   os.path.join(run_dir, "classifier.pt"))
        rows = []
        for mask, sc in [(va, s_va), (te, s_te)]:
            df = pd.DataFrame({"clip_id": clip_id[mask], "recording_id": rec_id[mask], "split": split[mask]})
            for j, sp in enumerate(species):
                df[f"label_{sp}"] = Y_all[mask][:, j].astype(int)
                df[f"score_{sp}"] = sc[:, j]
                df[f"pred_{sp}"] = (sc[:, j] >= th[j]).astype(int)
            rows.append(df)
        pd.concat(rows).to_csv(os.path.join(run_dir, "predictions.csv"), index=False)
        json.dump(dict(val=m_va, test=m_te,
                       grid=[{k: v for k, v in g.items() if k != "model"} for g in grid]),
                  open(os.path.join(run_dir, "metrics.json"), "w"), indent=2)
        json.dump(dict(grid_search_train_s=round(t_search, 3), n_configs=len(grid),
                       inference_val_test_s=round(t_infer, 4), n_train_clips=int(tr.sum()),
                       device=device), open(os.path.join(run_dir, "runtime.json"), "w"), indent=2)

        summary.append(dict(budget_pct=b, seed=s, n_train_clips=int(tr.sum()),
                            n_train_recordings=len(set(rec_id[tr])), lr=best["lr"],
                            weight_decay=best["weight_decay"], best_epoch=best["best_epoch"],
                            val_macro_ap=m_va["macro_ap"], val_macro_f1=m_va["macro_f1"],
                            test_macro_ap=m_te["macro_ap"], test_macro_f1=m_te["macro_f1"],
                            train_time_s=round(t_search, 2)))
        print(f"[run] {b:3d}% seed{s}: n_train={tr.sum():6d}  lr={best['lr']} wd={best['weight_decay']}  "
              f"val mAP={m_va['macro_ap']:.3f}  test mAP={m_te['macro_ap']:.3f}  "
              f"test F1={m_te['macro_f1']:.3f}  ({t_search:.1f}s)")

    sm = pd.DataFrame(summary)
    sm.to_csv(os.path.join(args.out, "summary.csv"), index=False)
    agg = sm.groupby("budget_pct")[["test_macro_ap", "test_macro_f1"]].agg(["mean", "std"]).round(3)
    agg.to_csv(os.path.join(args.out, "summary_by_budget.csv"))
    print("\n[summary] test metrics, mean ± std over seeds\n" + agg.to_string())


if __name__ == "__main__":
    main()

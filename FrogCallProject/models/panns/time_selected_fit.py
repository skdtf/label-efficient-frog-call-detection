#!/usr/bin/env python3
"""
Post-hoc timing of the PANNs linear-head fit and inference (source of the
poster's "5 s" fit time and of train_seconds / *_inference_seconds in
results/shared_evaluation/p5_eval_v1_panns_final/panns/*/results.csv).

For each saved run (classifier.pt from train_panns_classifier.py) this
re-trains the SELECTED configuration only (same lr, weight decay, seed and
best_epoch; same standardization, pos_weight and AdamW settings as
train_panns_classifier.py) on the cached CNN10 embeddings, without the
per-epoch validation passes, and times it. It also times inference of the
saved head on the val and test embeddings. Saved models and predictions are
not changed; test labels are not used.

The original numbers were measured on 2026-11-30 on a Tesla T4 (Colab), as the
second pass after a warm-up pass. Timings vary by roughly a second between
sessions.

Usage (Colab, GPU runtime):
  !python time_selected_fit.py \
      --runs     /content/drive/MyDrive/cs_682_final_project/FrogCallProject/results/panns_runs \
      --features /content/drive/MyDrive/cs_682_final_project/FrogCallProject/features/features_cnn10/cnn10_features.npz \
      --budget-file /content/drive/MyDrive/cs_682_final_project/FrogCallProject/data/budget_audio_files.csv \
      --out panns_timing.csv
"""
import argparse
import glob
import os
import re
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn


def sync(dev):
    if dev == "cuda":
        torch.cuda.synchronize()


def time_fit(ck, X, Y, seed, dev, batch=256):
    """Re-train the selected config for best_epoch epochs; return seconds."""
    sync(dev)
    t0 = time.perf_counter()
    mu, sd = X.mean(0), X.std(0) + 1e-6
    Xt = torch.tensor((X - mu) / sd, device=dev)
    Yt = torch.tensor(Y, device=dev)
    torch.manual_seed(seed)
    model = nn.Linear(X.shape[1], Y.shape[1]).to(dev)
    pos = Y.sum(0)
    pw = torch.tensor(np.clip((len(Y) - pos) / np.maximum(pos, 1), 1, 50),
                      dtype=torch.float32, device=dev)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pw)
    opt = torch.optim.AdamW(model.parameters(), lr=ck["lr"], weight_decay=ck["weight_decay"])
    g = torch.Generator().manual_seed(seed)
    for _ in range(int(ck["best_epoch"])):
        model.train()
        for idx in torch.randperm(len(Xt), generator=g).split(batch):
            opt.zero_grad()
            loss_fn(model(Xt[idx]), Yt[idx]).backward()
            opt.step()
    sync(dev)
    return time.perf_counter() - t0


def time_inference(ck, X, dev, repeats=20, warmup=3):
    """Median seconds to score X with the saved head (incl. host->device copy)."""
    head = nn.Linear(ck["in_dim"], len(ck["species"])).to(dev)
    head.load_state_dict(ck["state_dict"])
    head.eval()
    mu = torch.tensor(np.asarray(ck["feat_mean"]), device=dev)
    sd = torch.tensor(np.asarray(ck["feat_std"]), device=dev)
    ts = []
    for _ in range(warmup + repeats):
        sync(dev)
        t0 = time.perf_counter()
        with torch.no_grad():
            x = torch.tensor(X, device=dev)
            torch.sigmoid(head((x - mu) / sd)).cpu()
        sync(dev)
        ts.append(time.perf_counter() - t0)
    return float(np.median(ts[warmup:]))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", required=True, help="folder with <B>pct_seed<S>/classifier.pt")
    ap.add_argument("--features", required=True, help="cnn10_features.npz")
    ap.add_argument("--budget-file", required=True, help="budget_audio_files.csv (seed, budget_percent, clip_id)")
    ap.add_argument("--out", default="panns_timing.csv")
    ap.add_argument("--warmup-passes", type=int, default=1,
                    help="full timing passes to discard before the reported one (GPU warm-up)")
    args = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    device_name = torch.cuda.get_device_name(0) if dev == "cuda" else "cpu"
    print(f"[info] device: {device_name}")

    d = np.load(args.features)
    clip_id = d["clip_id"].astype(str)
    split = d["split"].astype(str)
    ok = d["load_ok"] if "load_ok" in d.files else np.ones(len(clip_id), bool)
    Y_all = d["labels"].astype(np.float32)
    bud = pd.read_csv(args.budget_file)
    bcol = "budget_percent" if "budget_percent" in bud.columns else "budget_pct"

    runs = []
    for p in sorted(glob.glob(os.path.join(args.runs, "*pct_seed*", "classifier.pt"))):
        m = re.search(r"(\d+)pct_seed(\d+)", p)
        runs.append((int(m.group(1)), int(m.group(2)), p))
    if not runs:
        raise SystemExit(f"[error] no classifier.pt under {args.runs}")

    def one_pass(report):
        rows = []
        for b, s, path in runs:
            ck = torch.load(path, weights_only=False, map_location=dev)
            ids = set(bud[(bud.seed == s) & (bud[bcol] == b)].clip_id.astype(str))
            tr = np.isin(clip_id, list(ids)) & (split == "train") & ok
            X_all = d[ck["embedding"]].astype(np.float32)
            fit_s = time_fit(ck, X_all[tr], Y_all[tr], s, dev)
            val_s = time_inference(ck, X_all[(split == "val") & ok], dev)
            test_s = time_inference(ck, X_all[(split == "test") & ok], dev)
            rows.append(dict(budget_pct=b, seed=s, n_train_clips=int(tr.sum()),
                             lr=ck["lr"], weight_decay=ck["weight_decay"], best_epoch=int(ck["best_epoch"]),
                             train_seconds=round(fit_s, 3),
                             validation_inference_seconds=val_s, test_inference_seconds=test_s,
                             device=device_name))
            if report:
                print(f"{b:3d}% seed{s}: {tr.sum()} clips, {ck['best_epoch']} epochs, "
                      f"train {fit_s:.2f}s, val inf {val_s:.4f}s, test inf {test_s:.4f}s")
        return rows

    for i in range(args.warmup_passes):
        print(f"[info] warm-up pass {i + 1} (discarded)")
        one_pass(report=False)
    print("[info] reported pass")
    df = pd.DataFrame(one_pass(report=True)).sort_values(["budget_pct", "seed"])
    df.to_csv(args.out, index=False)
    full = df[df.budget_pct == 100].train_seconds
    if len(full):
        print(f"\nfull-budget fit: mean {full.mean():.2f}s over {len(full)} seeds")
    print(f"[done] wrote {args.out}")


if __name__ == "__main__":
    main()

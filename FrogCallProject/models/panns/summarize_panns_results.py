#!/usr/bin/env python3
"""
Usage (Colab):
  !python summarize_panns_results.py --runs "{OUT}/panns_runs" --split val
"""
import argparse
import glob
import json
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# validated palette (dataviz reference instance, light surface)
SURFACE, INK, INK2, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e8e7e3"
C_AP, C_F1 = "#2a78d6", "#eb6834"
SEQ = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]


def load_runs(runs_dir, split):
    rows_overall, rows_sp, rows_rt = [], [], []
    for d in sorted(glob.glob(os.path.join(runs_dir, "*pct_seed*"))):
        m = re.search(r"(\d+)pct_seed(\d+)", os.path.basename(d))
        if not m or not os.path.exists(os.path.join(d, "metrics.json")):
            continue
        b, s = int(m.group(1)), int(m.group(2))
        met = json.load(open(os.path.join(d, "metrics.json")))
        rt = json.load(open(os.path.join(d, "runtime.json"))) if os.path.exists(os.path.join(d, "runtime.json")) else {}
        row = dict(budget_pct=b, seed=s, macro_ap=met[split]["macro_ap"], macro_f1=met[split]["macro_f1"])
        if split == "test":
            row["ref_val_macro_ap"] = met["val"]["macro_ap"]
        rows_overall.append(row)
        for sp, v in met[split]["per_species"].items():
            r = dict(budget_pct=b, seed=s, species=sp, ap=v["ap"], f1=v["f1"],
                     threshold=v["threshold"], n_pos=v["n_pos"])
            if split == "test":
                r["ref_val_ap"] = met["val"]["per_species"][sp]["ap"]
            rows_sp.append(r)
        rows_rt.append(dict(budget_pct=b, seed=s, n_train_clips=rt.get("n_train_clips"),
                            train_grid_s=rt.get("grid_search_train_s"), n_configs=rt.get("n_configs"),
                            inference_s=rt.get("inference_val_test_s"), device=rt.get("device")))
    if not rows_overall:
        raise SystemExit(f"[error] no runs found under {runs_dir}")
    return pd.DataFrame(rows_overall), pd.DataFrame(rows_sp), pd.DataFrame(rows_rt)


def style_axes(ax):
    ax.set_facecolor(SURFACE)
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)
    for side in ["left", "bottom"]:
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=INK2, labelsize=10)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def plot_learning_curve(ov, path, split):
    g = ov.groupby("budget_pct")[["macro_ap", "macro_f1"]].agg(["mean", "std"])
    budgets = g.index.to_numpy()
    x = np.arange(len(budgets))  # evenly spaced, labelled with the real %
    n_seeds = ov.groupby("budget_pct").seed.nunique().min()

    fig, ax = plt.subplots(figsize=(6.4, 4.4), facecolor=SURFACE)
    style_axes(ax)
    ends = {}
    for col, color, name in [("macro_ap", C_AP, "Macro AP"), ("macro_f1", C_F1, "Macro F1")]:
        mu, sd = g[(col, "mean")].to_numpy(), g[(col, "std")].fillna(0).to_numpy()
        ax.errorbar(x, mu, yerr=sd, color=color, linewidth=2, marker="o", markersize=8,
                    markeredgecolor=SURFACE, markeredgewidth=2, capsize=4, elinewidth=1.5, label=name)
        ends[name] = mu[-1]
    # direct labels at the line ends, nudged apart if they would collide
    (n1, y1), (n2, y2) = sorted(ends.items(), key=lambda kv: kv[1])
    if abs(y2 - y1) < 0.05:
        mid = (y1 + y2) / 2; y1, y2 = mid - 0.025, mid + 0.025
    for n_, y_ in [(n1, y1), (n2, y2)]:
        ax.annotate(f"{n_} {ends[n_]:.2f}", (x[-1] + 0.12, y_), va="center", color=INK, fontsize=10,
                    annotation_clip=False)
    ax.set_xticks(x, [f"{b}%" for b in budgets])
    ax.set_xlim(-0.3, len(x) - 0.4)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Training budget (share of training recordings)", color=INK2)
    Split = split.capitalize() if split == "test" else "Validation"
    ax.set_ylabel(f"{Split} score", color=INK2)
    fig.suptitle(f"PANNs CNN10 + linear probe: {Split.lower()} performance vs. budget", x=0.02, ha="left",
                 color=INK, fontsize=11)
    note = "; F1 uses thresholds tuned on this set (optimistic)" if split == "val" else " (provisional)"
    ax.set_title(f"mean ± std over {n_seeds} seeds (error bars){note}", color=INK2, fontsize=9, loc="left")
    ax.legend(frameon=False, loc="lower center", labelcolor=INK2, ncol=2)
    fig.tight_layout(rect=(0, 0, 0.86, 1))
    fig.savefig(path, dpi=200, facecolor=SURFACE)
    plt.close(fig)


def plot_heatmap(sp, path, split):
    g = sp.groupby(["species", "budget_pct"])["ap"].agg(["mean", "std"]).reset_index()
    species = list(dict.fromkeys(sp.species))  # keep species.json order
    budgets = sorted(sp.budget_pct.unique())
    M = g.pivot(index="species", columns="budget_pct", values="mean").loc[species, budgets]
    S = g.pivot(index="species", columns="budget_pct", values="std").loc[species, budgets]

    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("seq_blue", SEQ)
    fig, ax = plt.subplots(figsize=(1.6 * len(budgets) + 2.6, 0.5 * len(species) + 1.6), facecolor=SURFACE)
    im = ax.imshow(M.to_numpy(dtype=float), cmap=cmap, vmin=0, vmax=1, aspect="auto")
    for i in range(len(species)):
        for j in range(len(budgets)):
            v, s_ = M.iat[i, j], S.iat[i, j]
            if np.isnan(v):
                txt, col = "n/a", INK2
            else:
                txt = f"{v:.2f} ± {0 if np.isnan(s_) else s_:.2f}"
                col = "#ffffff" if v >= 0.55 else INK
            ax.text(j, i, txt, ha="center", va="center", fontsize=9, color=col)
    ax.set_xticks(range(len(budgets)), [f"{b}%" for b in budgets])
    ax.set_yticks(range(len(species)), species)
    ax.tick_params(colors=INK2, length=0)
    for sp_ in ax.spines.values():
        sp_.set_visible(False)
    # 2px surface gap between cells
    ax.set_xticks(np.arange(-.5, len(budgets)), minor=True)
    ax.set_yticks(np.arange(-.5, len(species)), minor=True)
    ax.grid(which="minor", color=SURFACE, linewidth=2)
    ax.tick_params(which="minor", length=0)
    ax.set_xlabel("Training budget", color=INK2)
    Split = "Test" if split == "test" else "Validation"
    ax.set_title(f"{Split} AP per species (mean ± std over seeds)", color=INK, fontsize=11, loc="left")
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    cb.outline.set_visible(False)
    cb.ax.tick_params(colors=INK2, labelsize=8)
    cb.set_label("AP", color=INK2)
    fig.tight_layout()
    fig.savefig(path, dpi=200, facecolor=SURFACE)
    plt.close(fig)


def pm(mu, sd):
    return f"{mu:.3f} ± {0 if np.isnan(sd) else sd:.3f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True, help="panns_runs folder")
    ap.add_argument("--split", choices=["val", "test"], default="test")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    split = args.split
    out = args.out or os.path.join(args.runs, "summary_report" if split == "test" else "summary_report_val")
    os.makedirs(out, exist_ok=True)

    ov, sp, rt = load_runs(args.runs, split)

    # overall
    aggs = dict(n_seeds=("seed", "nunique"),
                ap_mean=("macro_ap", "mean"), ap_std=("macro_ap", "std"),
                f1_mean=("macro_f1", "mean"), f1_std=("macro_f1", "std"))
    if split == "test":
        aggs.update(ref_val_ap_mean=("ref_val_macro_ap", "mean"), ref_val_ap_std=("ref_val_macro_ap", "std"))
    agg = ov.groupby("budget_pct").agg(**aggs).round(4)
    agg.insert(0, "split", split)
    agg.to_csv(os.path.join(out, "overall_by_budget.csv"))

    # per species
    aggs = dict(ap_mean=("ap", "mean"), ap_std=("ap", "std"), f1_mean=("f1", "mean"), f1_std=("f1", "std"),
                n_pos=("n_pos", "first"))
    if split == "test":
        aggs["ref_val_ap_mean"] = ("ref_val_ap", "mean")
    sps = sp.groupby(["budget_pct", "species"], sort=False).agg(**aggs).round(4).reset_index()
    sps.insert(0, "split", split)
    sps.to_csv(os.path.join(out, "per_species.csv"), index=False)
    species = list(dict.fromkeys(sp.species))
    wide = sps.assign(cell=[pm(m, s) for m, s in zip(sps.ap_mean, sps.ap_std)]) \
              .pivot(index="species", columns="budget_pct", values="cell").loc[species]
    wide.columns = [f"AP @ {c}%" for c in wide.columns]
    wide[f"{split} positives"] = sps.groupby("species")["n_pos"].first().loc[species]
    wide.to_csv(os.path.join(out, "per_species_ap_table.csv"))

    # runtime
    rtg = rt.groupby("budget_pct").agg(n_train_clips=("n_train_clips", "mean"),
                                       train_grid_s=("train_grid_s", "mean"),
                                       n_configs=("n_configs", "first"),
                                       inference_s=("inference_s", "mean")).round(3)
    rtg["train_per_config_s"] = (rtg.train_grid_s / rtg.n_configs).round(3)
    rtg.to_csv(os.path.join(out, "runtime_by_budget.csv"))

    plot_learning_curve(ov, os.path.join(out, "learning_curve.png"), split)
    plot_heatmap(sp, os.path.join(out, "per_species_heatmap.png"), split)

    # console report
    pd.set_option("display.width", 200)
    print(f"== Overall ({split}, mean ± std over seeds) ==")
    tbl = {"n_seeds": agg.n_seeds,
           "macro AP": [pm(m, s) for m, s in zip(agg.ap_mean, agg.ap_std)],
           "macro F1": [pm(m, s) for m, s in zip(agg.f1_mean, agg.f1_std)]}
    if split == "test":
        tbl["val AP (ref)"] = [pm(m, s) for m, s in zip(agg.ref_val_ap_mean, agg.ref_val_ap_std)]
    print(pd.DataFrame(tbl).to_string())
    if split == "val":
        print("note: val F1 uses thresholds chosen on val itself, so it is optimistic.")
    print(f"\n== {split} AP per species ==")
    print(wide.to_string())
    lo = sps[sps.budget_pct == sps.budget_pct.min()].sort_values("ap_mean")
    print(f"\nWeakest species at {lo.budget_pct.iloc[0]}%: "
          + ", ".join(f"{r.species} ({r.ap_mean:.2f})" for r in lo.head(3).itertuples()))
    print("\n== Runtime (mean seconds per run) ==")
    print(rtg.to_string())
    print(f"\n[done] report in {os.path.abspath(out)}")


if __name__ == "__main__":
    main()
"""Render the held-out macro AP figure from the verified test table."""
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import NullLocator
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
STYLES = {
    "perch": ("Perch 2.0", "#007565", "o"),
    "cnn": ("Scratch CNN", "#355EB0", "s"),
    "panns": ("PANNs CNN10", "#B35517", "^"),
    "mfcc": ("MFCC + LR", "#915377", "D"),
}
INK = "#102D36"
MUTED = "#465F69"


def main():
    runs = pd.read_csv(HERE / "test_runs.csv")
    means = runs.groupby(["model", "training_recordings"]).macro_ap.agg(["mean", "std"])
    fig = plt.figure(figsize=(12, 6.15), facecolor="white")
    ax = fig.add_axes([.085, .216, .86, .56])
    fig.text(.044, .915, "Test macro AP by training budget", fontsize=21, color=INK, weight="bold")
    fig.text(.045, .855, "Means and ±1 sample SD across seeds 42, 123 and 2026", fontsize=12, color=MUTED)
    ax.set_xscale("log")
    ax.set_xlim(78, 1100)
    ax.set_ylim(.50, .97)
    ax.set_xticks([91, 228, 912], ["91", "228", "912"])
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_yticks(np.arange(.5, .96, .1))
    ax.tick_params(axis="both", labelsize=12, colors=INK, length=0, pad=9)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#D8E2E3", lw=.9)
    ax.spines[["top", "left", "right"]].set_visible(False)
    ax.spines["bottom"].set_color("#B6C5C8")
    ax.set_xlabel("Training recordings  (log scale)", color=INK, size=12, labelpad=9)
    legend = []
    for model, (name, color, marker) in STYLES.items():
        values = means.loc[model]
        ax.errorbar(values.index, values["mean"], yerr=values["std"], color=color,
                    marker=marker, markersize=7, lw=2.6, capsize=5, elinewidth=1.5,
                    capthick=1.5, zorder=3)
        legend.append(Line2D([], [], marker=marker, color=color, label=name, lw=2.5, ms=7))
    fig.legend(handles=legend, loc="upper right", bbox_to_anchor=(.97, .974), ncol=2,
               frameon=False, fontsize=11.5, labelcolor=INK, columnspacing=1.3)
    for model, n, align, offset in [("perch", 91, "left", (3, 17)), ("cnn", 912, "right", (-48, -4))]:
        name, color, marker = STYLES[model]
        value = means.loc[(model, n), "mean"]
        ax.scatter(n, value, s=240, facecolor="none", edgecolor=color, lw=1.4, zorder=4)
        ax.annotate(f"{name}   {value:.3f}", (n, value), xytext=offset, textcoords="offset points",
                    ha=align, va="bottom", weight="bold", color=color, size=12,
                    bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=.93))
    fig.text(.5, .035, "Each run also used 162 validation recordings. All 36 runs share the same 17,095 test clips.",
             ha="center", fontsize=11.5, color=MUTED)
    fig.savefig(HERE / "learning_curve.png", dpi=220)
    plt.close(fig)


if __name__ == "__main__":
    main()

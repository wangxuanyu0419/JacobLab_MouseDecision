"""Fig. 4 panels d/h/l/p/t/x: loading-distribution histograms with the
top-25 dominant units of each SC overlaid as coloured dots and the top-25
cutoff drawn as dashed threshold lines.

For the SC being plotted, the histogram shows the loading of every dSCA unit
of the region (50 bins, data range). The three top-25 sets (one per SC,
computed in `top25_loadings.py`) are overlaid as dots at their loading value
ON THE PLOTTED SC's axis (so the same 25 units appear at a different x
position in each of the three histograms of a region). The dashed lines mark
mean(loading) +/- the 25th-largest |loading - mean| of the plotted SC (the
top-25 cutoff, also reported in SD units as on-panel text).
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

N_BINS = 50
CREG = {0: "b", 1: "r", 2: "g"}  # dominant-set colour code: SC1 blue, SC2 red, SC3 green


def histogram_data(loadings_df, sc):
    """Bin edges/counts of the full loading distribution of this SC (as plotted)."""
    k = int(sc[2:])
    Vi = loadings_df[f"V_SC{k}"].values
    counts, edges = np.histogram(Vi, bins=N_BINS)
    return edges[:-1], edges[1:], counts


def cutoff_stats(loadings_df, sc):
    """Mean, SD, and top-25 cutoff (= dashed-line positions) of the plotted SC."""
    k = int(sc[2:])
    Vi = loadings_df[f"V_SC{k}"].values
    mean, sd = Vi.mean(), Vi.std()
    cutoff_abs_dev = np.sort(np.abs(Vi - mean))[::-1][24]  # 25th-largest |V - mean|
    return dict(loading_mean=mean, loading_sd=sd, cutoff_abs_dev=cutoff_abs_dev, cutoff_SD=cutoff_abs_dev / sd)


def dominant_unit_overlay(loadings_df, plotted_sc):
    """Rows (dominant_in_SC, unit_idx, loading_on_plotted_SC) for the dots overlaid
    on the histogram of `plotted_sc`: the three top-25 sets (membership fixed per
    region), each evaluated at its loading on the SC actually being plotted."""
    rows = []
    for j in (1, 2, 3):
        idx = np.where(loadings_df[f"top25_SC{j}"].values)[0]
        assert len(idx) == 25
        loading_on_plotted = loadings_df[f"V_{plotted_sc}"].values[idx]
        for unit_idx, loading in zip(loadings_df["unit_idx"].values[idx], loading_on_plotted):
            rows.append((f"SC{j}", int(unit_idx), float(loading)))
    return rows


def hist_panel(ax, loadings_df, reg, sc, legend=True):
    """Replica of the original loading plot: black = all dSCA units of the
    region, dots = top-25 dominant units of SC1 (blue), SC2 (red), SC3
    (green) at their loading on the plotted SC, dashed lines = mean +/-
    top-25 cutoff of the plotted SC (cutoff in SD annotated)."""
    k = int(sc[2:])
    Vi = loadings_df[f"V_SC{k}"].values
    stats = cutoff_stats(loadings_df, sc)
    ax.hist(Vi, bins=N_BINS, facecolor="black", edgecolor="black", align="left")
    ax.axvline(stats["loading_mean"] - stats["cutoff_abs_dev"], color="black", linestyle="--", linewidth=1.5)
    ax.axvline(stats["loading_mean"] + stats["cutoff_abs_dev"], color="black", linestyle="--", linewidth=1.5)
    yl = ax.get_ylim()
    for j in range(3):
        idx = np.where(loadings_df[f"top25_SC{j + 1}"].values)[0]
        ax.scatter(Vi[idx], yl[1] * (0.6 - 0.1 * j) * np.ones(len(idx)), color=CREG[j],
                   label=f"$n_{{SC{j + 1}}}$={len(idx)}, top-25")
    ax.set_xlim([-8, 8]); ax.set_xlabel("Loading"); ax.set_ylabel("Count")
    if legend:
        ax.legend(fontsize=8, markerscale=0.7, handlelength=1, borderpad=0.3, labelspacing=0.3, handletextpad=0.6,
                   loc="upper right", frameon=False)
    ax.set_title(f"{reg} {sc}")
    ax.text(0.03, 0.97, f"cutoff $\\pm${stats['cutoff_SD']:.2f} SD", transform=ax.transAxes, ha="left", va="top", fontsize=8)
    return stats["cutoff_SD"]

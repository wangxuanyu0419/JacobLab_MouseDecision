"""Fig. S6: cross-epoch generalization accuracy (GA) of the top-25 dominant-SC
subpopulations and a size-matched non-dominant ("other") group, in PL and MD,
with training-label-shuffle null bars and significance stars.

Plot only (no decoding, no new tests): every value is read back from stored
results of `ga_null_permutation.py` (SC1-3) and `ns_matched_subsampling.py`
("other"). Plot style: mean +/- SEM over 100 resamples as a filled circle
(SC1-3) or mean +/- SD over 100 random 25-unit subsets ("other"); gray
vertical bar = 2.5-97.5 percentile of the matching 1000-permutation null;
PL red / MD navy; dashed line at chance (0.5).
"""
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.transforms import blended_transform_factory
from scipy.stats import sem

warnings.filterwarnings("ignore")
HERE = Path(__file__).resolve().parent
RES = HERE / "results"
TOPN_RES = Path.home() / "Documents/xuanyu_mousedecision/Code/xuanyu/Rebuttal_ComBio/R2_7b_SCThresholds/topN/results"
NS_RES = Path.home() / "Documents/xuanyu_mousedecision/Code/xuanyu/Rebuttal_ComBio/R2_7b_SCThresholds/topN/ns_matchedN/results"
CACHE = Path("/mnt/storage/xuanyu/rebuttal_cache/topN")
mpl.rcParams["pdf.fonttype"] = 42
mpl.rcParams["ps.fonttype"] = 42
mpl.rcParams["svg.fonttype"] = "none"
mpl.rcParams["font.family"] = "sans-serif"
mpl.rcParams["font.sans-serif"] = ["Arial", "Arimo", "Liberation Sans", "DejaVu Sans"]

REGIONS, SCS = ["PL", "MD"], ["SC1", "SC2", "SC3", "ns"]
LABELS = {"SC1": "SC1", "SC2": "SC2", "SC3": "SC3", "ns": "other"}
COLORS = {"PL": "#ED1C24", "MD": "#2E3192"}
DASH = "#383839"
GAP = 4.8  # x offset of the MD group


def load_values():
    """Mean/error/null-interval values actually plotted, one row per
    (region, group); SC1-3 from the null-A permutation summary, "other" from
    the size-matched non-dominant subsampling."""
    S = pd.read_csv(TOPN_RES / "topN_nullA_summary_top25.csv").set_index(["region", "group"])
    perm = pd.read_csv(TOPN_RES / "topN_nullA_ga_permutations.csv")
    perm = perm[perm.definition == "top25"]
    ns_subsets = pd.read_csv(NS_RES / "nsMatchedN_subset_ga.csv")
    ns_subsets = ns_subsets[(ns_subsets.definition == "top25") & (ns_subsets.N == 25)]
    ns_summary = pd.read_csv(NS_RES / "nsMatchedN_summary.csv").set_index(["definition", "region"])
    ns_null = pd.read_csv(NS_RES / "nsMatchedN_null_ga.csv")
    ns_null = ns_null[(ns_null.definition == "top25") & (ns_null.N == 25)]

    rows = []
    for region in REGIONS:
        for g in SCS:
            if g == "ns":
                dm = ns_subsets[ns_subsets.region == region].sort_values("subset").ga.values
                assert dm.shape == (100,)
                summ = ns_summary.loc[("top25", region)]
                err = dm.std(ddof=1)
                nu = ns_null[ns_null.region == region].ga.values
                assert len(nu) == 1000
                lo, hi = np.percentile(nu, [2.5, 97.5])
                p_one_sided, stars = float(summ.p_mean_upper), summ.stars
                mean_ga, error_type = dm.mean(), "SD over 100 random 25-unit subsets"
            else:
                dm = np.load(CACHE / f"obs_top25_{region}_{g}.npy")
                assert dm.shape == (100,)
                t = S.loc[(region, g)]
                err = sem(dm)
                nu = perm[(perm.region == region) & (perm.group == g)].sort_values("perm").ga.values
                assert len(nu) == 1000
                lo, hi = np.percentile(nu, [2.5, 97.5])
                p_one_sided, stars = float(t.p_one_sided), t.stars
                mean_ga, error_type = dm.mean(), "SEM over 100 pseudo-trial resamples"
            rows.append(dict(region=region, group=LABELS[g], mean_GA=mean_ga, error=err, error_type=error_type,
                              null_lo=lo, null_hi=hi, null_n_perm=1000, p_one_sided=p_one_sided, stars=stars))
    return pd.DataFrame(rows)


def plot(values, out_prefix, with_null=True):
    fig, ax = plt.subplots(figsize=(3.2, 3.78))
    for ireg, region in enumerate(REGIONS):
        for i, g in enumerate(SCS):
            row = values[(values.region == region) & (values.group == LABELS[g])].iloc[0]
            x = i + ireg * GAP
            ax.errorbar(x, row.mean_GA, yerr=row.error, fmt="o", markersize=6.5, capsize=0,
                        elinewidth=2.5, capthick=2.5, color=COLORS[region], ecolor=COLORS[region])
            if with_null:
                ax.plot([x + 0.3, x + 0.3], [row.null_lo, row.null_hi], color="0.45", lw=4, solid_capstyle="butt", zorder=1)
    ax.axhline(y=0.5, linestyle="--", color=DASH, linewidth=1.5, zorder=0)
    ax.set_xticks([i + ireg * GAP for ireg in range(2) for i in range(len(SCS))])
    ax.set_xticklabels([LABELS[g] for _ in REGIONS for g in SCS], rotation=90, fontsize=11)
    lo = (values.mean_GA - values.error).min()
    hi = (values.mean_GA + values.error).max()
    if with_null:
        lo, hi = min(lo, values.null_lo.min()), max(hi, values.null_hi.max())
    ax.set_ylim(lo - 0.008, hi + 0.008)
    ax.set_yticks(np.round(np.arange(0.48, hi + 0.008, 0.02), 2))
    ax.set_yticklabels([f"{v:.2f}" for v in ax.get_yticks()], fontsize=11)
    ax.set_xlim(-0.8, GAP + 3.8)
    ax.set_ylabel("GA", fontsize=13)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_linewidth(1.6)
    ax.tick_params(axis="both", direction="out", length=5, width=1.5, colors="k")
    tr = blended_transform_factory(ax.transData, ax.transAxes)
    for ireg, region in enumerate(REGIONS):
        ax.text(ireg * GAP + 1.5, 1.02, region, transform=tr, ha="center", va="bottom", fontsize=13)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(RES / f"{out_prefix}.{ext}", format=ext, bbox_inches="tight", dpi=300)
    return fig


if __name__ == "__main__":
    RES.mkdir(exist_ok=True)
    V = load_values()
    V.to_csv(RES / "FigS6_values.csv", index=False)
    plot(V, "FigS6_original_format_null", with_null=True)

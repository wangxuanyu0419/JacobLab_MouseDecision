import numpy as np
from matplotlib import pyplot as plt
from pathlib import Path
import nixio
from plotutils.core import set_size, savefig
import pandas as pd
import ptitprince as pt
from scipy.stats import (
    wilcoxon,
    shapiro,
    bartlett,
    levene,
    mannwhitneyu,
    ttest_ind,
    ttest_1samp,
    ttest_rel,
)
from statsmodels.formula.api import ols
from statsmodels.stats.anova import anova_lm
from statsmodels.stats.anova import AnovaRM
from misc.bhv.performance_responsetime import format_table

def rt_perf(trials, session='unspec.'):
    valid = trials["te"] != "missing"
    ld = trials["cnd"] == "ld"
    rd = trials["cnd"] == "rd"
    lp = trials["cnd"] == "lp"
    rp = trials["cnd"] == "rp"
    correct = trials["te"] == "correct"

    rl = np.nanmedian(trials.loc[valid & correct & (lp | ld)]["rt"])
    rr = np.nanmedian(trials.loc[valid & correct & (rp | rd)]["rt"])
    rlp = np.nanmedian(trials.loc[valid & correct & lp]["rt"])
    rld = np.nanmedian(trials.loc[valid & correct & ld]["rt"])
    rrp = np.nanmedian(trials.loc[valid & correct & rp]["rt"])
    rrd = np.nanmedian(trials.loc[valid & correct & rd]["rt"])

    pl = np.sum(valid & correct & (lp | ld)) / np.sum(
        valid & (lp | ld)
    )
    pr = np.sum(valid & correct & (rp | rd)) / np.sum(
        valid & (rp | rd)
    )
    plp = np.sum(valid & correct & lp) / np.sum(valid & lp)
    pld = np.sum(valid & correct & ld) / np.sum(valid & ld)
    prp = np.sum(valid & correct & rp) / np.sum(valid & rp)
    prd = np.sum(valid & correct & rd) / np.sum(valid & rd)

    rt = pd.DataFrame([{
            "left": rl,
            "right": rr,
            "left prep": rlp,
            "left defr": rld,
            "right prep": rrp,
            "right defr": rrd,
        }])
    p = pd.DataFrame([{
            "left": pl,
            "right": pr,
            "left prep": plp,
            "left defr": pld,
            "right prep": prp,
            "right defr": prd,
        }])
    return rt, p

class stats(object):
    def __init__(self, df):
        self.df = df.copy()
    def fit(self):
        # test for normality
        self.shapiro = shapiro(self.df.melt()["value"])
        # test for equal variances
        #   assume normality
        self.bartlett = bartlett(*self.df.to_numpy().T)
        #   non-normal
        self.levene = levene(*self.df.to_numpy().T)
        # 1-way ANOVA
        df = self.df.copy()
        df = df.reset_index().melt(id_vars="index", var_name="ctx")
    
        # standard ANOVA
        mdl = ols("value ~ C(ctx,Sum)", data=df).fit()
        self.aov = anova_lm(mdl)
        # repeated-measures ANOVA
        self.aovrm = (
            AnovaRM(df, "value", "index", within=["ctx"]).fit().anova_table
        )
        return self
    def summary(self):
        results = []
        results.append(
            ["Summary statistics", str(format_table(self.df.describe().to_latex())).replace("%", "\%")]
        )
        results.append(["Shapiro test (normality)", str(self.shapiro)])
        results.append(["Bartlett test (equal variances, normal)", str(self.bartlett)])
        results.append(["Levene test (equal variances, non-normal)", str(self.levene)])
        if hasattr(self, "aov"):
            tests = {
                "Standard 2-way ANOVA": "aov",
                "Repeated measures 2-way ANOVA": "aovrm",
            }
            for k, v in tests.items():
                t = getattr(self, v).to_latex()
                results.append([k, str(format_table(t)).replace("%", "\%")])
        else:
            results.append(
                ["ttest: left against 0\n", str(self.ttest_left0)]
            )
            results.append(["Wilcoxon: left against 0\n", str(self.wilcoxon_left0)])
            results.append(
                ["ttest: right against 0\n", str(self.ttest_right0)]
            )
            results.append(["Wilcoxon: right against 0\n", str(self.wilcoxon_right0)])
            results.append(
                [
                    "ttest equal var: left vs right\n",
                    str(self.ttest_leftright_equalvar),
                ]
            )
            results.append(
                [
                    "ttest unequal var: left vs right\n",
                    str(self.ttest_leftright_unequalvar),
                ]
            )
            results.append(
                [
                    "ttest paired: left vs right\n",
                    str(self.ttest_leftright_paired),
                ]
            )
            results.append(["Wilcoxon: left vs right\n", str(self.wilcoxon_leftright)])
            results.append(["Mann Whitney: left vs right\n", str(self.mannwhitneyu)])
        return results

def plot_raincloud_stats_ctx(data, connect_means=False):
    tab10 = plt.get_cmap("tab10")
    tab20 = plt.get_cmap("tab20")
    colors = {
        "left prep": tab20(0),
        "right prep": tab20(2),
        "defr": tab20(14),
    }
    palette = []
    for col in data.columns:
        if col in list(colors.keys()):
            palette.append(colors[col])

    fig = plt.figure(figsize=set_size(subplots=(2, 1)))
    plt.rcParams["text.usetex"] = True
    ax = [None] * 2
    ax[0] = fig.add_subplot(2, 5, (1, 2))
    ax[1] = fig.add_subplot(2, 1, 2)

    pt.RainCloud(
        data=data.melt(),
        x="variable",
        y="value",
        palette=palette,
        width_viol=0.6,
        # cloud_linewidth=0,
        # cloud_alpha=0.9,
        # cloud_inner="box",
        # cloud_inner_linewidth=1,
        width_box=0,
        # box_fliersize=0,
        # box_linewidth=1,
        # box_whiskerprops={"linewidth": 0},
        # rain_zorder=1,
        # rain_facecolor="tab:grey",
        # point_color="tab:grey",
        point_size=2,
        move=0.1,
        offset=0,
        ax=ax[0],
    )

    if connect_means:
        ax[0].plot(np.nanmedian(data, axis=0), color="black", alpha=0.5)

    st = stats(data).fit()
    stats_str = "\n".join([": ".join(x) for x in st.summary()])
    # ax[1].annotate(
    #     stats_str,
    #     (0, 1),
    #     va="top",
    #     ha="left",
    #     fontsize=6,
    #     linespacing=2,
    #     xycoords="axes fraction",
    # )
    ax[1].axis("off")
    return fig, ax, st

def plot_raincloud_stats(data, connect_means=False):
    tab10 = plt.get_cmap("tab10")
    tab20 = plt.get_cmap("tab20")
    colors = {
        "left": tab10(0),
        "right": tab10(1),
        "left prep": tab20(0),
        "left defr": tab20(1),
        "right prep": tab20(2),
        "right defr": tab20(3),
    }
    palette = []
    for col in data.columns:
        palette.append(colors[col])

    fig = plt.figure(figsize=set_size(subplots=(2, 1)))
    ax = [None] * 2
    ax[0] = fig.add_subplot(2, 5, (1, 2))
    ax[1] = fig.add_subplot(2, 1, 2)

    pt.RainCloud(
        data=data.melt(),
        x="variable",
        y="value",
        palette=palette,
        width_viol=0.6,
        # cloud_linewidth=0,
        # cloud_alpha=0.9,
        # cloud_inner="box",
        # cloud_inner_linewidth=1,
        width_box=0,
        # box_fliersize=0,
        # box_linewidth=0,
        # box_whiskerprops={"linewidth": 0},
        # rain_zorder=1,
        # rain_facecolor="tab:grey",
        # point_color="tab:grey",
        point_size=2,
        move=0.1,
        offset=0,
        ax=ax[0],
    )

    if connect_means:
        ax[0].plot(np.nanmean(data, axis=0), color="black", alpha=0.5)

    st = stats(data).fit()
    stats_str = "\n".join([": ".join(x) for x in st.summary()])
    # ax[1].annotate(
    #     stats_str,
    #     (0, 1),
    #     va="top",
    #     ha="left",
    #     fontsize=6,
    #     linespacing=2,
    #     xycoords="axes fraction",
    # )
    ax[1].axis("off")
    return fig, ax

def plot_raincloud_instruction(data, connect_means=False):
    tab10 = plt.get_cmap("tab10")
    tab20 = plt.get_cmap("tab20")
    colors = {
        "lp": tab20(0),
        "ld": tab20(1),
        "rp": tab20(2),
        "rd": tab20(3),
    }
    palette = []
    for col in data.columns:
        if col in list(colors.keys()):
            palette.append(colors[col])

    fig = plt.figure(figsize=set_size(subplots=(2, 1)))
    plt.rcParams["text.usetex"] = True
    ax = [None] * 2
    ax[0] = fig.add_subplot(2, 5, (1, 2))
    ax[1] = fig.add_subplot(2, 1, 2)

    pt.RainCloud(
        data=data.melt(),
        x="variable",
        y="value",
        palette=palette,
        width_viol=0.6,
        width_box=0,
        point_size=2,
        move=0.1,
        offset=0,
        ax=ax[0],
    )

    if connect_means:
        ax[0].plot(np.nanmedian(data, axis=0), color="black", alpha=0.5)

    st = stats(data).fit()
    stats_str = "\n".join([": ".join(x) for x in st.summary()])
    ax[1].axis("off")
    return fig, ax, st
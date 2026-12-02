import pickle
import numpy as np
import pandas as pd
from pathlib import Path
from plotutils.core import set_size, savefig
from .utils import select_units, region_params, label_map
import matplotlib.pyplot as plt
import ptitprince as pt
from scipy.stats import permutation_test, gaussian_kde, bootstrap
import functools
from diptest import diptest

plt.ion()


def plot_params():
    cmap_ctc = plt.get_cmap("tab10")
    cmap_ins = plt.get_cmap("tab20")
    params = {
        "alpha": 0.05,
        "n_resamples": 1000,
        "context": {
            "factor": "ctc",
            "levels": ["wn", "lpn", "hpn"],
            "cmap": cmap_ctc([7, 0, 1]),
        },
        "instructioncnd": {
            "factor": "cnd",
            "levels": ["lp", "ld", "rp", "rd"],
            "cmap": cmap_ins([0, 1, 2, 3]),
        },
        # (variable_name, title, subfolder)
        "latencies": (
            ("latency_fwhm", "half maximum before IFR peak", "hmifr"),
            ("latency_peak", "max IFR peak", "maxifr"),
            ("latency_zeta", "zeta first significant", "zeta"),
        ),
    }
    return params


def gaussian_kde_mode(x, n=1000):
    xmin = np.nanmin(x)
    xmax = np.nanmax(x)
    kernel = gaussian_kde(x[~np.isnan(x)])
    xeval = np.linspace(xmin, xmax, n)
    y = kernel(xeval)
    ymax = np.max(y)
    mode = xeval[y == ymax]
    if len(mode) > 1:
        raise ValueError
    return mode[0]


def diff_mode(u, v, **kwargs):
    return gaussian_kde_mode(u) - gaussian_kde_mode(v)


def diff_median(u, v, **kwargs):
    return np.nanmedian(u) - np.nanmedian(v)


def diff_mean(u, v, **kwargs):
    return np.nanmean(u) - np.nanmean(v)


def wrap_bootstrap(x, y, fun=None, **kwargs):
    nbs = len(x)
    res = [None] * nbs
    for i in range(nbs):
        res[i] = fun(x[i], y[i])
    return res


def plot_stats(x, ax):
    # summary stats
    summary = x.describe()
    # dip test for unimodality
    dip = x.apply(_diptest)
    dip.rename(index={0: "dip", 1: "pdip"}, inplace=True)

    summary = pd.concat((summary, dip), axis=0)
    stats_str = _format_table(summary.to_latex())
    ax.annotate(
        stats_str,
        (0, 1),
        va="top",
        ha="left",
        fontsize=6,
        linespacing=2,
        xycoords="axes fraction",
    )
    ax.set_axis_off()


def _diptest(x):
    return diptest(x[~np.isnan(x)])


def _format_table(table):
    for s in ["\n\\toprule\n", "\n\\midrule\n", "\n\\bottomrule\n"]:
        table = table.replace(s, r"\hline ")
    table = table.replace("\n", "")
    return table


def main():
    figpath = Path("/").joinpath(
        "mnt",
        "office_share",
        "DANIEL",
        "MICE_DATA",
        "analysis_neuro",
        "220308_ZETA-latencies",
    )
    datapath = Path("/home/daniel/units_ball/zeta")
    params = plot_params()
    mapper = label_map()
    regions = region_params()
    alpha = params.pop("alpha")
    latencies = params.pop("latencies")
    n_resamples = params.pop("n_resamples")
    for name, p in params.items():
        with open(datapath.joinpath(name).with_suffix(".pkl"), "rb") as f:
            z_all = pickle.load(f)
        cmap = p["cmap"]
        levels = p["levels"]
        factor = p["factor"]
        for lat_varname, lat_title, lat_short in latencies:
            latency = {}
            pval_zeta = {}
            for region, (nixregion, histo) in regions.iterrows():
                z_reg = select_units(z_all, nixregion=nixregion, histo=histo)

                lat = z_reg[lat_varname]
                pval = z_reg["zeta_pvalue"]
                pval = pval.to_pandas().reset_index(drop=True)
                pval = pval.rename(columns=mapper)
                pval_zeta[region] = pval
                lat = lat.to_pandas().reset_index(drop=True)
                lat = lat.rename(columns=mapper)
                latency[region] = lat

                for a in [1, alpha]:
                    mask = pval > a
                    fig, axs = plt.subplots(figsize=set_size(), ncols=2)
                    pt.RainCloud(
                        data=lat.mask(mask, np.nan).melt(value_name="latency [ms]"),
                        y=factor,
                        x="latency [ms]",
                        orient="horizontal",
                        order=[mapper[lvl] for lvl in levels],
                        palette=cmap,
                        width_viol=0.6,
                        cloud_linewidth=0,
                        cloud_alpha=0.9,
                        cloud_inner="box",
                        cloud_inner_linewidth=1,
                        width_box=0,
                        box_fliersize=0,
                        box_linewidth=0,
                        box_whiskerprops={"linewidth": 0},
                        rain_zorder=1,
                        rain_facecolor="tab:grey",
                        point_color="tab:grey",
                        point_size=2,
                        move=0.1,
                        offset=0,
                        ax=axs[0],
                    )
                    axs[0].set_title(
                        " ".join((region, lat_title, f"$p_{{\zeta}}\le{a}$"))
                    )
                    plot_stats(lat.mask(mask, np.nan), ax=axs[1])
                    fig.tight_layout()
                    alpha_str = str(a).replace(".", "")
                    savefig(
                        fig,
                        figpath.joinpath(
                            lat_short, "_".join((name, region, alpha_str))
                        ),
                    )
                    plt.close(fig)

            fun = functools.partial(wrap_bootstrap, fun=diff_mode)
            for a in [1, alpha]:
                fig = plt.figure(figsize=set_size(subplots=(2, 1)))
                axs = [None] * 2
                axs[0] = fig.add_subplot(2, 5, (1, 2))
                axs[1] = fig.add_subplot(2, 1, 2)
                ax = axs[0]
                ax.set_prop_cycle(color=cmap)
                stats = pd.DataFrame(
                    np.zeros((3, len(levels))),
                    index=["cilow", "cihigh", "p"],
                    columns=[mapper[lvl] for lvl in levels],
                )
                for i, lvl in enumerate(levels):
                    lvl = mapper[lvl]
                    compare = tuple(
                        latency[region].mask(pval_zeta[region] > a, np.nan)[lvl]
                        for region in regions.index
                    )
                    boot = bootstrap(
                        compare,
                        statistic=fun,
                        confidence_level=0.95,
                        n_resamples=n_resamples,
                        method="percentile",
                        random_state=42,
                    )
                    ci = boot.confidence_interval
                    stats.loc["cilow", lvl] = ci.low
                    stats.loc["cihigh", lvl] = ci.high
                    pmres = permutation_test(
                        compare,
                        statistic=diff_mode,
                        alternative="two-sided",
                        n_resamples=n_resamples,
                        random_state=42,
                    )
                    stats.loc["p", lvl] = pmres.pvalue
                    ax.errorbar(
                        i,
                        ci[0] + np.diff(ci) / 2,
                        np.diff(ci) / 2,
                        marker="o",
                        label=f"{lvl}\n$(p={pmres.pvalue:.3})$",
                    )
                ax.set_xticks(range(len(levels)))
                ax.set_xticklabels([mapper[lvl] for lvl in levels])
                ax.set_title(
                    "\n".join(
                        (
                            f"{lat_title} {name}",
                            "(PL - MD of KDE modes)",
                            f"units: $p_{{\zeta}} \le {a}$",
                            "pvalues: permutation tests",
                            "plotted: bootstrap 95\% CI and median",
                        )
                    ),
                    fontsize=10,
                )
                ax.legend()
                ax.set_ylabel(
                    "\n".join(("$\Delta$ latency [ms]", "(positive: PL slower)"))
                )
                ax.axhline(0, color="tab:grey", ls="--")
                axs[1].annotate(
                    _format_table(stats.to_latex()),
                    (0, 1),
                    va="top",
                    ha="left",
                    fontsize=6,
                    linespacing=2,
                    xycoords="axes fraction",
                )
                axs[1].set_axis_off()
                fig.tight_layout()
                fig.tight_layout()
                alpha_str = str(a).replace(".", "")
                savefig(
                    fig,
                    figpath.joinpath(lat_short, "_".join(("diff", name, alpha_str))),
                )
                plt.close(fig)


if __name__ == "__main__":
    main()

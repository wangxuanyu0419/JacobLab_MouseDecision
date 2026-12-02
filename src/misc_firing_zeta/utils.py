import pandas as pd
import matplotlib.pyplot as plt
import warnings
from scipy.stats import epps_singleton_2samp, ks_2samp


def select_units(ds, histo=None, nixregion=None):
    uoi = (
        ds[histo]
        & (ds["region"] == nixregion)
        & (ds.quality == "good")
        & (ds.sess_perf_exmiss >= 0.7)
        & (ds.perf_exmiss_ld >= 0.5)
        & (ds.perf_exmiss_rd >= 0.5)
        & (ds.perf_exmiss_lp >= 0.5)
        & (ds.perf_exmiss_rp >= 0.5)
        & (ds.ncorr_ld >= 5)
        & (ds.ncorr_ld >= 5)
        & (ds.ncorr_ld >= 5)
        & (ds.ncorr_ld >= 5)
        & (ds.fr_trl >= 1)
    ).data.astype(bool)
    return ds.sel(unit=uoi)


def region_params():
    regions = {"PL": ("PFC", "PL_usable"), "MD": ("MD", "MD_usable")}
    regions = pd.DataFrame.from_dict(
        regions, orient="index", columns=["nixregion", "histo"]
    )
    return regions


def label_map():
    return {
        "wn": "defer",
        "lpn": "prep left",
        "hpn": "prep right",
        "lp": "left prep",
        "ld": "left defr",
        "rp": "right prep",
        "rd": "right defr",
        "left": "left",
        "right": "right",
        "n.s.": "n.s.",
    }


def preserve_rcparams(fun):
    rc_old = plt.rcParams.copy()

    def inner(*args, **kwargs):
        return fun(*args, **kwargs)

    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore", category=plt._api.MatplotlibDeprecationWarning
        )
        plt.rcParams.update(rc_old)
    return inner


def compare_cdfs(x, y, latex=True):
    # Kolmogorov-Smirnov
    ks = ks_2samp(x, y)
    # Epps-Singleton
    es = epps_singleton_2samp(x, y)
    stats = pd.DataFrame(
        {"statistic": [ks.statistic, es.statistic], "pvalue": [ks.pvalue, es.pvalue]},
        index=["ES", "KS"],
    )
    if latex:
        return df_to_latex(stats)
    else:
        return stats


def df_to_latex(df):
    table = df.to_latex(float_format="%.3g")
    for s in ["\n\\toprule\n", "\n\\midrule\n", "\n\\bottomrule\n"]:
        table = table.replace(s, r"\hline ")
    table = table.replace("\n", "")
    return table

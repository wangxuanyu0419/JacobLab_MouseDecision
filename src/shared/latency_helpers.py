"""Shared helpers for the latency analyses.
Re-uses the UNMODIFIED functions of misc.firing.zeta.peak_latency (gaussian_kde_mode, diff_mode, wrap_bootstrap) and misc.firing.zeta.utils
(select_units, region_params, label_map). `ptitprince` (plotting only; broken against the installed seaborn 0.13) is stubbed so the module imports.
"""
import sys, types, pickle, functools, warnings
import numpy as np, pandas as pd
if "ptitprince" not in sys.modules:
    sys.modules["ptitprince"] = types.ModuleType("ptitprince")
sys.path.append("/home/daniel/git")
sys.path.append("/home/xuanyu/Documents/xuanyu_mousedecision/Code")
from misc.firing.zeta.peak_latency import plot_params, gaussian_kde_mode, diff_mode, wrap_bootstrap   # noqa: E402
from misc.firing.zeta.utils import select_units, region_params, label_map                              # noqa: E402
from scipy.stats import bootstrap, permutation_test, gaussian_kde                                       # noqa: E402
from scipy.signal import find_peaks                                                                     # noqa: E402

ZDIR = "/mnt/storage/xuanyu/xuanyu_mousedecision/zeta"   # == /home/xuanyu/Documents/units_ball/zeta of the notebooks (not present on beta)
LAT = "latency_peak"                                    # "max IFR peak" = ZETA-derived IFR peak time (Fig 2g,h)

def load_latency_table(name, lat=LAT):
    """long table: one row per (region, unit, condition) of the 629 PL / 420 MD units; latency [ms] (NaN if no peak found)"""
    z = pickle.load(open(f"{ZDIR}/{name}.pkl", "rb"))
    mapper, regions = label_map(), region_params()
    rows = []
    for region, (nixregion, histo) in regions.iterrows():
        zr = select_units(z, nixregion=nixregion, histo=histo)
        L = zr[lat].to_pandas().reset_index(drop=True).rename(columns=mapper)
        P = zr["zeta_pvalue"].to_pandas().reset_index(drop=True).rename(columns=mapper)
        meta = pd.DataFrame({k: zr[k].data for k in ["session", "animal", "name", "channel"]})
        for col in L.columns:
            d = meta.copy(); d["region"] = region; d["cond"] = col; d["latency"] = L[col].values; d["zeta_p"] = P[col].values
            d["unit_idx"] = np.arange(len(d)); rows.append(d)
    return pd.concat(rows, ignore_index=True)

def kde_modes_info(x):
    """global KDE mode (as implemented), first local maximum, number of local maxima (Scott bandwidth, 1000-point grid, as in gaussian_kde_mode)"""
    x = np.asarray(x, float); x = x[~np.isnan(x)]
    xe = np.linspace(x.min(), x.max(), 1000); y = gaussian_kde(x)(xe)
    pk, _ = find_peaks(np.r_[0, y, 0])
    pk = pk - 1
    return dict(mode_global=xe[np.argmax(y)], mode_first=xe[pk[0]] if len(pk) else np.nan, n_peaks=len(pk), bw_ms=gaussian_kde(x).factor * x.std(ddof=1), n=len(x))

def make_diff_mode(h=None):
    """difference of KDE modes (PL - MD). h=None: scipy default (Scott), i.e. misc diff_mode; h=float: Gaussian kernel with ABSOLUTE bandwidth h [ms]
    on the same 1000-point grid [min, max] of the (re)sample, mode = argmax (ValueError on ties) exactly as gaussian_kde_mode"""
    if h is None:
        return diff_mode
    def mode(x):
        x = np.asarray(x, float); x = x[~np.isnan(x)]
        xe = np.linspace(x.min(), x.max(), 1000)
        y = np.exp(-0.5 * ((xe[:, None] - x[None, :]) / h) ** 2).sum(1)
        m = xe[y == y.max()]
        if len(m) > 1:
            raise ValueError
        return m[0]
    def dm(u, v, **kw):
        return mode(u) - mode(v)
    return dm

def boot_perm(pl, md, h=None, n_resamples=1000, seed=42, ci_level=0.95):
    """CI (percentile bootstrap) and two-sided permutation p-value of the PL-MD difference of KDE modes; call signatures identical to peak_latency.main"""
    dm = make_diff_mode(h)
    obs = dm(pl, md)
    fun = functools.partial(wrap_bootstrap, fun=dm)
    compare = (pl, md)
    boot = bootstrap(compare, statistic=fun, confidence_level=ci_level, n_resamples=n_resamples, method="percentile", random_state=seed)
    ci = boot.confidence_interval
    pm = permutation_test(compare, statistic=dm, alternative="two-sided", n_resamples=n_resamples, random_state=seed)
    return dict(diff=obs, ci_low=ci.low, ci_high=ci.high, p_perm=pm.pvalue)

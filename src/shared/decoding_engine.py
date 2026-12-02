"""Shared decoding engine for the figure analyses.

Re-uses, WITHOUT modifying them, the pipeline functions (misc.svm.svm / misc.svm.utils) and the
parameters of the original notebooks:
  fig3 : CrosstemporalDecoding.ipynb  -> smooth sd 50 ms (1 ms grid) + 25 ms bins, LinearSVC(hinge, tol 1e-5, C 100), cases lrp / lrd
  fig4 : dSCA_svm.ipynb (cells 22-26) -> no smoothing, 50 ms bins, LinearSVC(hinge, tol 1e-3, C 1), cases lrp_strat / lrd_strat
common: mintrl 5, npseudo 50, train_fraction 0.75, pseudo_replacement True, nshuffle (= train/test resamples) 100, PseudoTrials seed 42,
        StandardScaler + OneVsOneClassifier(LinearSVC), generalisation accuracy (GA) = mean of the train(context 0-200 ms) x test(instruction 0-200 ms) block.
Only additions: seeds, unit subsets, trial filters, within-neuron label permutation, reduced time bins (fits only the bins that are needed).
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import sys, pickle, warnings, time
warnings.filterwarnings("ignore")
sys.path.append('/home/daniel/git')
from pathlib import Path
import numpy as np
import pandas as pd
import xarray as xr
from misc.svm.svm import (make_pseudopopulation, pseudopopulation_realign, pseudopopulation_slice_trials,
                          cross_temporal_scores)
from misc.svm.utils import PseudoTrials
from sklearn.base import clone
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.multiclass import OneVsOneClassifier
from sklearn.svm import LinearSVC

SHARED = Path(__file__).resolve().parent
CACHE = SHARED / "cache"
CONDITIONS = pd.read_json("/home/daniel/git/misc/svm/conditions.json", orient="index")
MINTRL, NPSEUDO, TRAIN_FRACTION, PSEUDO_REPLACEMENT, NSHUFFLE_ORIG, SEED_ORIG = 5, 50, 0.75, True, 100, 42
PARAMS = {
    "fig3": dict(bin_sz=25, tol=1e-5, C=100, tcoords=np.arange(-588, 588, 25)),
    "fig4": dict(bin_sz=50, tol=1e-3, C=1, tcoords=np.arange(-575, 576, 50)),
}
COL = {"PL": "#1f77b4", "MD": "#d62728"}   # placeholder, replaced by the repo colours in the notebooks (see PLOT_STYLE note)


def make_pipe(cfg):
    p = PARAMS[cfg]
    return make_pipeline(StandardScaler(), OneVsOneClassifier(LinearSVC(penalty="l2", loss="hinge", tol=p["tol"], C=p["C"], max_iter=10000)))


def roi_idx(cfg):
    """(train bins in context block, test bins in instruction block, ntime per block): 0-200 ms of each epoch."""
    tc = PARAMS[cfg]["tcoords"]; nt = len(tc)
    r = np.where((tc >= 0) & (tc <= 200))[0]
    return r, nt + r, nt


def load_binned(region, cfg):
    with open(CACHE / f"binned_{region}_{cfg}.pkl", "rb") as f:
        return pickle.load(f)


def case_cfg(case):
    (_, selections, probabilities, first_pass, _sg, cnds, times, suptitle, clim_ovr, ylim_ovr, ylim_ovo, strat_subset) = CONDITIONS.loc[case]
    ss = strat_subset if isinstance(strat_subset, str) else "None"
    return dict(selections=selections, probabilities=probabilities, first_pass=first_pass, cnds=cnds, times=times, strat_subset=ss)


def unit_table(binned):
    rows = []
    for ds in binned:
        for i in range(ds.dims["unit"]):
            rows.append((str(ds["name"].values[i]), str(ds["session"].values[i]), str(ds["animal"].values[i])))
    return pd.DataFrame(rows, columns=["name", "session", "animal"])


def filter_trials(binned, fn):
    """Return copy of datasets where trials with fn(ds)==False are set to NaN (they are then ignored by the pseudo-trial sampler).
    fn(ds) -> boolean array over ds.trial."""
    out = []
    for ds in binned:
        keep = np.asarray(fn(ds), dtype=bool)
        new = {}
        for v in ds.data_vars:
            arr = ds[v].values.copy()
            arr[:, ~keep, :] = np.nan
            new[v] = ds[v].copy(data=arr)
        out.append(ds.assign(new))
    return out


def prepare(binned, trlmax, unittot, case, units=None, mintrl=MINTRL):
    """Copy of misc.svm.svm.get_pseudotrials up to and including removal of units with < mintrl trials.
    Returns pp (ncnd, ntrl, nunit, 2*ntime) [ccue + icue blocks only], unit table of the surviving units."""
    cfg = case_cfg(case)
    pp, p = make_pseudopopulation(binned, conditions=cfg["cnds"], times_of_interest=cfg["times"], selections=cfg["selections"],
                                  subgroup=units, probabilities=cfg["probabilities"], ntrlgrandmax=trlmax, nunittotal=unittot)
    ut = unit_table(binned)
    if units is not None:
        ut = ut[ut.name.isin(list(units))]
    ut = ut.reset_index(drop=True)
    n_fill = len(ut)
    p[np.isnan(pp[..., 0])] = np.nan
    pp = pseudopopulation_realign(pp)
    p = pseudopopulation_realign(p)
    pp = pseudopopulation_slice_trials(pp)
    p = pseudopopulation_slice_trials(p)
    p[np.isnan(p)] = 0
    pp = pp[:, :, :n_fill]; p = p[:, :, :n_fill]
    ntrl = np.sum(p > 0, 1)
    keep = np.all(ntrl >= mintrl, 0)
    pp = pp[:, :, keep]; p = p[:, :, keep]
    nt = pp.shape[-1] // 3
    pp = pp[..., : 2 * nt].copy()     # drop the threshold-crossing block (not needed for GA / diagonal decoding)
    return pp, ut[keep].reset_index(drop=True), cfg


def permute_labels(pp, rng, cidx=(0, 1)):
    """Within-neuron label permutation: for every unit pool the valid trials of the two classes (cidx) and re-assign
    them randomly to the two labels keeping the per-unit class counts."""
    a, b = cidx
    pp2 = pp.copy()
    for u in range(pp.shape[2]):
        va = np.flatnonzero(~np.isnan(pp[a, :, u, 0])); vb = np.flatnonzero(~np.isnan(pp[b, :, u, 0]))
        na = len(va)
        pool = np.concatenate([pp[a, va, u], pp[b, vb, u]])
        pool = pool[rng.permutation(len(pool))]
        pp2[a, va, u] = pool[:na]; pp2[b, vb, u] = pool[na:]
    return pp2


def sampler(pp, cfg, seed):
    ss = eval(cfg["strat_subset"])
    return PseudoTrials(pp, first_pass_prob=np.zeros(pp.shape[:3]), first_pass=cfg["first_pass"], strat_subset=ss, random_seed=seed)


def decode(pp, cfg, cfgname, nsplit=NSHUFFLE_ORIG, seed=SEED_ORIG, fit_idx=None, test_idx=None, pt=None):
    """Train/test resamples exactly as in the original notebooks.  Returns scores (nsplit, len(fit_idx), len(test_idx)):
    accuracy of the classifier trained at time bin fit_idx[i] on train pseudo-trials, evaluated on held-out pseudo-trials at test_idx[j].
    Time bins index the concatenation [ccue block, icue block]."""
    ntot = pp.shape[-1]
    fit_idx = np.arange(ntot) if fit_idx is None else np.asarray(fit_idx)
    test_idx = np.arange(ntot) if test_idx is None else np.asarray(test_idx)
    pt = sampler(pp, cfg, seed) if pt is None else pt
    pipe = make_pipe(cfgname)
    out = np.zeros((nsplit, len(fit_idx), len(test_idx)))
    nunit = pp.shape[2]
    for s in range(nsplit):
        Xtr, Xte, ytr, yte = pt.get_pseudo_trials(npseudo=NPSEUDO, pseudo_replacement=PSEUDO_REPLACEMENT, train_fraction=TRAIN_FRACTION)
        Xtr = Xtr.reshape((-1, nunit, ntot)); Xte = Xte.reshape((-1, nunit, ntot))[..., test_idx]
        ytr = ytr.reshape(-1); yte = yte.reshape(-1)
        for i, ti in enumerate(fit_idx):
            pf = clone(pipe); pf.fit(Xtr[..., ti], ytr)
            out[s, i], _ = cross_temporal_scores(pf, Xte, yte)
    return out


def ga_from_roi(sc):
    """sc: (nsplit, ntrainbins, ntestbins) of the ROI block -> GA per split"""
    return np.nanmean(sc, axis=(1, 2))


def ga_split(pp, cfg, cfgname, nsplit=NSHUFFLE_ORIG, seed=SEED_ORIG, pt=None, fast=False):
    """GA per train/test resample.  Only the 2 x 0-200 ms ROI columns are sampled/fitted (the random stream of the original
    sampler does not depend on the number of time columns, so seed=42 reproduces the stored values)."""
    tr, te, nt = roi_idx(cfgname)
    if pt is not None:                       # sampler built on the full array (back-compat)
        sc = decode(pp, cfg, cfgname, nsplit, seed, fit_idx=tr, test_idx=te, pt=pt)
        return ga_from_roi(sc)
    ppr = pp[..., np.concatenate([tr, te])]
    pt = fast_sampler(ppr, cfg, seed) if fast else sampler(ppr, cfg, seed)
    k = len(tr)
    sc = decode(ppr, cfg, cfgname, nsplit, seed, fit_idx=np.arange(k), test_idx=np.arange(k, 2 * k), pt=pt)
    return ga_from_roi(sc)


class FastSampler:
    """Vectorised re-implementation of misc.svm.utils.PseudoTrials.get_pseudo_trials (same sampling scheme:
    per (condition, unit) a random subset of round(0.75 * n) valid trials is the training set, the complement is the test set,
    50 pseudo-trials per condition and unit are drawn with replacement from the respective set).  ~25x faster; the random
    stream differs from the original, therefore it is used for permutation / subsampling analyses only, while observed
    values are reproduced with the original class (see validate_fast in the notebooks)."""
    def __init__(self, pp, first_pass=None, strat_subset=None, seed=None):
        self.data = pp
        self.rng = np.random.default_rng(seed)
        valid = ~np.isnan(pp[..., 0])                      # (ncnd, ntrl, nunit)
        self.valid_all = valid
        n_all = valid.sum(1)                               # (ncnd, nunit)
        self.sub = np.arange(pp.shape[0]) if strat_subset is None else np.flatnonzero(np.asarray(strat_subset))
        self.valid = valid[self.sub]
        n = self.valid.sum(1)
        choose = np.broadcast_to(n_all.min(0), n.shape) if first_pass == "equal_cnd" else n
        self.n = n
        self.ntrain = np.round(choose * TRAIN_FRACTION).astype(int)
        self.ncnd = len(self.sub); self.nunit = pp.shape[2]
        self.ci = np.arange(self.ncnd)[:, None, None]; self.ui = np.arange(self.nunit)[None, None, :]

    def get_pseudo_trials(self, npseudo=NPSEUDO, pseudo_replacement=True, train_fraction=TRAIN_FRACTION):
        rng = self.rng
        keys = rng.random(self.valid.shape)
        keys[~self.valid] = np.inf
        order = np.argsort(keys, axis=1)                   # valid trials first, in random order
        ntr, n = self.ntrain, self.n
        ktr = np.floor(rng.random((self.ncnd, npseudo, self.nunit)) * ntr[:, None, :]).astype(int)
        kte = ntr[:, None, :] + np.floor(rng.random((self.ncnd, npseudo, self.nunit)) * (n - ntr)[:, None, :]).astype(int)
        ttr = order[self.ci, ktr, self.ui]
        tte = order[self.ci, kte, self.ui]
        d = self.data[self.sub]
        Xtr = d[self.ci, ttr, self.ui]                      # (ncnd, npseudo, nunit, T)
        Xte = d[self.ci, tte, self.ui]
        y = np.repeat(np.arange(self.ncnd, dtype=float)[:, None], npseudo, 1)
        return Xtr, Xte, y, y.copy()


def fast_sampler(pp, cfg, seed):
    return FastSampler(pp, first_pass=cfg["first_pass"], strat_subset=eval(cfg["strat_subset"]), seed=seed)


def time_resolved(pp, cfg, cfgname, case, nsplit, seed, fast=True):
    """Diagonal (train time == test time) accuracy for the context and instruction blocks and GA, per train/test resample.
    plan cases (lrp*): all 2*nt bins are fitted; defer cases (lrd*): context-ROI bins + all instruction bins.
    Returns diag (nsplit, 2*nt) and ga (nsplit,)."""
    tr, te, nt = roi_idx(cfgname)
    fit_idx = np.arange(2 * nt) if case.startswith("lrp") else np.concatenate([tr, np.arange(nt, 2 * nt)])
    pt = fast_sampler(pp, cfg, seed) if fast else sampler(pp, cfg, seed)
    sc = decode(pp, cfg, cfgname, nsplit=nsplit, seed=seed, fit_idx=fit_idx, test_idx=np.arange(2 * nt), pt=pt)
    diag = np.full((nsplit, 2 * nt), np.nan)
    for i, ti in enumerate(fit_idx):
        diag[:, ti] = sc[:, i, ti]
    ii = [list(fit_idx).index(t) for t in tr]
    ga = np.nanmean(sc[:, ii][:, :, te], axis=(1, 2))
    return diag, ga


def summarize_diag(diag_mean, cfgname):
    """peak decoding time (argmax of the mean diagonal accuracy at t >= 0 ms; ms from epoch onset), peak accuracy and mean accuracy 0-200 ms for both blocks."""
    tc = PARAMS[cfgname]["tcoords"]; nt = len(tc)
    out = {}
    for b, name in enumerate(("ctx", "ins")):
        d = diag_mean[b * nt:(b + 1) * nt]
        if np.all(np.isnan(d)):
            continue
        m = tc >= 0
        i = int(np.nanargmax(np.where(m, d, -np.inf)))
        out[f"{name}_peak_t"] = float(tc[i]); out[f"{name}_peak_acc"] = float(d[i])
        out[f"{name}_mean_0_200"] = float(np.nanmean(d[(tc >= 0) & (tc <= 200)]))
        out[f"{name}_mean_0_587"] = float(np.nanmean(d[m]))
    return out


def subset_units(pp, ut, mask):
    return pp[:, :, np.asarray(mask)], ut[np.asarray(mask)].reset_index(drop=True)

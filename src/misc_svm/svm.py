import numpy as np
import pandas as pd
import xarray as xr
from pathlib3x import Path
from misc.utils.align import load_datasets_spikes as load_datasets
from misc.utils.unit import get_significant_units
from tqdm import trange
from sklearn.svm import LinearSVC
from sklearn.multiclass import OneVsOneClassifier
from sklearn.base import clone
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.utils.multiclass import _ovr_decision_function
import matplotlib.pyplot as plt
import itertools
from plotutils.core import set_size, savefig  # noqa F401
from scipy.spatial.distance import cdist
from misc.svm.utils import PseudoTrials, replace_left_with_right_prob  # noqa F401
import pickle
import warnings
from scipy.ndimage import gaussian_filter1d
from tqdm.contrib.concurrent import process_map
import functools
import argparse


plt.ion()
datapath = Path.home().joinpath("units_ball", "svm")


def get_time_coords(dsview, times):
    dsview = eval(times)
    time_coords = dsview["time"].data
    return time_coords


def fit(X, y, pipeline=None):
    if len(pipeline) != 2:
        raise ValueError
    if pipeline.steps[0][0] != "standardscaler":
        raise ValueError
    if pipeline.steps[1][0] != "onevsoneclassifier":
        raise ValueError

    ntime = X.shape[-1]
    # fit classifiers
    clfs = np.empty(ntime, dtype=object)
    for itime in range(ntime):
        pipe = clone(pipeline)
        pipe.fit(X[..., itime], y)
        clfs[itime] = pipe
    return clfs


def score_classifiers(X, y, clfs):
    ntime = X.shape[-1]
    ncnd = len(np.unique(y))
    ncmb = np.math.comb(ncnd, 2)

    # score
    scores = np.zeros((ntime, ntime))
    scores_ovo = np.zeros((ncmb, ntime, ntime))
    for itrain in range(ntime):
        scores[itrain], scores_ovo[:, itrain] = cross_temporal_scores(
            clfs[itrain], X, y
        )
    return scores, scores_ovo


def cross_temporal_scores(pipe, X, y):
    ncnd = len(np.unique(y))
    # Scaler parameters, expand dimensions for broadcasting to `X`
    mean = pipe[0].mean_[None, :, None]
    scale = pipe[0].scale_[None, :, None]
    # Expand dimensions for broadcasting to `X`

    # Classifier parameters
    coef = []
    intc = []
    # 1v1 coefficients
    for est in pipe[1].estimators_:
        coef.append(est.coef_)
        intc.append(est.intercept_)
    coef = np.concatenate(coef)
    intc = np.concatenate(intc)[None, :, None]

    # Compute decision function for 1v1 classifiers and score
    X_z = (X - mean) / scale
    df = coef @ X_z + intc
    scores_ovo = ovo_accuracy(df, y)

    # Total accuracy
    if ncnd == 2:
        predictions = (df > 0).astype(int).squeeze()
    elif ncnd > 2:
        df_ovr = np.zeros_like(df)
        ntime = df.shape[-1]
        for itest in range(ntime):
            df_ovr[..., itest] = _ovr_decision_function(
                (df[..., itest] > 0).astype(int), df[..., itest], ncnd
            )
        predictions = np.argmax(df_ovr, axis=1)

    correct = predictions == y[:, None]
    scores = correct.mean(0)

    return scores, scores_ovo


def ovo_accuracy(df, y):
    cnd = np.unique(y)
    ncnd = len(cnd)
    clf = 0  # 1v1 classifier index
    accuracy = []
    for i in range(ncnd):
        ci = cnd[i]
        for j in range(i + 1, ncnd):
            cj = cnd[j]
            obs_cmb = (y == ci) | (y == cj)
            pred = np.where(df[obs_cmb, clf] < 0, ci, cj)
            correct = np.equal(pred, y[obs_cmb, None])
            acc_cmb = np.mean(correct, 0)
            accuracy.append(acc_cmb)
            clf += 1
    return np.array(accuracy)


def ovo_distance_to_hyperplane(pipe, X):
    preproc = [s[1] for s in pipe.steps[:-1]]
    ovo = pipe.named_steps["onevsoneclassifier"]
    n_est = len(ovo.estimators_)
    distances = np.full((n_est, X.shape[0]), np.nan)
    for i, est in enumerate(ovo.estimators_):
        ovopipe = make_pipeline(*preproc, est)
        df = ovopipe.decision_function(X)
        distances[i] = df / np.linalg.norm(est.coef_)
    return distances


def ovo_distance_cross_temp(pipe, X):
    n_time = X.shape[-1]
    n_sample = X.shape[0]
    n_est = len(pipe[0][-1].estimators_)
    distances = np.zeros((n_est, n_time, n_time, n_sample))
    for ifit in range(n_time):
        for itst in range(n_time):
            distances[:, ifit, itst, :] = ovo_distance_to_hyperplane(
                pipe[ifit], X[..., itst]
            )
    return distances


def angle_cross_temp(clfs):
    coef, nfeat, ntime, ncmb = get_clf_coef(clfs)
    angles = np.zeros((ntime, ntime, ncmb))
    for i in range(ntime):
        for j in range(ntime):
            for iovo in range(ncmb):
                angles[i, j, iovo] = angle(coef[i, iovo], coef[j, iovo])
    return angles


def get_clf_coef(clfs):
    ovo0 = clfs[0][-1]
    cmb = list(itertools.combinations(np.arange(ovo0.n_classes_), 2))
    nfeat = ovo0.n_features_in_
    ntime = len(clfs)
    ncmb = len(cmb)
    coef = np.zeros((ntime, ncmb, nfeat))
    for itime in range(ntime):
        ovo = clfs[itime][-1]
        for iovo, est in enumerate(ovo.estimators_):
            coef[itime, iovo] = est.coef_
    return coef, nfeat, ntime, ncmb


def angle_cross_condition(clfs_a, clfs_b):
    nshfl_a = len(clfs_a)
    coefs_a = [None] * nshfl_a
    for i, clfs in enumerate(clfs_a):
        coefs_a[i] = get_clf_coef(clfs)[0].squeeze()
    coefs_a = np.stack(coefs_a)
    nshfl_b = len(clfs_b)
    coefs_b = [None] * nshfl_b
    for i, clfs in enumerate(clfs_b):
        coefs_b[i] = get_clf_coef(clfs)[0].squeeze()
    coefs_b = np.stack(coefs_b)

    nshfl, ntime = coefs_a.shape[:2]
    d_mean = np.zeros(ntime)
    d_std = np.zeros_like(d_mean)

    for i in range(ntime):
        d = cdist(coefs_a[:, i], coefs_b[:, i], metric=angle)
        d_mean[i] = d.mean()
        d_std[i] = d.std()
    return d_mean, d_std


def angle(a, b):
    return np.degrees(
        np.arccos(np.clip(np.dot(unit_vector(a), unit_vector(b)), -1.0, 1.0))
    )


def unit_vector(x):
    return x / np.linalg.norm(x)


def bin_spikes(datasets, bin_sz):
    time_before = datasets[0].time.data
    time_after = time_before[(bin_sz // 2) :: bin_sz]
    ntrlgrandmax = 0
    nunittotal = 0
    datasets_binned = []
    for ds in datasets:
        this = {}
        for dv in ds.data_vars.keys():
            if "aligned" not in dv:
                continue
            s = ds[dv].data.shape
            this[dv] = xr.DataArray(
                ds[dv].data.reshape((s[:-1] + (-1, bin_sz))).sum(3),
                dims=["unit", "trial", "time"],
                coords={
                    "unit": ds.unit,
                    "trial": ds.trial,
                    "time": time_after,
                },
            )
        ntrlgrandmax = max(ntrlgrandmax, ds["alive"].shape[1])
        nunittotal += ds["alive"].shape[0]
        this = xr.Dataset(this)
        datasets_binned += [this.where(ds["alive"], np.nan, drop=False)]
    nunittotal = np.sum([ds.dims["unit"] for ds in datasets])
    return datasets_binned, ntrlgrandmax, nunittotal


def smooth_spikes(datasets, sd):
    smoothed = process_map(
        functools.partial(_smooth_spikes, sd=sd),
        datasets,
        max_workers=len(datasets),
        desc="smoothing",
    )
    return smoothed


def _smooth_spikes(ds, sd):
    this = {}
    for dv in ds.data_vars.keys():
        if "aligned" not in dv:
            continue
        this[dv] = xr.DataArray(
            gaussian_filter1d(ds[dv].data.astype(float), sd, axis=2),
            dims=["unit", "trial", "time"],
            coords={
                "unit": ds.unit,
                "trial": ds.trial,
                "time": ds.time,
            },
        )
    this["alive"] = ds["alive"]
    this = xr.Dataset(this)
    return this.where(ds["alive"], np.nan, drop=False)


def make_pseudopopulation(
    datasets,
    conditions=None,
    times_of_interest=None,
    selections=None,
    subgroup=None,
    probabilities=None,
    ntrlgrandmax=0,
    nunittotal=0,
):
    # make pseudo-population
    ncnd = len(selections)
    time_coords = get_time_coords(datasets[0], times_of_interest)
    ntime = len(time_coords)
    nalign = sum(["aligned" in x for x in datasets[0].data_vars])
    ntimeall = ntime * nalign
    # pseudopopulation for all alignments
    pp = np.full((ncnd, ntrlgrandmax, nunittotal, ntimeall), np.nan)
    # probabilities for first pass in PseudoTrials
    p = np.zeros((ncnd, ntrlgrandmax, nunittotal))

    iunit = 0
    for ds in datasets:
        if subgroup is not None:
            # get unit names
            units = [x[3] for x in ds["unit"].data]
            # select units whose names are in `subgroup`
            ds = ds.sel(unit=np.in1d(units, subgroup))
        nunit_sess = ds.dims["unit"]
        for icnd, (sel, prob) in enumerate(zip(selections, probabilities)):
            # trial selection from config json (bad eval!)
            sel = eval("".join(sel))
            try:
                # if the current session doesn't have trials with the selected
                # condition (combination), skip it with a warning
                dsview = ds.sel(sel)
                # prune dataset to times of interest
                dsview = eval(times_of_interest)
                ntrial_cnd = dsview.dims["trial"]
                aligned_cat = np.concatenate(
                    (
                        dsview["ccue_aligned"].data.swapaxes(0, 1),
                        dsview["icue_aligned"].data.swapaxes(0, 1),
                        dsview["resp_aligned"].data.swapaxes(0, 1),
                    ),
                    2,
                )
                pp[icnd, :ntrial_cnd, iunit : (iunit + nunit_sess)] = aligned_cat
                # probabilities from config json (this gives heterogeneous
                # probabilities only for mixtures of correct and wrong trials)
                prob = eval(prob)
                p[icnd, :ntrial_cnd, iunit : (iunit + nunit_sess)] = prob[:, None]
            except Exception as e:
                if f'"{sel} not found"' == str(e):
                    warnings.warn(f"{name}, {ds['session'].data[0]}: {e}")
                else:
                    raise e
        iunit += nunit_sess
    return pp, p


def pseudopopulation_realign(pseudopop):
    # process the pseudo-population array
    # rearrange: roll in-drifting neurons so they start at trial 0
    ncnd, _, nunittotal = pseudopop.shape[:3]
    for icnd in range(ncnd):
        rollby = -np.argmax(~np.isnan(pseudopop[icnd]), 0)
        if rollby.ndim != 1:
            # one timepoint suffices
            rollby = rollby[:, 0]
        for iunit in range(nunittotal):
            pseudopop[icnd, :, iunit] = np.roll(
                pseudopop[icnd, :, iunit], rollby[iunit], axis=0
            )
    return pseudopop


def pseudopopulation_slice_trials(pseudopop):
    # slice off the extra dummy trials to save some memory
    ntrlalive = np.sum(~np.isnan(pseudopop), 1)
    if ntrlalive.ndim != 2:
        # one timepoint suffices
        ntrlalive = ntrlalive[..., 0]
    ntrlmax = ntrlalive.max()
    pseudopop = pseudopop[:, :ntrlmax]
    return pseudopop


def pseudopopulation_remove_units_mintrl(pseudopop, trial_probabilities, mintrl):
    # remove units with fewer trials than mintrl
    ntrl = np.sum(trial_probabilities > 0, 1)
    pseudopop = pseudopop[:, :, np.all(ntrl >= mintrl, 0)]
    trial_probabilities = trial_probabilities[:, :, np.all(ntrl >= mintrl, 0)]
    nunit = pseudopop.shape[2]
    # probabilities: re-normalise
    trial_probabilities /= trial_probabilities.sum(1)[:, None, :]
    return pseudopop, trial_probabilities, nunit


def get_pseudotrials(
    datasets_binned,
    cnds,
    times,
    selections,
    subgroup,
    probabilities,
    nalign,
    mintrl,
    npseudo,
    nshuffle,
    ntrlgrandmax,
    nunittotal,
    first_pass,
    pseudo_replacement=True,
    train_fraction=0.75,
    strat_subset=None,
):
    ncnd = len(cnds)
    pp, p = make_pseudopopulation(
        datasets_binned,
        conditions=cnds,
        times_of_interest=times,
        selections=selections,
        subgroup=subgroup,
        probabilities=probabilities,
        ntrlgrandmax=ntrlgrandmax,
        nunittotal=nunittotal,
    )
    # probabilities: mask non-alive trials
    p[np.isnan(pp[..., 0])] = np.nan
    # align pseudopopulation and the trial probabilities so that they all start at
    # the first trial
    pp = pseudopopulation_realign(pp)
    p = pseudopopulation_realign(p)
    _, _, _, ntimeall = pp.shape

    # remove superfluous trials
    pp = pseudopopulation_slice_trials(pp)
    p = pseudopopulation_slice_trials(p)
    p[np.isnan(p)] = 0

    # remove units with fewer than mintrl trials
    pp, p, nunit = pseudopopulation_remove_units_mintrl(pp, p, mintrl)

    # pseudo-trials
    pt = PseudoTrials(
        pp,
        first_pass_prob=p,
        first_pass=first_pass,
        strat_subset=eval(strat_subset),
        random_seed=42,
    )
    X_train = np.zeros((nshuffle, ncnd, npseudo, nunit, ntimeall))
    X_test = np.zeros_like(X_train)
    y_train = np.zeros((nshuffle, ncnd, npseudo))
    y_test = np.zeros_like(y_train)
    for i in trange(nshuffle, desc="getting pseudo-trials"):
        X_train[i], X_test[i], y_train[i], y_test[i] = pt.get_pseudo_trials(
            npseudo=npseudo,
            pseudo_replacement=pseudo_replacement,
            train_fraction=train_fraction,
        )
    return X_train, X_test, y_train, y_test


def plot_total_accuracies(
    scores=None,
    figsize=None,
    time_coords=None,
    clim_ovr=None,
    ylim_ovr=None,
    alignments=None,
    name=None,
    suptitle=None,
    ncnd=None,
    heatmap_offdiagonal=True,
):
    ntime = len(time_coords)
    nalign = len(alignments)

    # plot the accuracies
    if heatmap_offdiagonal:
        fig, axs = plt.subplots(
            nrows=4,
            ncols=4,
            sharex=True,
            sharey="row",
            gridspec_kw={"width_ratios": [20, 20, 20, 1]},
            figsize=figsize,
        )
    else:
        fig, axs = plt.subplots(
            nrows=2,
            ncols=4,
            sharex=True,
            sharey="row",
            gridspec_kw={"width_ratios": [20, 20, 20, 1]},
            figsize=figsize * np.array([1, 0.5]),
        )

    imaxs = axs[1:]
    for i_al in range(nalign):
        ax = axs[0, i_al]
        idx_i = np.arange((i_al * ntime), ((i_al + 1) * ntime))
        y = scores[:, idx_i[:, None], idx_i[None, :]]
        m = np.diag(np.nanmean(y, 0))
        s = np.diag(np.nanstd(y, 0))
        ax.fill_between(time_coords, m + s, m - s, alpha=0.2)
        ax.plot(time_coords, m)
        ax.set_ylim(ylim_ovr)
        for j_al in range(nalign):
            if heatmap_offdiagonal:
                ax = imaxs[i_al, j_al]
            else:
                if j_al != i_al:
                    continue
                ax = imaxs[0, i_al]

            im = ax.pcolormesh(
                time_coords,
                time_coords,
                np.nanmean(
                    scores[
                        :,
                        idx_i,
                        (j_al * ntime) : ((j_al + 1) * ntime),
                    ],
                    0,
                ),
                shading="auto",
                vmin=clim_ovr[0],
                vmax=clim_ovr[1],
                rasterized=True,
                cmap="viridis",
            )
            ax.yaxis.set_inverted(True)
            ax.axvline(0, ls="--", color="white", alpha=0.6)
            ax.axhline(0, ls="--", color="white", alpha=0.6)
            ax.axline((0, 0), slope=1, color="white", alpha=0.5, ls=":")
    for ax, ep in zip(axs[0], alignments):
        ax.set_title(ep)
        ax.axhline(1 / ncnd, color="tab:grey", ls="--")
        ax.axvline(0, color="tab:grey", ls="--", alpha=0.3)
    axs[0, 0].set_ylabel("accuracy")
    axs[0, 0].axvline(100, color="tab:grey", ls="--", alpha=0.3)
    for ax, ep in zip(imaxs[-1, :], alignments):
        ax.set_xlabel(f"tested at {ep}")
    if heatmap_offdiagonal:
        for ax, ep in zip(imaxs[:, 0], alignments):
            ax.set_ylabel(f"trained at {ep}")
    else:
        imaxs[0, 0].set_ylabel("trained at")
    for ax in imaxs[:2, :].flatten():
        if heatmap_offdiagonal:
            ax.xaxis.set_visible(False)
    for ax in imaxs[:, 1:].flatten():
        ax.yaxis.set_visible(False)
    gs = axs[0, 0].get_gridspec()
    # delete underlying axes
    for ax in axs[:, -1]:
        ax.remove()
    cax = fig.add_subplot(gs[1:, -1])
    cb = plt.colorbar(im, cax=cax)
    cb.set_label("accuracy")
    fig.suptitle(suptitle)
    fig.tight_layout(h_pad=0.3, w_pad=0.4, pad=0.5)
    return fig


def plot_1v1_accuracies(
    scores_ovo,
    figsize=None,
    alignments=None,
    time_coords=None,
    combinations=None,
    suptitle=None,
    name=None,
    ylim=None,
):
    ntime = len(time_coords)

    fig, axs = plt.subplots(
        nrows=4,
        ncols=4,
        sharex=True,
        sharey="row",
        gridspec_kw={"width_ratios": [20, 20, 20, 1]},
        figsize=figsize,
    )
    imaxs = axs[1:]
    for ial, algn in enumerate(alignments):
        idxtime = np.arange(ntime * ial, ntime * (ial + 1))[None, :]
        y = np.diagonal(scores_ovo[:, :, idxtime, idxtime.T].mean(0), axis1=1, axis2=2)
        ax = axs[0, ial]
        ax.plot(time_coords, y.T)
        ax.set_title(algn + " aligned")
        for iovo, ovo in enumerate(combinations):
            ax = imaxs[iovo, ial]
            im = ax.pcolormesh(
                time_coords,
                time_coords,
                scores_ovo[:, iovo, idxtime, idxtime.T].mean(0),
                shading="auto",
                vmin=0.5,
                vmax=0.8,
                rasterized=True,
                cmap="viridis",
            )
            ax.set_ylabel(
                " vs ".join(ovo) + "\ntrained at",
                bbox={
                    "fc": plt.get_cmap("tab10")(iovo),
                    "ec": "none",
                    "alpha": 0.5,
                    "boxstyle": "round,pad=0",
                },
            )
            ax.axvline(0, ls="--", color="white", alpha=0.6)
            ax.axhline(0, ls="--", color="white", alpha=0.6)
            ax.axline((0, 0), slope=1, color="white", alpha=0.5, ls=":")
            ax.set_xlabel("tested at")
            ax.yaxis.set_inverted(True)
    for ax, ep in zip(axs[0], ["ctx", "ins", "rsp"]):
        ax.set_title(ep)
        ax.axhline(0.5, color="tab:grey", ls="--")
        ax.axvline(0, color="tab:grey", ls="--", alpha=0.3)
    axs[0, 0].set_ylabel("accuracy")
    axs[0, 0].axvline(100, color="tab:grey", ls="--", alpha=0.3)
    axs[0, 0].set_ylim(ylim)
    for ax in imaxs[:2, :].flatten():
        ax.xaxis.set_visible(False)
    for ax in imaxs[:, 1:].flatten():
        ax.yaxis.set_visible(False)
    gs = axs[0, 0].get_gridspec()
    # delete underlying axes
    for ax in axs[:, -1]:
        ax.remove()
    cax = fig.add_subplot(gs[1:, -1])
    cb = plt.colorbar(im, cax=cax)
    cb.set_label("accuracy")
    fig.suptitle(suptitle)
    fig.tight_layout(h_pad=0.3, w_pad=0.4, pad=0.5)
    return fig


def plot_1v1_distances_line(
    d_mean,
    combinations=None,
    figsize=None,
    alignments=None,
    time_coords=None,
    name=None,
    itrain=None,
):
    ntime = len(time_coords)
    ncmb = len(combinations)
    fig, axs = plt.subplots(
        nrows=ncmb,
        ncols=3,
        sharey=True,
        sharex=True,
        figsize=figsize,
    )
    if axs.ndim == 1:
        axs = axs[None, :]
    for iovo, ovo in enumerate(combinations):
        if itrain is None:
            y = np.diagonal(d_mean[iovo], axis1=0, axis2=1).T
            suptitle_ = "\n".join(
                (
                    suptitle,
                    "mean distance to hyperplane; "
                    "clfs trained and tested at same timepoint",
                )
            )
            savefig_path = savepath.joinpath(f"distance_ovo_sametp_{name}")
        if isinstance(itrain, int):
            y = d_mean[iovo, itrain]
            suptitle_ = "\n".join(
                (
                    suptitle,
                    "mean distance to hyperplane; clfs trained at ctx "
                    f"{time_coords[itrain]}",
                )
            )
            savefig_path = savepath.joinpath(f"distance_ovo_against{itrain}_{name}")
        for ial, algn in enumerate(alignments):
            idxtime = np.arange(ntime * ial, ntime * (ial + 1))
            ax = axs[iovo, ial]
            ax.set_prop_cycle(color=plt.get_cmap("tab10")([7, 0, 1]))
            ax.plot(time_coords, y[idxtime])
            ax.set_title(algn + " aligned")
            ax.axvline(0, ls="--", color="tab:grey", alpha=0.2)
            if ial > 0:
                continue
            ax.set_ylabel(
                " vs ".join(ovo) + "\ndistance",
                bbox={
                    "fc": plt.get_cmap("tab10")(iovo),
                    "ec": "none",
                    "alpha": 0.5,
                    "boxstyle": "round,pad=0",
                },
            )
    for ax in axs[:, 0].flatten():
        ax.axvline(100, color="tab:grey", ls="--", alpha=0.3)
    for ax in axs[1:].flatten():
        ax.set_title(None)

    fig.suptitle(suptitle_)
    fig.tight_layout(h_pad=0.3, w_pad=0.4, pad=0.5)
    savefig(fig, savefig_path)


def plot_hyperplane_angles(
    angles_cross,
    figsize=None,
    combinations=None,
    alignments=None,
    suptitle=None,
    name=None,
):
    fig, axs = plt.subplots(
        nrows=ncmb,
        ncols=4,
        sharex=True,
        sharey="row",
        gridspec_kw={"width_ratios": [20, 20, 20, 1]},
        figsize=figsize,
    )
    cmap = plt.get_cmap("tab10")
    if axs.ndim == 1:
        axs = axs[None, :]
    for ial, algn in enumerate(alignments):
        idxtime = np.arange(ntime * ial, ntime * (ial + 1))[None, :]
        for iovo, ovo in enumerate(combinations):
            ax = axs[iovo, ial]
            im = ax.pcolormesh(
                time_coords,
                time_coords,
                angles_cross[:, idxtime, idxtime.T, iovo].mean(0),
                shading="auto",
                vmin=55,
                vmax=85,
                cmap="plasma",
                rasterized=True,
            )
            ax.set_ylabel(
                ovo,
                bbox={
                    "fc": cmap(iovo),
                    "ec": "none",
                    "alpha": 0.5,
                    "boxstyle": "round,pad=0",
                },
            )
            ax.axvline(0, ls="--", color="white", alpha=0.6)
            ax.axhline(0, ls="--", color="white", alpha=0.6)
            ax.axline((0, 0), slope=1, color="white", alpha=0.5, ls=":")
            ax.yaxis.set_inverted(True)
            ax.set_title(algn)
    for ax in axs[:2, :].flatten():
        ax.xaxis.set_visible(False)
    for ax in axs[:, 1:].flatten():
        ax.yaxis.set_visible(False)
    for ax in axs[1:].flatten():
        ax.set_title(None)
    gs = axs[0, 0].get_gridspec()
    # delete underlying axes
    for ax in axs[:, -1]:
        ax.remove()
    cax = fig.add_subplot(gs[:, -1])
    cb = plt.colorbar(im, cax=cax)
    cb.set_label("hyperplane angle [deg]")
    fig.suptitle(
        "\n".join((suptitle, "hyperplane angles, clfs for context cue information"))
    )
    fig.tight_layout(h_pad=0.3, w_pad=0.4, pad=0.5)
    savefig(fig, savepath.joinpath(f"angles_ovo_{name}"))


def dump_results(filename, variable_to_dump):
    if filename.suffix != ".pkl":
        filename = filename.with_suffix(".pkl")
    if Path(filename).exists():
        with open(filename, "rb") as f:
            tmp = pickle.load(f)
    else:
        tmp = {}
    if isinstance(variable_to_dump, dict):
        for k, v in variable_to_dump.items():
            tmp[k] = v
    else:
        tmp = variable_to_dump
    with open(filename, "wb") as f:
        pickle.dump(tmp, f)


def load_config_preprocess(
    mintrl=5, npseudo=50, nshuffle=100, smooth_sd=50, bin_sz=25, region=None, loo=False
):
    counts = {}
    dumpnames = {}
    # pipeline template
    pipeline = make_pipeline(
        StandardScaler(),
        OneVsOneClassifier(
            LinearSVC(
                penalty="l2",
                loss="hinge",
                tol=1e-5,
                C=100,
                max_iter=10000,
            ),
        ),
    )
    clf_str = "LinearSVCL2"
    pseu_str = f"pseudo{npseudo}"
    loo_str = ""
    if loo:
        loo_str = "loo"
    savepath = Path("/").joinpath(
        "mnt",
        "office_share",
        "DANIEL",
        "MICE_DATA",
        "analysis_neuro",
        "_".join(
            (
                "220203_svm",
                f"bsz{bin_sz}",
                f"smo{smooth_sd}",
                clf_str,
                pseu_str,
                loo_str,
            )
        ),
        "_".join(region),
    )
    savepath.mkdir(exist_ok=True, parents=True)

    dumpnames["clf"] = "_".join(
        ("clf_pl_1_1200", f"bsz{bin_sz}", f"smo{smooth_sd}", clf_str, pseu_str, loo_str)
    )
    dumpnames["score"] = "_".join(
        (
            "scores_pl_1_1200",
            f"bsz{bin_sz}",
            f"smo{smooth_sd}",
            clf_str,
            pseu_str,
            loo_str,
        )
    )
    dumpnames["score1v1"] = "_".join(
        (
            "scores_ovo_pl_1_1200",
            f"bsz{bin_sz}",
            f"smo{smooth_sd}",
            clf_str,
            pseu_str,
            loo_str,
        )
    )

    ## "significantly" coding cells
    # context cue during context epoch (0, 600)
    ctc_sig = get_significant_units(  # noqa F841
        "/home/daniel/units_ball/omega2/ctc.pkl",
        time=np.arange(600),
        minrun=25,
        alpha=0.01,
        factor="ctc",
    )
    # instruction cue during instruction epoch (0, 200) in prep trials
    insprep_sig = get_significant_units(  # noqa F841
        "/home/daniel/units_ball/omega2/ins_prep.pkl",
        time=np.arange(200),
        minrun=25,
        alpha=0.01,
        factor="ins",
    )
    # instruction cue during instruction epoch (0, 200) in defr trials
    insdefr_sig = get_significant_units(  # noqa F841
        "/home/daniel/units_ball/omega2/ins_defr.pkl",
        time=np.arange(200),
        minrun=25,
        alpha=0.01,
        factor="ins",
    )
    inssig = get_significant_units(  # noqa F841
        "/home/daniel/units_ball/omega2/ins.pkl",
        time=np.arange(200),
        minrun=25,
        alpha=0.01,
        factor="ins",
    )
    # baseline predictive units
    bl_predictive = [  # noqa F841
        "A30_170425_ks_110",
        "A30_170425_ks_1202",
        "A30_170425_ks_128",
        "A30_170425_ks_238",
        "A30_170425_ks_272",
        "A30_170425_ks_358",
        "A30_170425_ks_377",
        "A30_170425_ks_650",
        "T12_170914_ks_523",
        "T12_170914_ks_550",
        "T12_170914_ks_570",
        "T12_170914_ks_573",
    ]

    alignments = ["ctxcue", "instrc", "thrshX"]
    counts["align"] = len(alignments)

    conditions = pd.read_json(
        "/home/daniel/git/misc/svm/conditions.json", orient="index"
    )
    for n, s in conditions["subgroup"].items():
        conditions.loc[n, "subgroup"] = eval(s)
    conditions = conditions.replace({np.nan: None})

    # load the datasets
    datasets = load_datasets(
        mintrl=mintrl,
        region=region,
        session_criteria={"min_cnd_performance_nomiss": 0.5, "min_cnd_ncorrect": 5},
    )
    # for the filenames below `region` should be a string
    region = "_".join(region)

    # smooth with gaussian 25 ms sd
    datasets = smooth_spikes(datasets, smooth_sd)

    # bin spikes to 25 ms / samples
    datasets_binned, counts["trlgrandmax"], counts["unittotal"] = bin_spikes(
        datasets, bin_sz=bin_sz
    )

    # figure dimensions for different number of combinations
    figsizes_cmb = {
        1: [[5.79, 7.23], [5.79, 7.23], [5.79, 2.4], [5.79, 2.4]],
        3: [[5.79, 7.23], [5.79, 7.23], [5.79, 6], [5.79, 5.41]],
    }
    return (
        conditions,
        datasets_binned,
        alignments,
        counts,
        pipeline,
        figsizes_cmb,
        savepath,
        dumpnames,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--region", type=str, nargs="*", required=True)
    args = parser.parse_args()
    region = args.region

    mintrl = 5
    nshuffle = 100
    npseudo = 50
    # use replacement for pseudotrial construction?
    # If True: units with less then npseudo trials are guaranteed to duplicate trials
    # If False: only a random subset is chose, without duplication. Only works if
    #   mintrl == npseudo
    pseudo_replacement = True
    loo = False  # leave-one-out accuracy
    train_fraction = 0.75
    if loo:
        train_fraction = 1.0
    smooth_sd = 50
    bin_sz = 25
    (
        comparisons,
        datasets_binned,
        alignments,
        counts,
        pipeline,
        figsizes_cmb,
        savepath,
        dumpnames,
    ) = load_config_preprocess(
        mintrl=mintrl,
        nshuffle=nshuffle,
        npseudo=npseudo,
        smooth_sd=smooth_sd,
        bin_sz=bin_sz,
        region=region,
        loo=loo,
    )
    region = "_".join(region)
    nalign = len(alignments)
    # TODO dict counts
    coi = ["lrd_strat", "lrp_strat"]
    for name, v in comparisons.loc[coi].iterrows():
        print(name)
        (
            _,
            selections,
            probabilities,
            first_pass,
            subgroup,
            cnds,
            times,
            suptitle,
            clim_ovr,
            ylim_ovr,
            ylim_ovo,
            strat_subset,
        ) = v
        ncnd = len(cnds)
        combinations = list(itertools.combinations(cnds, 2))
        ncmb = len(combinations)
        figsizes = figsizes_cmb[ncmb]
        time_coords = get_time_coords(datasets_binned[0], times)
        X_train, X_test, y_train, y_test = get_pseudotrials(
            datasets_binned,
            cnds,
            times,
            selections,
            subgroup,
            probabilities,
            nalign,
            mintrl,
            npseudo,
            nshuffle,
            counts["trlgrandmax"],
            counts["unittotal"],
            first_pass,
            pseudo_replacement=pseudo_replacement,
            train_fraction=train_fraction,
            strat_subset=strat_subset,
        )
        ntimeall = X_train.shape[-1]
        ntime = ntimeall // nalign
        nunit = X_train.shape[-2]

        # train on individual time points, test everywhere
        fun = functools.partial(fit, pipeline=pipeline)
        if loo:
            clfs = []
            for i in range(npseudo):
                itrain = np.ones(npseudo, dtype=bool)
                itrain[i] = False
                clfs.append(
                    process_map(
                        fun,
                        X_train[:, :, itrain].reshape((nshuffle, -1, nunit, ntimeall)),
                        y_train[:, :, itrain].reshape((nshuffle, -1)),
                        total=nshuffle,
                        desc="fitting SVMs (loo)",
                    )
                )
        else:
            clfs = process_map(
                fun,
                X_train.reshape((nshuffle, -1, nunit, ntimeall)),
                y_train.reshape((nshuffle, -1)),
                total=nshuffle,
                desc="fitting SVMs",
            )
        clfs = np.stack(clfs)
        dump_results(
            datapath.joinpath("_".join((dumpnames["clf"], name, region))), clfs
        )

        if loo:
            rez = []
            for i in range(npseudo):
                rez.append(
                    process_map(
                        score_classifiers,
                        X_train[:, :, i],
                        y_train[:, :, i],
                        clfs[i],
                        total=nshuffle,
                        desc="scoring svms loo",
                        max_workers=10,
                    )
                )
            scores = []
            scores_ovo = []
            for rz in rez:
                sc = []
                scovo = []
                for stot, s1v1 in rz:
                    sc.append(stot)
                    scovo.append(s1v1)
                scores.append(sc)
                scores_ovo.append(scovo)
            scores = np.stack(scores).mean(0)
            scores_ovo = np.stack(scores_ovo).mean(0)
        else:
            rez = process_map(
                score_classifiers,
                X_test.reshape((nshuffle, -1, nunit, ntimeall)),
                y_test.reshape((nshuffle, -1)),
                clfs,
                total=nshuffle,
                desc="scoring svms",
                max_workers=10,
            )
            scores = []
            scores_ovo = []
            for stot, s1v1 in rez:
                scores.append(stot)
                scores_ovo.append(s1v1)
            scores = np.stack(scores)
            scores_ovo = np.stack(scores_ovo)
        dump_results(
            datapath.joinpath("_".join((dumpnames["score"], name, region))), scores
        )

        # Plot total accuracies. In case of only two conditions this is the only type
        # of accuracy. In case of more than two conditions, this is the total accuracy
        # across the one-vs-one classifiers
        fig = plot_total_accuracies(
            scores=scores,
            figsize=figsizes[0],
            time_coords=time_coords,
            clim_ovr=clim_ovr,
            ylim_ovr=ylim_ovr,
            alignments=alignments,
            name=name,
            suptitle=suptitle,
            ncnd=ncnd,
            heatmap_offdiagonal=False,
        )
        savefig(fig, savepath.joinpath(f"accuracy_total_{name}"))
        plt.close(fig)
        # Plot 1v1 accuracies for cases when number of conditions is more than two
        if ncnd > 2:
            dump_results(
                datapath.joinpath("_".join((dumpnames["score1v1"], name, region))),
                scores_ovo,
            )

            fig = plot_1v1_accuracies(
                scores_ovo,
                figsize=figsizes[1],
                alignments=alignments,
                time_coords=time_coords,
                combinations=combinations,
                suptitle=suptitle,
                name=name,
                ylim=ylim_ovo,
            )
            savefig(fig, savepath.joinpath(f"accuracy_ovo_{name}"))
            plt.close(fig)

        # one-vs-one distances from the hyperplane
        # (this takes surprisingly long)
        distances = [None] * nshuffle
        for ishfl in trange(nshuffle, desc="calculating distances"):
            distances[ishfl] = ovo_distance_cross_temp(
                clfs[ishfl], X_test[ishfl].reshape((ncnd * npseudo, nunit, ntimeall))
            )
        distances = np.stack(distances)
        d_mean = np.mean(
            distances.reshape((nshuffle, ncmb, ntimeall, ntimeall, ncnd, npseudo)),
            axis=(0, 5),
        )
        # distances per ovo classifier, per condition combination
        #   same timepoint for train and test
        plot_1v1_distances_line(
            d_mean,
            combinations=combinations,
            figsize=figsizes[2],
            alignments=alignments,
            time_coords=time_coords,
            name=name,
        )
        # distances per ovo classifier, per condition combination
        #   selected time point for training
        plot_1v1_distances_line(
            d_mean,
            combinations=combinations,
            figsize=figsizes[2],
            alignments=alignments,
            time_coords=time_coords,
            name=name,
            itrain=16,
        )

        # hyperplane angles
        #   within binary classification, across times: matrix
        #   within times, across binary classifications
        angles_cross = [None] * nshuffle
        for ishfl in range(nshuffle):
            angles_cross[ishfl] = angle_cross_temp(clfs[ishfl])
        angles_cross = np.stack(angles_cross)
        plot_hyperplane_angles(
            angles_cross=angles_cross,
            figsize=figsizes[3],
            combinations=combinations,
            alignments=alignments,
            suptitle=suptitle,
            name=name,
        )
        savefig(fig, savepath.joinpath(f"angles_ovo_{name}"))
        plt.close(fig)

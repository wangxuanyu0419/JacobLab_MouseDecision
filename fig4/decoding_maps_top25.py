"""Decoding pipeline that produced the stored cross-temporal accuracy maps used
by Fig. 4 panels e/i/m/q/u/y and f/j/n/r/v/z (`maps_top25_{region}_{SC}.npz`).

Left-vs-right choice decoder (`dSCA_svm.ipynb` cell 22, unchanged): per group
of 25 dominant units (one SC of one region), StandardScaler + one-vs-one
LinearSVC (hinge loss, tol 1e-3, C=1, max_iter=10000), trained and tested on
pseudo-trials built from 50-ms-binned spike counts (case "lrp_strat", no
smoothing, 50 pseudo-trials/class, 0.75 train fraction, pseudo-trial
replacement, 100 resamples, PseudoTrials random_seed=42), 3 alignments
(context cue, instruction, threshold-crossing) x 24 time bins = a 72 x 72
train x test accuracy matrix per resample. The only addition to the
original pipeline is seeding the global numpy RNG before each fit, because
liblinear draws its internal seed from it and the original notebook left it
unseeded.

This module documents how the stored maps were produced; it is not executed
to generate the release's source-data CSVs (those are read back from the
already-computed, stored `.npz` files -- see `export_source_data.py`),
because re-running it is a lengthy, resample-based computation.
"""
import json
import pickle
import time
from pathlib import Path

import numpy as np
import pandas as pd

from misc.svm.svm import bin_spikes, get_pseudotrials, fit, score_classifiers, get_time_coords
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.multiclass import OneVsOneClassifier
from sklearn.svm import LinearSVC

REGIONS, SCS = ("PL", "MD"), ("SC1", "SC2", "SC3")
MINTRL, ALIGN_END, BIN_SZ, NSHUFFLE, NPSEUDO = 5, 1200, 50, 100, 50
TRAIN_FRACTION, PSEUDO_REPLACEMENT = 0.75, True
CASE = "lrp_strat"
ALIGNMENTS = ["ctxcue", "instrc", "thrshX"]


def window_idx(time_coords):
    """ROI used for the generalization-index summary: train at context cue
    0-200 ms (rows), test at instruction 0-200 ms (columns)."""
    tcc = np.concatenate([time_coords] * 3)
    a = np.arange(len(tcc))
    tx = np.where((tcc >= 0) & (tcc <= 200) & (a >= 24) & (a < 48))[0]
    ty = np.where((tcc >= 0) & (tcc <= 200) & (a >= 0) & (a < 24))[0]
    return ty.min(), ty.max(), tx.min(), tx.max()


def run_group(binned_data, trlgrandmax, unittotal, conditions, subgroup, out_npz_path):
    """Fit and score the decoder for one (region, SC) top-25 group; writes the
    mean map, per-resample GA, and metadata to `out_npz_path`."""
    (_, selections, probabilities, first_pass, sg, cnds, times, suptitle, clim_ovr,
     ylim_ovr, ylim_ovo, strat_subset) = conditions.loc[CASE]
    time_coords = get_time_coords(binned_data[0], times)
    X_train, X_test, y_train, y_test = get_pseudotrials(
        binned_data, cnds, times, selections, subgroup, probabilities, len(ALIGNMENTS),
        MINTRL, NPSEUDO, NSHUFFLE, trlgrandmax, unittotal, first_pass,
        pseudo_replacement=PSEUDO_REPLACEMENT, train_fraction=TRAIN_FRACTION, strat_subset=strat_subset,
    )
    pipeline = make_pipeline(StandardScaler(), OneVsOneClassifier(
        LinearSVC(penalty="l2", loss="hinge", tol=1e-3, C=1, max_iter=10000)))
    nunit = X_train.shape[-2]
    ntimeall = X_train.shape[-1]
    np.random.seed(42)
    clfs = np.stack([fit(X_train.reshape((NSHUFFLE, -1, nunit, ntimeall))[i],
                          y_train.reshape((NSHUFFLE, -1))[i], pipeline=pipeline) for i in range(NSHUFFLE)])
    scores = np.stack([score_classifiers(X_test.reshape((NSHUFFLE, -1, nunit, ntimeall))[i],
                                          y_test.reshape((NSHUFFLE, -1))[i], clfs[i])[0] for i in range(NSHUFFLE)])
    y0, y1, x0, x1 = window_idx(time_coords)
    ga = np.nanmean(scores[:, y0:y1 + 1, x0:x1 + 1], axis=(1, 2))
    np.savez(out_npz_path, mean_map=np.nanmean(scores, 0), sd_diag=np.diag(np.nanstd(scores, 0)),
             time_coords=time_coords, ga_resamples=ga, nunit=nunit, nreq=len(subgroup),
             names=np.array(subgroup), win=np.array([y0, y1, x0, x1]))

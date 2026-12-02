"""Null A (training-label shuffle) for the Fig 3k generalisation accuracy (GA) - shared helpers.

Reproduces CrosstemporalDecoding.ipynb cells 20-29 restricted to the block needed for GA:
  per permutation, for each of the 100 train/test resamples i:  y_shuff[i] = permuted class labels of the TRAINING pseudo-trials
  (np.random.shuffle(y_shuff[i])), classifiers refit on the shuffled labels, scored on the unpermuted held-out test pseudo-trials.
GA (ShoulderStats.ipynb c18) = mean over the (context-aligned 0-200 ms train bins) x (instruction-aligned 0-200 ms test bins) block,
averaged over the 100 resamples (null map = mean over the 100 shuffles).
"""
import os, sys
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
sys.dont_write_bytecode = True
import pickle, time, warnings
warnings.filterwarnings("ignore")
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
SHARED = HERE.parent / "src" / "shared"
sys.path.insert(0, str(SHARED))
import decoding_engine as E
from sklearn.base import clone
from misc.svm.svm import cross_temporal_scores

CACHE = Path("/mnt/storage/xuanyu/rebuttal_cache/nullA")
NSHUF, NPSEUDO, TRAINFRAC, SEED = 100, 50, 0.75, 42
OBSERVED = {("PL", "lrp"): 0.5283, ("PL", "lrd"): 0.5299, ("MD", "lrp"): 0.5074, ("MD", "lrd"): 0.5120}
PANELS = [("PL", "lrp"), ("PL", "lrd"), ("MD", "lrp"), ("MD", "lrd")]


def build(region, case):
    """pseudo-population for Fig 3k (pool B, smooth sd 50 ms, 25 ms bins) -> pp, cfg"""
    binned, trlmax, unittot = E.load_binned(region, "fig3")
    pp, ut, cfg = E.prepare(binned, trlmax, unittot, case)
    return pp, cfg


def pseudo_trials(pp, cfg, seed=SEED, nshuf=NSHUF):
    """The 100 train/test pseudo-trial sets of the original pipeline (PseudoTrials, random_seed 42), restricted to the ROI bins
    (ctx 0-200 ms = 8 train bins, instruction 0-200 ms = 8 test bins). Returns Xtr (nshuf, n, nunit, 8), Xte (nshuf, n, nunit, 8), ytr, yte (nshuf, n)."""
    tr, te, nt = E.roi_idx("fig3")
    ppr = pp[..., np.concatenate([tr, te])]
    k = len(tr)
    pt = E.sampler(ppr, cfg, seed)
    nunit = pp.shape[2]
    Xtr, Xte, ytr, yte = [], [], [], []
    for s in range(nshuf):
        a, b, c, d = pt.get_pseudo_trials(npseudo=NPSEUDO, pseudo_replacement=True, train_fraction=TRAINFRAC)
        Xtr.append(a.reshape((-1, nunit, 2 * k))[..., :k]); Xte.append(b.reshape((-1, nunit, 2 * k))[..., k:])
        ytr.append(c.reshape(-1)); yte.append(d.reshape(-1))
    return np.stack(Xtr), np.stack(Xte), np.stack(ytr), np.stack(yte)


def ga_block(Xtr, ytr, Xte, yte, perm_seed=None, pipe=None, lib_seed=None):
    """Return (n_resamples, ntrain, ntest) accuracy block. perm_seed=None -> observed (true labels);
    otherwise labels of the training pseudo-trials of each resample are permuted (np.random.shuffle semantics, RandomState(perm_seed))."""
    pipe = pipe or E.make_pipe("fig3")
    rng = None if perm_seed is None else np.random.RandomState(perm_seed)
    if perm_seed is not None:
        np.random.seed((perm_seed if lib_seed is None else lib_seed) % (2 ** 32 - 1))      # liblinear draws its internal seed from the global RNG (random_state=None)
    ns, k = Xtr.shape[0], Xtr.shape[-1]
    out = np.zeros((ns, k, Xte.shape[-1]))
    for s in range(ns):
        y = ytr[s].copy()
        if rng is not None:
            rng.shuffle(y)
        for i in range(k):
            pf = clone(pipe); pf.fit(Xtr[s][..., i], y)
            out[s, i], _ = cross_temporal_scores(pf, Xte[s], yte[s])
    return out

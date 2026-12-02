"""Training-label-shuffle null test ("null A") for the top-25 dominant-SC
decoding groups shown in Fig. S6 (black null bars) and used for the
generalization-accuracy (GA) significance stars.

Pipeline (same decoder as the main Fig. 4 maps, `fig4/decoding_maps_top25.py`,
reused via the shared `decoding_engine` helper): StandardScaler + one-vs-one
LinearSVC, 50-ms bins, case "lrp_strat", 100 pseudo-trial resamples
(PseudoTrials random_seed=42), reduced to the generalization-accuracy window
(context cue 0-200 ms x instruction 0-200 ms, 4x4 bins). For each of 1000
permutations the training pseudo-trial *labels* are shuffled (class counts
kept, `numpy.random.RandomState(seed).shuffle`) before refitting; the
held-out test set is always scored with its true labels. Observed GA = the
same reduction with true (unshuffled) training labels.

One-sided p-value: p = (#(null_GA >= observed_GA) + 1) / (n_permutations + 1).

Groups: dSCA unit *names* (SC1-3 = the 25 units with the largest
|loading - mean(loading)| of that SC, from `fig4/top25_loadings.py`; "ns" =
dSCA units in none of the three top-25 sets). This script documents and can
resume the originally run permutations; it is not re-executed to build the
release's source-data CSVs -- those are read back from the already-computed,
stored permutation results (see `export_source_data.py`, which reads
`obs_top25_*.npy`, `topN_nullA_summary_top25.csv` and
`topN_nullA_ga_permutations.csv`).

Usage (as originally run): `python ga_null_permutation.py REGION GROUP N_PERM [N_PROC]`
"""
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.base import clone

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src" / "shared"))
import decoding_engine as E  # noqa: E402
from misc.svm.svm import cross_temporal_scores  # noqa: E402

REGIONS, GROUPS = ("PL", "MD"), ("SC1", "SC2", "SC3", "ns")
CASE, CFGNAME = "lrp_strat", "fig4"
NSHUF, NPSEUDO, TRAIN_FRACTION, SEED = 100, 50, 0.75, 42


def seed_base(region, group):
    """Deterministic, non-overlapping permutation-seed block per (region, group)."""
    return 50_000_000 + 1_000_000 * (REGIONS.index(region) * 4 + GROUPS.index(group))


def pseudo_trials(pp, cfg, seed=SEED, nshuf=NSHUF):
    """The 100 train/test pseudo-trial sets (PseudoTrials, random_seed=42),
    restricted to the generalization-accuracy ROI bins (context cue 0-200 ms,
    instruction 0-200 ms)."""
    tr, te, nt = E.roi_idx(CFGNAME)
    ppr = pp[..., np.concatenate([tr, te])]
    k = len(tr)
    pt = E.sampler(ppr, cfg, seed)
    nunit = pp.shape[2]
    Xtr, Xte, ytr, yte = [], [], [], []
    for _ in range(nshuf):
        a, b, lab_tr, lab_te = pt.get_pseudo_trials(npseudo=NPSEUDO, pseudo_replacement=True, train_fraction=TRAIN_FRACTION)
        Xtr.append(a.reshape((-1, nunit, 2 * k))[..., :k])
        Xte.append(b.reshape((-1, nunit, 2 * k))[..., k:])
        ytr.append(lab_tr.reshape(-1))
        yte.append(lab_te.reshape(-1))
    return np.stack(Xtr), np.stack(Xte), np.stack(ytr), np.stack(yte)


def ga_block(Xtr, ytr, Xte, yte, perm_seed=None, pipe=None):
    """(n_resamples, 4, 4) accuracy block. `perm_seed=None` -> observed (true
    labels); otherwise the training-pseudo-trial labels of every resample are
    shuffled with `RandomState(perm_seed)` before the classifier is refit."""
    pipe = pipe or E.make_pipe(CFGNAME)
    rng = None if perm_seed is None else np.random.RandomState(perm_seed)
    np.random.seed(SEED if perm_seed is None else perm_seed % (2 ** 32 - 1))  # liblinear draws its seed from the global RNG
    ns, k = Xtr.shape[0], Xtr.shape[-1]
    out = np.zeros((ns, k, Xte.shape[-1]))
    for s in range(ns):
        y = ytr[s].copy()
        if rng is not None:
            rng.shuffle(y)
        for i in range(k):
            pf = clone(pipe)
            pf.fit(Xtr[s][..., i], y)
            out[s, i], _ = cross_temporal_scores(pf, Xte[s], yte[s])
    return out


def group_names(region, dsca_names, top25_sets):
    """SC1-3 = top25_sets[k]; ns = dSCA units of this region in no SC1-3 set."""
    g = {f"SC{k + 1}": np.asarray(top25_sets[k]) for k in range(3)}
    dominant = set().union(*[set(v) for v in g.values()])
    g["ns"] = np.array([n for n in dsca_names if n not in dominant])
    return g


def run(region, group, names, n_perm, n_proc=16):
    """Observed GA (true labels) and `n_perm` null-A permutation GA values for
    one group of units."""
    from multiprocessing import Pool
    binned, trlmax, unittot = E.load_binned(region, CFGNAME)
    pp, ut, cfg = E.prepare(binned, trlmax, unittot, CASE, units=names)
    Xtr, Xte, ytr, yte = pseudo_trials(pp, cfg)
    obs_resamples = ga_block(Xtr, ytr, Xte, yte).mean(axis=(1, 2))

    base = seed_base(region, group)

    def one(seed):
        return int(seed), ga_block(Xtr, ytr, Xte, yte, perm_seed=int(seed)).mean(axis=(1, 2))

    with Pool(n_proc) as pool:
        perm_results = dict(pool.imap_unordered(one, [base + k for k in range(n_perm)], chunksize=1))
    null = np.array([v.mean() for v in perm_results.values()])
    obs = float(obs_resamples.mean())
    p_one_sided = ((null >= obs).sum() + 1) / (n_perm + 1)
    return dict(region=region, group=group, n_units=int(pp.shape[2]), obs_GA=obs, obs_sem=float(obs_resamples.std(ddof=1) / np.sqrt(len(obs_resamples))),
                null_mean=float(null.mean()), null_sd=float(null.std(ddof=1)),
                null_p2_5=float(np.percentile(null, 2.5)), null_p97_5=float(np.percentile(null, 97.5)),
                p_one_sided=float(p_one_sided), n_perm=n_perm)

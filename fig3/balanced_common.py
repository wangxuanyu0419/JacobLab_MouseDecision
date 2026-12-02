"""Number-balanced PL for the Fig 3k plan GA with null A (training-label shuffle) - helpers
PL (630 units) is randomly subsampled to N_BAL = 422 units (= n MD units). Everything else = nullA_trainlabel (nullA_common.py, imported unchanged):
the 100 train/test pseudo-trial sets of the original pipeline (PseudoTrials, seed 42) are generated for all 630 PL units, then, per resample, the
columns of the drawn 422 units are selected (pseudo-trial stream identical to the original one).
Seeds:  observed  unit draw of resample s : default_rng([20264000, s])
        null perm k  (primary 'perperm')  : ONE unit draw per permutation, default_rng([20265000, k]) (same 422 units in all 100 resamples of the permutation)
        null perm k  (sensitivity 'perres'): a new draw per permutation AND resample, default_rng([20266000, k, s])
        label shuffle / liblinear seed of permutation k: RandomState(20265000 + k) (both modes)"""
from nullA_common import *
N_BAL = 422
SEED_OBS, SEED_NULL, SEED_NULL_PERRES = 20264000, 20265000, 20266000
CACHEB = Path("/mnt/storage/xuanyu/rebuttal_cache/nullA_balancedN")

def draw_units(nunit, seed, n=N_BAL):
    return np.sort(np.random.default_rng(seed).choice(nunit, n, replace=False))

def obs_units(nunit, ns=NSHUF):
    return np.stack([draw_units(nunit, [SEED_OBS, s]) for s in range(ns)])

def null_units(nunit, k, mode, ns=NSHUF):
    if mode == "perperm":
        return np.tile(draw_units(nunit, [SEED_NULL, k]), (ns, 1))
    return np.stack([draw_units(nunit, [SEED_NULL_PERRES, k, s]) for s in range(ns)])

def ga_block_units(Xtr, ytr, Xte, yte, units, perm_seed=None, pipe=None):
    """as nullA_common.ga_block, but resample s uses only the units units[s] (ns, n_sel). With units = all units it is identical to ga_block."""
    pipe = pipe or E.make_pipe("fig3")
    rng = None if perm_seed is None else np.random.RandomState(perm_seed)
    if perm_seed is not None:
        np.random.seed(perm_seed % (2 ** 32 - 1))
    ns, k = Xtr.shape[0], Xtr.shape[-1]
    out = np.zeros((ns, k, Xte.shape[-1]))
    for s in range(ns):
        u = units[s]; Xs = Xtr[s][:, u, :]; Xt = Xte[s][:, u, :]
        y = ytr[s].copy()
        if rng is not None:
            rng.shuffle(y)
        for i in range(k):
            pf = clone(pipe); pf.fit(Xs[..., i], y)
            out[s, i], _ = cross_temporal_scores(pf, Xt, yte[s])
    return out

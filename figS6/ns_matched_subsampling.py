"""Size-matched non-dominant ("other") comparison group for Fig. S6.

The non-dominant pool (dSCA units in none of a region's three top-25 sets,
574 PL / 368 MD) is much larger than 25 units, so its generalization accuracy
(GA) is not directly comparable to the 25-unit SC1-3 groups. Fig. S6 instead
uses 100 random subsets of 25 non-dominant units (drawn by name, without
replacement): the plotted "other" point is the mean GA over these 100
subsets (error bar = SD over subsets), and its null distribution is 1000
permutations each built the same way -- a new random 25-unit subset plus a
training-label shuffle (see `ga_null_permutation.py` for the shuffle and
decoding pipeline, reused here unchanged).

This script documents and can resume the originally run subsets/permutations;
it is not re-executed to build the release's source-data CSV -- that is read
back from the already-computed, stored results (see
`export_source_data.py`, which reads `nsMatchedN_subset_ga.csv`,
`nsMatchedN_summary.csv`, `nsMatchedN_null_ga.csv`).

Usage (as originally run): `python ns_matched_subsampling.py REGION N N_SUBSETS N_PERM [N_PROC]`
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ga_null_permutation import ga_block, CASE, CFGNAME  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src" / "shared"))
import decoding_engine as E  # noqa: E402


def seed_obs(region, k, region_offset):
    return 70_000_000 + 1_000_000 * region_offset + k


def seed_null(region, k, region_offset):
    return 80_000_000 + 1_000_000 * region_offset + k


def run(region, non_dominant_names, n_units, n_obs, n_perm, region_offset, n_proc=16):
    """`n_obs` random `n_units`-subsets of `non_dominant_names` scored with true
    labels (the plotted mean/SD), and `n_perm` null permutations (a fresh
    random subset plus a training-label shuffle each)."""
    from multiprocessing import Pool
    binned, trlmax, unittot = E.load_binned(region, CFGNAME)

    def work(task):
        kind, seed = task
        subset = np.random.RandomState(seed).choice(non_dominant_names, n_units, replace=False)
        pp, ut, cfg = E.prepare(binned, trlmax, unittot, CASE, units=subset)
        from ga_null_permutation import pseudo_trials
        Xtr, Xte, ytr, yte = pseudo_trials(pp, cfg)
        ga = ga_block(Xtr, ytr, Xte, yte, perm_seed=None if kind == "obs" else int(seed)).mean(axis=(1, 2))
        return kind, int(seed), ga, int(pp.shape[2])

    tasks = ([("obs", seed_obs(region, k, region_offset)) for k in range(n_obs)]
             + [("null", seed_null(region, k, region_offset)) for k in range(n_perm)])
    with Pool(n_proc) as pool:
        results = list(pool.imap_unordered(work, tasks, chunksize=1))
    obs = np.array([ga.mean() for kind, _, ga, _ in results if kind == "obs"])
    null = np.array([ga.mean() for kind, _, ga, _ in results if kind == "null"])
    return dict(region=region, N=n_units, pool_size=len(non_dominant_names), obs_mean=float(obs.mean()),
                obs_sd=float(obs.std(ddof=1)), null_mean=float(null.mean()), null_sd=float(null.std(ddof=1)),
                null_p2_5=float(np.percentile(null, 2.5)), null_p97_5=float(np.percentile(null, 97.5)))

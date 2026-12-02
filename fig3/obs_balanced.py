"""Step 1: observed GA of PL plan with 422 randomly drawn units per resample (new draw for each of the 100 resamples). Also checks the code path:
with all 630 units it must reproduce the original PL plan observed GA resamples (observed_ga_resamples_PL_lrp_unbalanced630.npy)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from balanced_common import *
import pandas as pd
RES = HERE / "results"
t0 = time.time()
pp, cfg = build("PL", "lrp"); nu = pp.shape[2]; assert nu == 630
Xtr, Xte, ytr, yte = pseudo_trials(pp, cfg)
print("PL lrp", Xtr.shape, round(time.time() - t0), "s", flush=True)
stored = np.load(RES / "observed_ga_resamples_PL_lrp_unbalanced630.npy")
full = ga_block_units(Xtr, ytr, Xte, yte, np.tile(np.arange(nu), (NSHUF, 1))).mean(axis=(1, 2))
print("all-units check: max abs diff to stored per-resample GA", np.abs(full - stored).max(), "mean", full.mean(), flush=True)
assert np.abs(full - stored).max() < 1e-12
units = obs_units(nu)
assert units.shape == (NSHUF, N_BAL) and all(len(np.unique(u)) == N_BAL for u in units)
np.random.seed(SEED_OBS % (2 ** 32 - 1))                     # liblinear internal seed (random_state=None) fixed for reproducibility
blk = ga_block_units(Xtr, ytr, Xte, yte, units)
ga = blk.mean(axis=(1, 2))
np.save(RES / "observed_ga_resamples_PL_lrp_balanced422.npy", ga)
np.save(RES / "observed_unit_draws_PL_lrp_balanced422.npy", units)
pd.DataFrame([dict(region="PL", case="lrp", n_units=N_BAL, obs_ga_balanced=ga.mean(), sem_across_resamples=ga.std(ddof=1) / np.sqrt(len(ga)), obs_ga_unbalanced630=stored.mean(),
                   sem_unbalanced=stored.std(ddof=1) / np.sqrt(len(stored)), unit_draw_seeds="default_rng([20264000, s]), s=0..99", sec=time.time() - t0)]).to_csv(RES / "observed_ga_balanced.csv", index=False)
print("balanced observed GA %.6f  sem %.6f (unbalanced %.6f)" % (ga.mean(), ga.std(ddof=1) / np.sqrt(len(ga)), stored.mean()), round(time.time() - t0), "s", flush=True)

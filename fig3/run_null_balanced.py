"""Null A for PL plan with 422 units (training-label shuffle, as run_null.py).
Usage: python run_null_balanced.py MODE N_PERM [NPROC]      MODE = perperm (one unit draw per permutation; primary) | perres (new draw per permutation and resample; sensitivity)
Permutation k: unit draw(s) as in balanced_common.null_units, label shuffle RandomState(20265000 + k); GA(perm) = mean over 100 resamples x 8 x 8 block. Resumable."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from balanced_common import *
from multiprocessing import Pool
mode, n_perm = sys.argv[1], int(sys.argv[2]); nproc = int(sys.argv[3]) if len(sys.argv) > 3 else 16
assert mode in ("perperm", "perres")
CACHEB.mkdir(parents=True, exist_ok=True)
ck = CACHEB / f"null_PL_lrp_balanced422_{mode}.npz"
t0 = time.time()
pp, cfg = build("PL", "lrp"); nu = pp.shape[2]
Xtr, Xte, ytr, yte = pseudo_trials(pp, cfg)
print(mode, "PL lrp units", nu, "pseudo-trials", Xtr.shape, round(time.time() - t0), "s", flush=True)

def one(k):
    blk = ga_block_units(Xtr, ytr, Xte, yte, null_units(nu, k, mode), perm_seed=SEED_NULL + int(k))
    return int(k), blk.mean(axis=(1, 2))

done = {}
if ck.exists():
    z = np.load(ck); done = {int(s): r for s, r in zip(z["perm"], z["ga_resample"])}
    print("resuming with", len(done), "done", flush=True)
todo = [k for k in range(n_perm) if k not in done]
def save():
    s = np.array(sorted(done)); np.savez(ck, perm=s, label_seed=SEED_NULL + s, ga_resample=np.stack([done[k] for k in s]), ga=np.array([done[k].mean() for k in s]))
t0 = time.time()
with Pool(nproc) as pool:
    for n, (k, r) in enumerate(pool.imap_unordered(one, todo, chunksize=1), 1):
        done[k] = r
        if n % 50 == 0:
            save(); print(f"{n}/{len(todo)} perms  {time.time()-t0:.0f}s  last GA {r.mean():.4f}", flush=True)
save()
g = np.array([v.mean() for v in done.values()])
print("finished", len(done), "perms", round(time.time() - t0), "s; null mean %.4f sd %.4f" % (g.mean(), g.std(ddof=1)), flush=True)

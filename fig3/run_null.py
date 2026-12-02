"""Independent null-A permutations (training-label shuffle) of the Fig 3k GA.
Usage: python run_null.py REGION CASE N_NEW SEED_BASE [NPROC]   (resumable; checkpoints in the null-A cache directory)
One permutation = for each of the 100 resamples, class labels of the 100 training pseudo-trials are permuted, 8 context-train bins are refit, scored on the
8 instruction-test bins of the unpermuted test pseudo-trials; GA(perm) = mean over resamples x 8 x 8 block."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from nullA_common import *
from multiprocessing import Pool
region, case, n_new, seed_base = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
nproc = int(sys.argv[5]) if len(sys.argv) > 5 else 16
tag = sys.argv[6] if len(sys.argv) > 6 else "new"
ck = CACHE / f"null_{region}_{case}_{tag}.npz"
t0 = time.time()
pp, cfg = build(region, case)
Xtr, Xte, ytr, yte = pseudo_trials(pp, cfg)
print(region, case, "units", pp.shape[2], "pseudo-trials", Xtr.shape, round(time.time() - t0), "s", flush=True)
# observed (true labels) for the record
obs = ga_block(Xtr, ytr, Xte, yte).mean()
print("observed GA", round(obs, 6), "target", OBSERVED[(region, case)], flush=True)
assert abs(obs - OBSERVED[(region, case)]) < 1e-3

def one(seed):
    blk = ga_block(Xtr, ytr, Xte, yte, perm_seed=int(seed))
    return int(seed), blk.mean(axis=(1, 2))                  # per-resample GA (100,)

seeds_all = np.arange(seed_base, seed_base + n_new)
done = {}
if ck.exists():
    z = np.load(ck); done = {int(s): r for s, r in zip(z["seeds"], z["ga_resample"])}
    print("resuming with", len(done), "done", flush=True)
todo = [s for s in seeds_all if int(s) not in done]
def save():
    s = np.array(sorted(done)); np.savez(ck, seeds=s, ga_resample=np.stack([done[k] for k in s]), ga=np.array([done[k].mean() for k in s]), observed=obs)
t0 = time.time()
with Pool(nproc) as pool:
    for n, (s, r) in enumerate(pool.imap_unordered(one, todo, chunksize=1), 1):
        done[s] = r
        if n % 50 == 0:
            save(); print(f"{n}/{len(todo)} perms  {time.time()-t0:.0f}s  last GA {r.mean():.4f}", flush=True)
save()
print("finished", len(done), "perms", round(time.time() - t0), "s; null mean %.4f sd %.4f" % (np.mean([v.mean() for v in done.values()]), np.std([v.mean() for v in done.values()], ddof=1)), flush=True)

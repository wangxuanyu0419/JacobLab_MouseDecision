"""movement-matched decoding with SYMMETRIC side-index pools (mirror-bin resampling).
Only change relative to the original pipeline (neuro/CrosstemporalDecoding.ipynb via the shared decoding_engine.py and
leftish_rightish_decoding/lr_decoding.py): the TRIAL POOL of every session x condition (lp, rp, ld, rd; correct trials; side index siaucctx600).
Mirror-bin resampling: |SI| bins of width 0.1 (k = floor(|SI|/0.1), k = 9 is the closed bin [0.9, 1.0]); positive bins [0,0.1), [0.1,0.2) ... [0.9,1.0],
negative bins (-0.1,0], (-0.2,-0.1] ... [-1.0,-0.9]; trials with SI exactly 0 are kept and belong to neither side.  For every mirror pair (+k, -k) the
fuller bin is randomly subsampled to the count of the other one.  A NEW resample is drawn for every one of the 100 shuffles (train/test resamples)
and for every null-A permutation x shuffle.  No matching across the two decoded classes.
Everything else (smoothing, bins, pseudo-trials, SVM, unit rule, splits) is the engine of lr_decoding.py unchanged."""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
import sys, time, warnings
warnings.filterwarnings("ignore")
from pathlib import Path
LR = str(__import__("pathlib").Path(__file__).resolve().parent.parent / "src" / "shared")
sys.path.insert(0, LR)
import numpy as np, pandas as pd
import lr_decoding as L
import decoding_engine as E
from misc.svm.utils import PseudoTrials
from multiprocessing import Pool
from sklearn.base import clone
from misc.svm.svm import cross_temporal_scores

SEED, NSHUFFLE, NPSEUDO, TRAIN_FRACTION, PSEUDO_REPLACEMENT, MINTRL = L.SEED, L.NSHUFFLE, L.NPSEUDO, L.TRAIN_FRACTION, L.PSEUDO_REPLACEMENT, L.MINTRL
TC, NT = L.TC, L.NT
CACHE = Path("/mnt/storage/xuanyu/rebuttal_cache/mm_symmetric")
NB = 10            # mirror bins per side, width 0.1
TAG_OBS, TAG_NULL = 31, 77     # seed-stream tags: observed decoding / null A
CONDS = {"lrp": ("lp", "rp"), "lrd": ("ld", "rd")}


# ------------------------------------------------------------------ mirror-bin resampling
def mirror_bins(si):
    """returns (side, k): side = +1 / -1 / 0 (exact zero), k = mirror bin 0..9 (floor(|SI|/0.1); |SI| = 1.0 -> bin 9)"""
    si = np.asarray(si, float)
    k = np.minimum(np.floor(np.round(np.abs(si) * NB, 9)).astype(int), NB - 1)
    return np.sign(si).astype(int), k


def mirror_keep_idx(si, rng):
    """indices (into si) kept by the mirror-bin resampling; SI == 0 always kept."""
    side, k = mirror_bins(si)
    out = [np.flatnonzero(side == 0)]
    for b in range(NB):
        ip = np.flatnonzero((side > 0) & (k == b)); ineg = np.flatnonzero((side < 0) & (k == b))
        m = min(len(ip), len(ineg))
        for idx in (ip, ineg):
            out.append(idx if len(idx) == m else rng.choice(idx, m, replace=False))
    return np.concatenate(out)


def kept_count(si):
    """deterministic number of trials kept per session x condition (zeros + 2 * sum of min(n+k, n-k))"""
    side, k = mirror_bins(si); n = int((side == 0).sum())
    for b in range(NB):
        n += 2 * min(int(((side > 0) & (k == b)).sum()), int(((side < 0) & (k == b)).sum()))
    return n


def get_pool(region, case, d=None):
    """{(icnd, sess_idx): dict(ids, si, n_all)}: correct trials (te == 'correct') of condition cnd per session = the original selection {'cnd': c, 'te': 'correct'},
    restricted to the trials that enter the original decoding, i.e. trials during which >= 1 unit of the decoding pool is alive (trials without any alive unit
    never reach the pseudo-population; n_all = number of correct trials before this restriction).  ids = sess_idx*1000 + trial position (identifiers carried by
    lr_decoding.id_binned), si = siaucctx600.  d = L.prepare_group(region, case, 'all') (computed if not given)."""
    if d is None:
        d = L.prepare_group(region, case, "all", defn=None)
    cnds = E.case_cfg(case)["cnds"]; out = {}
    present = [set(np.unique(d["idm"][i][~np.isnan(d["idm"][i])]).astype(np.int64).tolist()) for i in range(len(cnds))]
    for si, ds in enumerate(L.binned(region)[0]):
        te = np.asarray(ds["te"].values).astype(str); cnd = np.asarray(ds["cnd"].values).astype(str); x = np.asarray(ds["siaucctx600"].values, float)
        for icnd, c in enumerate(cnds):
            pos = np.flatnonzero((te == "correct") & (cnd == c)); ids = si * 1000 + pos
            m = np.array([int(i) in present[icnd] for i in ids], bool)
            out[(icnd, si)] = dict(ids=ids[m], si=x[pos][m], n_all=len(pos), si_all=x[pos])
    return out


def setup(region, case):
    d = L.prepare_group(region, case, "all", defn=None)
    return d, get_pool(region, case, d)


def draw_keep(pool, key_tuple):
    """one mirror-bin resample of the whole pool (all session x condition cells); key_tuple = seed-stream key"""
    rng = np.random.default_rng(list(key_tuple))
    keep = [v["ids"][mirror_keep_idx(v["si"], rng)] for k, v in pool.items()]
    return np.concatenate(keep)


def draw_cells(pool, key_tuple):
    """as draw_keep but returns {cell: kept SI values} (for the bias check)"""
    rng = np.random.default_rng(list(key_tuple))
    return {k: v["si"][mirror_keep_idx(v["si"], rng)] for k, v in pool.items()}


# ------------------------------------------------------------------ units
def unit_rule(d, pool):
    """Original rule (>= MINTRL alive trials in each class) on the resampled pool: unit must pass the original rule AND its expected number of alive trials
    after the resample (alive * kept / n of its session x condition, rounded; the kept count is deterministic, only the identity of the trials is random) >= MINTRL."""
    ncnd, nunit = d["alive"].shape
    ngrp = np.zeros((ncnd, nunit)); nkeep = np.zeros((ncnd, nunit))
    for icnd in range(ncnd):
        for u, si in enumerate(d["sess_idx"]):
            v = pool[(icnd, si)]; ngrp[icnd, u] = len(v["ids"]); nkeep[icnd, u] = kept_count(v["si"])
    exp = np.rint(d["alive"] * nkeep / np.maximum(ngrp, 1))
    keep_orig = np.all(d["alive"] >= MINTRL, 0)
    return keep_orig & np.all(exp >= MINTRL, 0), keep_orig, exp


# ------------------------------------------------------------------ decoding
_W = {}
def _split_mirror(s):
    W = _W
    for attempt in range(50):                  # redraw (as in lr_decoding._split_matched) if a class would be left with < 3 valid trials for some unit
        keep = draw_keep(W["pool"], (SEED, TAG_OBS, s, attempt))
        mask = np.isin(W["idm"], keep)
        if mask.sum(1).min() >= 3:
            break
    else:
        raise RuntimeError("no valid draw")
    data = np.where(mask[..., None], W["pp"], np.nan)
    pt = PseudoTrials(data, first_pass_prob=np.zeros(data.shape[:3]), first_pass=W["cfg"]["first_pass"], strat_subset=eval(W["cfg"]["strat_subset"]), random_seed=[SEED, TAG_OBS, s])
    Xtr, Xte, ytr, yte = pt.get_pseudo_trials(npseudo=NPSEUDO, pseudo_replacement=PSEUDO_REPLACEMENT, train_fraction=TRAIN_FRACTION)
    nunit, ntot = data.shape[2], data.shape[3]
    sc = L._fit_all(Xtr.reshape((-1, nunit, ntot)), Xte.reshape((-1, nunit, ntot)), ytr.reshape(-1), yte.reshape(-1), W["pipe"])
    return sc, attempt


def run_observed(region, case, nsplit=NSHUFFLE, nproc=16):
    t0 = time.time()
    d, pool = setup(region, case); cfg = L.make_cfg(case, "all")
    keep, keep_orig, exp = unit_rule(d, pool)
    names = list(d["ut"].name[keep])
    _W.clear(); _W.update(pipe=E.make_pipe(L.CFG), pp=d["pp"][:, :, keep], idm=d["idm"][:, :, keep], pool=pool, cfg=cfg)
    with Pool(nproc) as p:
        res = p.map(_split_mirror, range(nsplit), chunksize=1)
    _W.clear()
    sc = np.stack([r[0] for r in res]); att = np.array([r[1] for r in res])
    CACHE.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(CACHE / f"{region}_{case}_mirror_obs.npz", scores=sc.astype(np.float32), names=np.array(names), attempts=att,
                        units_orig=np.array(list(d["ut"].name[keep_orig])))
    return dict(nunit=int(keep.sum()), norig=int(keep_orig.sum()), secs=time.time() - t0, redraws=int((att > 0).sum()))


# ------------------------------------------------------------------ null A (training-label shuffle of the pseudo-trials), new resample per permutation x shuffle
def null_setup(region, case="lrp"):
    d, pool = setup(region, case); cfg = L.make_cfg(case, "all")
    z = np.load(CACHE / f"{region}_{case}_mirror_obs.npz")
    keep = d["ut"].name.isin(list(z["names"])).values            # same units as the observed decoding
    tr, te, nt = E.roi_idx(L.CFG)
    cols = np.concatenate([tr, te]); k = len(tr)
    return dict(pp=d["pp"][:, :, keep][..., cols], idm=d["idm"][:, :, keep], pool=pool, cfg=cfg, k=k, pipe=E.make_pipe(L.CFG), nunit=int(keep.sum()))


def _null_perm(p):
    W = _W; k = W["k"]; nunit = W["nunit"]
    np.random.seed((SEED * 100003 + p) % (2 ** 32 - 1))        # liblinear takes its internal seed from the global RNG (random_state=None), as in nullA_common
    rs = np.random.RandomState([SEED, TAG_NULL, p])             # label shuffles
    ga = np.zeros(NSHUFFLE); nred = 0
    for s in range(NSHUFFLE):
        for attempt in range(50):
            keep = draw_keep(W["pool"], (SEED, TAG_NULL, p, s, attempt))
            mask = np.isin(W["idm"], keep)
            if mask.sum(1).min() >= 3:
                break
        else:
            raise RuntimeError("no valid draw")
        nred += attempt > 0
        data = np.where(mask[..., None], W["pp"], np.nan)
        pt = PseudoTrials(data, first_pass_prob=np.zeros(data.shape[:3]), first_pass=W["cfg"]["first_pass"], strat_subset=eval(W["cfg"]["strat_subset"]), random_seed=[SEED, TAG_NULL, p, s])
        Xtr, Xte, ytr, yte = pt.get_pseudo_trials(npseudo=NPSEUDO, pseudo_replacement=PSEUDO_REPLACEMENT, train_fraction=TRAIN_FRACTION)
        Xtr = Xtr.reshape((-1, nunit, 2 * k))[..., :k]; Xte = Xte.reshape((-1, nunit, 2 * k))[..., k:]
        ytr = ytr.reshape(-1).copy(); yte = yte.reshape(-1)
        rs.shuffle(ytr)                                         # training labels permuted (class counts preserved), test labels untouched
        blk = np.zeros((k, k))
        for i in range(k):
            pf = clone(W["pipe"]); pf.fit(Xtr[..., i], ytr)
            blk[i], _ = cross_temporal_scores(pf, Xte, yte)
        ga[s] = blk.mean()
    return p, ga, nred


def run_null(region, nperm=1000, nproc=16, case="lrp", log=None):
    ck = CACHE / f"{region}_{case}_mirror_nullA.npz"
    done = {}
    if ck.exists():
        z = np.load(ck); done = {int(a): b for a, b in zip(z["perms"], z["ga_resample"])}
    todo = [p for p in range(nperm) if p not in done]
    _W.clear(); _W.update(null_setup(region, case))
    def save():
        ps = np.array(sorted(done)); np.savez(ck, perms=ps, ga_resample=np.stack([done[q] for q in ps]), ga=np.array([done[q].mean() for q in ps]))
    t0 = time.time(); nred = 0
    with Pool(nproc) as pool:
        for n, (p, ga, nr) in enumerate(pool.imap_unordered(_null_perm, todo, chunksize=1), 1):
            done[p] = ga; nred += nr
            if n % 25 == 0:
                save(); print(f"[{region}] {n}/{len(todo)} perms {time.time()-t0:.0f}s last GA {ga.mean():.4f}", flush=True)
    save(); _W.clear()
    return dict(nperm=len(done), secs=time.time() - t0, redraws=nred)

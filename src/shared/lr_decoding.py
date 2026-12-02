"""leftish / neutral / rightish decoding (Fig 3a-d top panels), with trial numbers MATCHED between groups.
Uses the shared decoding engine (decoding_engine.py), which re-uses Daniel's misc.svm functions unchanged
(make_pseudopopulation, PseudoTrials, cross_temporal_scores) and the parameters of CrosstemporalDecoding.ipynb:
smoothing sd 50 ms + 25 ms bins (cached binned datasets of good_P_L_1_1200 / good_M_D_1_1200), StandardScaler + OneVsOne LinearSVC(hinge, tol 1e-5,
C 100, max_iter 10000), mintrl 5, npseudo 50, train_fraction 0.75, pseudo_replacement, 100 train/test resamples.
Trial groups use the string selections of conditions.json (lrp/lrd_siaucctx600_leftish|rightish); tertile / neutral strings are built the same way."""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
import sys, time, pickle, warnings
warnings.filterwarnings("ignore")
from pathlib import Path
SHARED = str(__import__("pathlib").Path(__file__).resolve().parent)
sys.path.insert(0, SHARED)
import numpy as np, pandas as pd
import decoding_engine as E
from misc.svm.svm import make_pseudopopulation, pseudopopulation_realign, pseudopopulation_slice_trials, cross_temporal_scores
from misc.svm.utils import PseudoTrials
from sklearn.base import clone
from multiprocessing import Pool

CFG = "fig3"
NSHUFFLE, SEED = 100, 42
NPSEUDO, TRAIN_FRACTION, PSEUDO_REPLACEMENT, MINTRL = E.NPSEUDO, E.TRAIN_FRACTION, E.PSEUDO_REPLACEMENT, E.MINTRL
TC = E.PARAMS[CFG]["tcoords"]          # 48 bins, -588 ... 587 ms
NT = len(TC)
CACHE_ROOT = Path("/mnt/storage/xuanyu/rebuttal_cache/lr_decoding")

# ---------------------------------------------------------------- trial groups
GROUPS = {   # name: spec; leftish: x >= q(p); rightish: x <= q(p); neutral: q(p1) < x < q(p2)  (quantiles of the correct trials of one session x condition)
    "A_leftish": ("left", 0.6), "A_rightish": ("right", 0.4),
    "C_all": ("all",),   # all correct trials (used only to draw the random-split calibration groups)
    "B_leftish": ("left", 2 / 3), "B_neutral": ("neutral", 1 / 3, 2 / 3), "B_rightish": ("right", 1 / 3),
}
DEFS = {"A": ["A_leftish", "A_rightish"], "B": ["B_leftish", "B_neutral", "B_rightish"]}
DEF_OF = {g: d for d, gs in DEFS.items() for g in gs}


def sel_string(cnd, spec):
    """Same construction as the conditions.json entries lrp_/lrd_siaucctx600_leftish|rightish (list of string pieces, eval'd in make_pseudopopulation)."""
    q = lambda p: f"np.quantile(ds.sel({{'cnd':'{cnd}', 'te':'correct'}})['siaucctx600'], {p})"
    head = ["{'trial':", f"(ds['te']=='correct') & (ds['cnd']=='{cnd}') & "]
    if spec[0] == "all":
        return head[:1] + [head[1].rstrip(" & ") + "}"]
    if spec[0] == "left":
        return head + [f"(ds['siaucctx600'] >= {q(spec[1])})}}"]
    if spec[0] == "right":
        return head + [f"(ds['siaucctx600'] <= {q(spec[1])})}}"]
    return head + [f"(ds['siaucctx600'] > {q(spec[1])}) & (ds['siaucctx600'] < {q(spec[2])})}}"]


def make_cfg(case, group):
    cfg = dict(E.case_cfg(case))
    if group != "all":
        cfg["selections"] = [sel_string(c, GROUPS[group]) for c in cfg["cnds"]]
    return cfg


def check_against_conditions_json():
    """The A-groups must reproduce the strings of conditions.json exactly (only the string pieces are compared)."""
    for case in ("lrp", "lrd"):
        for g, nm in (("A_leftish", "leftish"), ("A_rightish", "rightish")):
            ref = E.CONDITIONS.loc[f"{case}_siaucctx600_{nm}"]["sel"]
            mine = make_cfg(case, g)["selections"]
            assert [list(r) for r in ref] == [list(m) for m in mine], (case, g, ref, mine)
    return True


# ---------------------------------------------------------------- data
_BIN, _IDS = {}, {}
def binned(region):
    if region not in _BIN:
        _BIN[region] = E.load_binned(region, CFG)
    return _BIN[region]


def id_binned(region):
    """Copy of the binned datasets in which every aligned array holds the trial identifier sess_index*1000 + position of the trial in the session
    dataset (NaN where the unit is not alive), so that the identity of every pseudo-population trial survives the per-unit realignment."""
    if region not in _IDS:
        b, trlmax, unittot = binned(region)
        out = []
        for si, ds in enumerate(b):
            d2 = ds.copy()
            tid = (si * 1000 + np.arange(ds.dims["trial"], dtype=float))[None, :, None]
            for v in ("ccue_aligned", "icue_aligned", "resp_aligned"):
                a = ds[v].values
                d2[v] = ds[v].copy(data=np.where(np.isnan(a), np.nan, np.broadcast_to(tid, a.shape)))
            out.append(d2)
        _IDS[region] = (out, trlmax, unittot)
    return _IDS[region]


def session_names(region):
    return [str(ds["session"].values[0]) for ds in binned(region)[0]]


def group_trials(region, case, group):
    """{(icnd, sess_idx): dict(ids=array of trial ids (sess*1000+pos), si=siaucctx600 values)} -- evaluated with the same selection strings as the decoding."""
    cfg = make_cfg(case, group)
    out = {}
    for si, ds in enumerate(binned(region)[0]):
        for icnd, sel in enumerate(cfg["selections"]):
            m = eval("".join(sel))["trial"]
            m = np.asarray(m.values if hasattr(m, "values") else m, dtype=bool)
            pos = np.flatnonzero(m)
            out[(icnd, si)] = dict(ids=si * 1000 + pos, si=np.asarray(ds["siaucctx600"].values, float)[pos])
    return out


def match_sizes(region, case, defn):
    """matched size per (icnd, session): min number of trials over the groups of the definition (A: L,R ; B: L,N,R)."""
    gt = {g: group_trials(region, case, g) for g in DEFS[defn]}
    keys = list(gt[DEFS[defn][0]].keys())
    m = {k: min(len(gt[g][k]["ids"]) for g in DEFS[defn]) for k in keys}
    return gt, m


# ---------------------------------------------------------------- pseudo-population (copy of get_pseudotrials up to unit removal, see E.prepare)
def _prep(bdata, cfg, units):
    b, trlmax, unittot = bdata
    pp, p = make_pseudopopulation(b, conditions=cfg["cnds"], times_of_interest=cfg["times"], selections=cfg["selections"], subgroup=units,
                                  probabilities=cfg["probabilities"], ntrlgrandmax=trlmax, nunittotal=unittot)
    return pp, p


def prepare_group(region, case, group, defn=None, units=None):
    """Returns dict(pp (ncnd,ntrl,nunit,96), idm (ncnd,ntrl,nunit) trial ids, ut (unit table), alive (ncnd,nunit) alive trials,
    ndrop (ncnd,nunit) trials of the session x condition group removed by matching)."""
    cfg = make_cfg(case, group)
    pp, p = _prep(binned(region), cfg, units)
    ppi, _ = _prep(id_binned(region), cfg, units)
    ut = E.unit_table(binned(region)[0])
    if units is not None:
        ut = ut[ut.name.isin(list(units))]
    ut = ut.reset_index(drop=True)
    n_fill = len(ut)
    p[np.isnan(pp[..., 0])] = np.nan
    pp = pseudopopulation_realign(pp); p = pseudopopulation_realign(p); ppi = pseudopopulation_realign(ppi)
    pp = pseudopopulation_slice_trials(pp); p = pseudopopulation_slice_trials(p); ppi = pseudopopulation_slice_trials(ppi)
    p[np.isnan(p)] = 0
    pp = pp[:, :, :n_fill]; p = p[:, :, :n_fill]; ppi = ppi[:, :, :n_fill]
    alive = np.sum(p > 0, 1)
    nt = pp.shape[-1] // 3
    idm = ppi[..., 0].copy()
    sess_names = session_names(region)
    sess_idx = np.array([sess_names.index(s) for s in ut.session])
    d = dict(pp=pp[..., : 2 * nt].copy(), idm=idm, ut=ut, alive=alive, sess_idx=sess_idx)
    if defn is not None:
        gt, m = match_sizes(region, case, defn)
        ndrop = np.zeros_like(alive); ngrp = np.ones_like(alive)
        for icnd in range(pp.shape[0]):
            for u, si in enumerate(sess_idx):
                ngrp[icnd, u] = len(gt[group][(icnd, si)]["ids"])
                ndrop[icnd, u] = ngrp[icnd, u] - m[(icnd, si)]
        d.update(ndrop=ndrop, ngrp=ngrp, m=m, gt=gt)
    return d


def unit_keep(d, matched):
    """Unmatched: original rule (>= MINTRL alive trials in each class).  Matched: the same rule applied to the matched trial set, i.e. the unit must pass
    the unmatched rule and its EXPECTED number of alive trials after random matching (alive * matched size / group size of its session x condition,
    rounded) must still be >= MINTRL.  (A draw-by-draw rule is not possible because a new subsample is drawn for every shuffle.)"""
    k = np.all(d["alive"] >= MINTRL, 0)
    if matched:
        exp = np.rint(d["alive"] * (d["ngrp"] - d["ndrop"]) / np.maximum(d["ngrp"], 1))
        k = k & np.all(exp >= MINTRL, 0)
    return k


# ---------------------------------------------------------------- decoding
_W = {}
def _fit_all(Xtr, Xte, ytr, yte, pipe):
    ntot = Xtr.shape[-1]
    out = np.zeros((ntot, ntot), dtype=np.float32)
    for i in range(ntot):
        pf = clone(pipe); pf.fit(Xtr[..., i], ytr)
        out[i], _ = cross_temporal_scores(pf, Xte, yte)
    return out


def _fit_split(args):                          # unmatched: pseudo-trials already drawn in the parent (original sequential sampler)
    Xtr, Xte, ytr, yte = args
    return _fit_all(Xtr, Xte, ytr, yte, _W["pipe"])


def _split_matched(s):                         # matched: new random matched subsample + new pseudo-trial draw for every shuffle s
    W = _W
    for attempt in range(50):                  # redraw in the (rare) case that a unit would be left with < 3 valid trials in a class
        rng = np.random.default_rng([SEED, 7, s, attempt])
        keep = [rng.choice(ids, W["m"][k], replace=False) for k, ids in W["ids"].items()]
        keep = np.concatenate(keep) if keep else np.array([])
        mask = np.isin(W["idm"], keep)
        if mask.sum(1).min() >= 3:
            break
    else:
        raise RuntimeError("no valid matched draw")
    data = np.where(mask[..., None], W["pp"], np.nan)
    pt = PseudoTrials(data, first_pass_prob=np.zeros(data.shape[:3]), first_pass=W["cfg"]["first_pass"], strat_subset=eval(W["cfg"]["strat_subset"]),
                      random_seed=[SEED, s])
    Xtr, Xte, ytr, yte = pt.get_pseudo_trials(npseudo=NPSEUDO, pseudo_replacement=PSEUDO_REPLACEMENT, train_fraction=TRAIN_FRACTION)
    nunit, ntot = data.shape[2], data.shape[3]
    return _fit_all(Xtr.reshape((-1, nunit, ntot)), Xte.reshape((-1, nunit, ntot)), ytr.reshape(-1), yte.reshape(-1), W["pipe"])


def decode_unmatched(pp, cfg, nsplit=NSHUFFLE, seed=SEED, nproc=16):
    pt = PseudoTrials(pp, first_pass_prob=np.zeros(pp.shape[:3]), first_pass=cfg["first_pass"], strat_subset=eval(cfg["strat_subset"]), random_seed=seed)
    nunit, ntot = pp.shape[2], pp.shape[3]
    _W.clear(); _W["pipe"] = E.make_pipe(CFG)
    res = []
    with Pool(nproc) as pool:
        for s0 in range(0, nsplit, nproc):
            batch = []
            for s in range(s0, min(nsplit, s0 + nproc)):
                Xtr, Xte, ytr, yte = pt.get_pseudo_trials(npseudo=NPSEUDO, pseudo_replacement=PSEUDO_REPLACEMENT, train_fraction=TRAIN_FRACTION)
                batch.append((Xtr.reshape((-1, nunit, ntot)), Xte.reshape((-1, nunit, ntot)), ytr.reshape(-1), yte.reshape(-1)))
            res += pool.map(_fit_split, batch, chunksize=1)
    return np.stack(res)


def decode_matched(pp, idm, gt_group, m, cfg, nsplit=NSHUFFLE, nproc=16):
    _W.clear(); _W.update(pipe=E.make_pipe(CFG), pp=pp, idm=idm, ids={k: v["ids"] for k, v in gt_group.items()}, m=m, cfg=cfg)
    with Pool(nproc) as pool:                  # fork: arrays are shared, only the split index is sent
        res = pool.map(_split_matched, range(nsplit), chunksize=1)
    _W.clear()
    return np.stack(res)


def diag_of(scores):
    """scores (nsplit, 96, 96) -> (nsplit, 96) diagonal (train bin == test bin); bins 0-47 = context-cue block, 48-95 = instruction block."""
    return np.stack([np.diag(s) for s in scores]).astype(np.float64)


def run(region, case, group, defn, matched, units=None, nsplit=NSHUFFLE, nproc=16, tag=""):
    """One decoding run.  units: None (own units of the group) or list of unit names (common set).  Caches the (nsplit,96,96) scores."""
    t0 = time.time()
    d = prepare_group(region, case, group, defn=defn if matched else None, units=units)
    cfg = make_cfg(case, group)
    keep = unit_keep(d, matched)
    pp = d["pp"][:, :, keep]; idm = d["idm"][:, :, keep]
    names = list(d["ut"].name[keep])
    if matched:
        sc = decode_matched(pp, idm, d["gt"][group], d["m"], cfg, nsplit=nsplit, nproc=nproc)
    else:
        sc = decode_unmatched(pp, cfg, nsplit=nsplit, nproc=nproc)
    CACHE_ROOT.mkdir(parents=True, exist_ok=True)
    key = f"{region}_{case}_{group}_{'matched' if matched else 'unmatched'}_{tag or 'own'}"
    np.savez_compressed(CACHE_ROOT / f"{key}.npz", scores=sc.astype(np.float32), names=np.array(names))
    return dict(key=key, nunit=int(keep.sum()), names=names, diag=diag_of(sc), secs=time.time() - t0)


# ---------------------------------------------------------------- calibration: random split of the SAME trials into two groups of the size of the A groups
def run_null(region, case, pair, units, nsplit=NSHUFFLE, nproc=16):
    """Two disjoint random groups of trials per session x condition, each of the size of the leftish (= rightish) group of definition A (40 % of the
    correct trials), fixed for the pair (as the real groups are), decoded exactly like the real groups (matched machinery, same units).  Used to
    calibrate the two-curve test: any 'significant' difference between the two groups is then pure trial-sampling difference, not movement."""
    t0 = time.time()
    d = prepare_group(region, case, "C_all", defn=None, units=units)
    cfg = make_cfg(case, "C_all")
    gt_all = group_trials(region, case, "C_all")
    _, mA = match_sizes(region, case, "A")
    rng = np.random.default_rng([SEED, 21, pair])
    ids = ({}, {})
    for k, v in gt_all.items():
        perm = rng.permutation(v["ids"]); n = mA[k]
        ids[0][k], ids[1][k] = perm[:n], perm[n:2 * n]
    keep = np.ones(d["pp"].shape[2], bool)
    for g in (0, 1):
        allid = np.concatenate([v for v in ids[g].values()])
        alive_g = np.isin(d["idm"], allid)
        for k, v in ids[g].items():
            pass
        cnt = np.zeros((d["pp"].shape[0], d["pp"].shape[2]), int)
        for icnd in range(d["pp"].shape[0]):
            sel = np.concatenate([v for (ic, si), v in ids[g].items() if ic == icnd])
            cnt[icnd] = np.isin(d["idm"][icnd], sel).sum(0)
        keep &= np.all(cnt >= MINTRL, 0)
    names = list(d["ut"].name[keep]); out = {}
    for g in (0, 1):
        gtg = {k: dict(ids=v) for k, v in ids[g].items()}; mm = {k: len(v) for k, v in ids[g].items()}
        sc = decode_matched(d["pp"][:, :, keep], d["idm"][:, :, keep], gtg, mm, cfg, nsplit=nsplit, nproc=nproc)
        key = f"{region}_{case}_null{pair}_g{g + 1}"
        np.savez_compressed(CACHE_ROOT / f"{key}.npz", scores=sc.astype(np.float32), names=np.array(names))
        out[g] = diag_of(sc)
    return dict(nunit=int(keep.sum()), secs=time.time() - t0)

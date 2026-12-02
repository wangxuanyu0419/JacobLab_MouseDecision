"""Shared helpers for the Granger-causality (GC) analyses.

Reads the FINAL GC outputs (spike GC, 600 ms window, 100+100 trial shuffles) and does NOT recompute GC.
Pair/direction/epoch conventions are those of GC/GC_significance.py (process_pvalue_data) and GC/000Summary.ipynb:
  matrix rows = source unit, columns = target unit; units ordered PL first, then MD;
  direction index 0 'PL->PL', 1 'MD->PL' (rows MD, cols PL), 2 'PL->MD' (rows PL, cols MD), 3 'MD->MD';
  epochs: ccue_aligned (context cue), icue_aligned (instruction cue); conditions lp, ld, rd, rp;
  context epoch: the two defer conditions ld + rd are pooled ('defr').
"""
import os
import numpy as np
import pandas as pd
from scipy.stats import binom, binomtest
from statsmodels.stats.multitest import multipletests

GC_ROOT = "/home/guest/Documents/Results_GC/GC_results_600ms_no_significance"
ALIGN = ["ccue_aligned", "icue_aligned"]
EPOCH = {"ccue_aligned": "context", "icue_aligned": "instruction"}
CONDS = ["lp", "ld", "rd", "rp"]
DIRS = ["PL->PL", "MD->PL", "PL->MD", "MD->MD"]
N_SHUF = 200            # 100 (GC_results_shuffles.csv) + 100 (GC_results_shuffles_2.csv)
ALPHA = 0.05


def final_sessions(root=GC_ROOT):
    """Same selection as 000Summary c4: sessions that have icue_aligned/rd output."""
    return sorted(n for n in os.listdir(root) if os.path.isdir(os.path.join(root, n, "icue_aligned", "rd")))


def unit_counts(session, root=GC_ROOT):
    """(n_PL, n_MD) parsed exactly as in GC_significance.process_pvalue_data."""
    data = open(f"{root}/{session}/{session}.txt").read()
    out = []
    for key in ("PL", "MD"):
        a = data.find(key + ": [") + len(key) + 3
        b = data.find("]", a)
        u = data[a:b].replace("'", "").replace(" ", "").split(",")
        out.append(len(u) * int(u[0] != ""))
    return tuple(out)


def raw_k(session, align, cond, root=GC_ROOT):
    """Number of shuffles with GC >= observed, per pair (flattened n x n matrix, 200 shuffles) and stored p-values."""
    path = f"{root}/{session}/{align}/{cond}"
    rd = lambda f: pd.read_csv(f, header=None, dtype=float).values      # same values as np.loadtxt(delimiter=","), faster
    main = rd(path + "/GC_results_main.csv").ravel()
    shuf = np.concatenate([rd(path + "/GC_results_shuffles.csv"), rd(path + "/GC_results_shuffles_2.csv")], axis=1)
    assert shuf.shape == (len(main), N_SHUF), (session, align, cond, shuf.shape, main.shape)
    k = (shuf >= main[:, None]).sum(1)
    p_stored = np.loadtxt(path + "/pvalue.csv").ravel()
    return k, p_stored


def pair_table(sessions=None, root=GC_ROOT):
    """Long table, one row per (session, epoch, condition, direction, ordered unit pair).
    Columns: session, animal, epoch, cond, direction, i, j, k (shuffles >= observed), p_orig = k/200 (as in the
    figure), sig = p_orig < 0.05, p_perm = (k+1)/(200+1) (valid permutation p-value, used for BH).
    Also checks the recomputed p-values against the stored pvalue.csv (max abs difference is returned in attrs)."""
    sessions = sessions or final_sessions(root)
    rows, maxdiff, ndiff, ntot = [], 0.0, 0, 0
    for s in sessions:
        nPL, nMD = unit_counts(s, root)
        n = nPL + nMD
        ii, jj = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
        off = ii != jj
        # direction masks as in process_pvalue_data (requires >1 unit per region for the cross directions)
        masks = {}
        if nPL > 1:
            masks["PL->PL"] = off & (ii < nPL) & (jj < nPL)
        if nPL > 1 and nMD > 1:
            masks["MD->PL"] = (ii >= nPL) & (jj < nPL)
            masks["PL->MD"] = (ii < nPL) & (jj >= nPL)
        if nMD > 1:
            masks["MD->MD"] = off & (ii >= nPL) & (jj >= nPL)
        for al in ALIGN:
            for cd in CONDS:
                k, ps = raw_k(s, al, cd, root)
                p_orig = k / N_SHUF
                K = k.reshape(n, n); P = p_orig.reshape(n, n); PS = ps.reshape(n, n)
                dd = np.abs(P[off] - PS[off])
                maxdiff = max(maxdiff, float(dd.max())); ndiff += int((dd > 1e-9).sum()); ntot += int(off.sum())
                for d, m in masks.items():
                    rows.append(pd.DataFrame({
                        "session": s, "animal": s[:3], "epoch": EPOCH[al], "cond": cd, "direction": d,
                        "i": ii[m], "j": jj[m], "k": K[m], "p_orig": P[m]}))
    T = pd.concat(rows, ignore_index=True)
    T["sig"] = T.p_orig < ALPHA
    T["p_perm"] = (T.k + 1) / (N_SHUF + 1)
    T.attrs["max_abs_diff_vs_stored_pvalue"] = maxdiff
    T.attrs["n_pairs_p_differs_from_stored"] = int(ndiff)
    T.attrs["n_pairs_checked"] = int(ntot)
    return T


def panel_key(T):
    """Plot/test unit used in Fig 2j: context epoch pools the two defer conditions (ld, rd) into 'd'."""
    cond = T.cond.where(~((T.epoch == "context") & T.cond.isin(["ld", "rd"])), "d")
    return cond


def drop_unused_context(T):
    """Context epoch has no ld/rd separation in the figure (only lp, d, rp) - nothing to drop, kept for clarity."""
    return T


def band(n, p0=ALPHA, level=0.95):
    """Exact two-sided binomial interval for the fraction expected if all pairs are null (central, level)."""
    a = (1 - level) / 2
    return binom.ppf(a, n, p0) / n, binom.ppf(1 - a, n, p0) / n


def bh_flags(p, q=ALPHA):
    p = np.asarray(p, float)
    if len(p) == 0:
        return np.zeros(0, bool), np.zeros(0)
    rej, padj, _, _ = multipletests(p, alpha=q, method="fdr_bh")
    return rej, padj


def summarise(T, by, pcol="p_perm"):
    """One row per group: n pairs, n/fraction significant (uncorrected p<0.05), expected 5% band, exact binomial
    test vs 5% (two-sided and 'greater'), Clopper-Pearson 95% CI of the observed fraction, BH-FDR (q=0.05) over
    all pairs in the group using `pcol`, and fraction after correction."""
    from statsmodels.stats.proportion import proportion_confint
    out = []
    for key, g in T.groupby(by, sort=False):
        key = key if isinstance(key, tuple) else (key,)
        n = len(g); k = int(g.sig.sum())
        lo, hi = band(n)
        bt = binomtest(k, n, ALPHA, alternative="two-sided")
        btg = binomtest(k, n, ALPHA, alternative="greater")
        cl, ch = proportion_confint(k, n, alpha=0.05, method="beta")
        rej, _ = bh_flags(g[pcol].values)
        out.append(dict(zip(by, key)) | dict(
            n_pairs=n, n_sig=k, frac_sig=k / n, expected=ALPHA, band_lo=lo, band_hi=hi,
            frac_ci_lo=cl, frac_ci_hi=ch, ratio_to_expected=(k / n) / ALPHA,
            binom_p_two_sided=bt.pvalue, binom_p_greater=btg.pvalue,
            n_sig_BH=int(rej.sum()), frac_sig_BH=rej.mean(),
            frac_k0=float((g.k == 0).mean()), frac_k0_needed_for_BH=(1.0 / (N_SHUF + 1)) / ALPHA,
            frac_above_chance_est=max(0.0, (k / n - ALPHA) / (1 - ALPHA))))
    return pd.DataFrame(out)

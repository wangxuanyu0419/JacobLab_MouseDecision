# %% [markdown]
# # Activity during the delay (expectation signal) and instruction-locked activity by delay length / reset (group level)
#
# **Part 1 (expectation signal, no split by reset).** Context-onset-aligned z-rate (-200...2000 ms) in which every trial contributes only until its own instruction onset (samples >= `icue_start` are masked), shown with the number of contributing trials per time bin, next to the instruction-aligned z-rate (-200...600 ms, all correct trials) on the same y-scale. Descriptive quantification of the context-aligned peak in 600-1000 ms vs the instruction-aligned peak; both shapes overlaid aligned to their respective onset (expected instruction time = median `ctx_to_ins` of no-reset trials vs instruction onset) and normalised to the peak.
#
# **Part 2 (Part B at group level).** Instruction-aligned z-rate (-300...600 ms), mean +- SEM across units, per region x context (plan, defer), for (i) delay median split (short vs long, within session x condition, as Part B) and (ii) reset vs no reset. Statistics as in Fig 2a,b: paired Wilcoxon signed-rank across units on the per-unit mean z-rate in 0-100 and 100-200 ms (and -300-0 ms pre-instruction control), >=5 trials per group.
#
# **Data.** 629 PL / 420 MD units (`analysis_neuro/260121_PEV/neuron_names.pkl`) of the 37 sessions with included units (`_shared/00_inventory/results/session_table.csv`); spikes `/mnt/storage/xuanyu/daniel_spikes/<session>.zarr` (`ccue_aligned`, `icue_aligned`, `grey_aligned`; 1 ms bins, -700...699 ms; `alive` unit x trial flag); trial table `_shared/03_behaviour/results/trials_all.pkl` (`delay_len`, `n_resets_delay`, `ctx_to_ins`, `ccue_start`, `icue_start`); correct trials in which the unit was alive.
#
# **Firing rate / z-score (identical to Fig 2a,b final code, `dSCA/Export_smoothed_FR.ipynb` + `neuro/main.py::smoothed_firing_rate`).** Per unit: mean over the selected correct, alive trials of the 1 ms spike counts, Gaussian smoothing (`windows.gaussian(sd*9, sd)`, sd = 25 ms, sum-normalised, `oaconvolve(mode='same')`), then z-scored with the mean and SD (ddof = 0) over -200...-1 ms of the smoothed grey-screen-aligned trial-mean rate of the same unit (`grey_aligned`, all correct alive trials).
#
# **Context-aligned rate beyond 700 ms.** `ccue_aligned` covers only -700...699 ms around context onset. Context-aligned counts for t >= 700 ms are therefore taken from `icue_aligned` (-700...699 ms around instruction onset) at tau = t - ctx_to_ins (ctx_to_ins = `icue_start - ccue_start`, identical to `ctx_to_ins` of the trial table; checked). Samples with t >= ctx_to_ins (instruction onset or later) are masked. Consequence (data limit, not a choice): for t >= 700 ms a trial is available only if ctx_to_ins - 700 <= t < ctx_to_ins, i.e. trials with ctx_to_ins > 1400 ms are missing in the gap 700...(ctx_to_ins-700) ms. For t < 700 ms `ccue_aligned` is used; where both arrays overlap they are compared sample by sample (check below).
# **Per-bin rule:** a unit contributes at a time bin only if >= 5 of its trials contribute to that bin (as the >= 5 trial criterion of Part B); smoothing across bins that fall below the criterion uses normalised convolution (weights of valid bins), which is identical to the plain smoothing wherever all bins are valid.

# %%
import sys, os, time, pickle, json, warnings
warnings.filterwarnings('ignore')
sys.path.append('/home/daniel/git'); sys.path.append('/home/xuanyu/Documents/xuanyu_mousedecision/Code')
import numpy as np, pandas as pd, xarray as xr
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import gridspec
from pathlib import Path
from scipy import stats
from scipy.signal import windows, oaconvolve
import plotutils.core as _pu                      # as in NeuralLatency.ipynb (Fig 2a,b): seaborn darkgrid + serif + LaTeX text
import scipy, matplotlib as mpl
plt.rcParams['pdf.fonttype'] = 42; plt.rcParams['ps.fonttype'] = 42; plt.rcParams['svg.fonttype'] = 'none'
print('numpy', np.__version__, '| scipy', scipy.__version__, '| xarray', xr.__version__, '| matplotlib', mpl.__version__)
REPO = Path('/home/xuanyu/Documents/xuanyu_mousedecision/Code/xuanyu/Rebuttal_ComBio'); SHARED = REPO / '_shared'
ZARR = Path('/mnt/storage/xuanyu/daniel_spikes'); FRZ25 = Path('/mnt/storage/xuanyu/xuanyu_mousedecision/frz.zarr')
PEVDIR = Path('/home/xuanyu/nas/neon/mousedecision/analysis_neuro/260121_PEV')
HERE = Path.cwd(); RES = HERE / 'results'; FIG = HERE / 'figures'; RES.mkdir(exist_ok=True); FIG.mkdir(exist_ok=True)
SD = 25; MINN = 5; MIN_UNITS = 20                      # MIN_UNITS: a population-mean time bin is drawn/quantified only if >= 20 units contribute
L_C = 3000; TAX_C = np.arange(-700, -700 + L_C)         # context-aligned axis -700...2299 (padding for smoothing beyond 2000 ms)
TAX_I = np.arange(-700, 700)
def savefig_all(fig, stem):
    for ext in ('pdf', 'svg', 'png'):
        fig.savefig(FIG / f'{stem}.{ext}', dpi=200 if ext == 'png' else None)
    plt.close(fig)

# %%
tr = pd.read_pickle(SHARED / '03_behaviour/results/trials_all.pkl')
st = pd.read_csv(SHARED / '00_inventory/results/session_table.csv')
inc = st[(st.n_units_PL_included > 0) | (st.n_units_MD_included > 0)].session.tolist()
assert len(inc) == 37 and st.n_units_PL_included.sum() == 629 and st.n_units_MD_included.sum() == 420
names = pickle.load(open(PEVDIR / 'neuron_names.pkl', 'rb'))
assert len(names['PL']) == 629 and len(names['MD']) == 420
reg_of = {n: 'PL' for n in names['PL']}; reg_of.update({n: 'MD' for n in names['MD']})
d = tr[tr.session.isin(inc)].copy(); dc = d[d.te == 'correct']
assert (d.ctx_to_ins == d.icue_start - d.ccue_start).all()
T_EXP = float(dc[dc.n_resets_delay == 0].ctx_to_ins.median())
print('trials (all / correct):', len(d), len(dc))
print('median ctx_to_ins: correct no-reset %.1f | all no-reset %.1f | correct all %.1f | ccue_dur median %.1f' % (T_EXP, d[d.n_resets_delay == 0].ctx_to_ins.median(), dc.ctx_to_ins.median(), dc.ccue_dur.median()))
print('share of correct trials with ctx_to_ins > 1400 ms (gap in context-aligned data):', round((dc.ctx_to_ins > 1400).mean(), 4), '| >2000 ms:', round((dc.ctx_to_ins > 2000).mean(), 4))
win = windows.gaussian(SD * 9, SD); win /= win.sum()
def smooth(x): return oaconvolve(x, win[None, :], axes=1, mode='same')
def smooth_nan(r):                                   # r (U, L), NaN = invalid bin; normalised convolution (identical to smooth() when all bins are valid)
    ok = np.isfinite(r); num = smooth(np.where(ok, r, 0.0)); den = smooth(ok.astype(float))
    out = num / np.where(den > 1e-6, den, np.nan); out[~ok] = np.nan; return out
def rate(S, N, minn):
    r = S.astype(np.float64) / np.where(N > 0, N, 1); r[N < minn] = np.nan; return r
def zs(r, bm, bs): return (r - bm[:, None]) / bs[:, None]

# %% [markdown]
# ## 1. Per-session extraction (z-rates of all 1049 units)
# For every unit: baseline (grey), context-aligned masked z-rate (Lp, Rp, defer, all), instruction-aligned z-rate (lp, ld, rp, rd, defer, all) and the Part 2 split z-rates (-300...600 ms). Split definitions as in Part B: `delay_median`: delay_len > median(delay_len of the correct trials of the session x condition) = long, else short; `reset`: n_resets_delay >= 1 vs 0.

# %%
G_C = ['lp', 'rp', 'defer', 'all']; G_I = ['lp', 'ld', 'rp', 'rd', 'defer', 'all']
SPL = {'delay': ('short', 'long'), 'reset': ('no_reset', 'reset')}
P2KEYS = [(c, s, g) for c in ('plan', 'defer') for s in SPL for g in 'AB']
def grp_masks(t):
    cnd = t.cnd.astype(str).values; ctx = t.ctx.values
    return {'lp': cnd == 'lp', 'ld': cnd == 'ld', 'rp': cnd == 'rp', 'rd': cnd == 'rd', 'defer': ctx == 'defer', 'all': np.ones(len(t), bool)}
meta = []; ZC = {g: [] for g in G_C}; NC = {g: [] for g in G_C}; ZI = {g: [] for g in G_I}; NI = {g: [] for g in G_I}
Z2 = {k: [] for k in P2KEYS}; N2 = {k: [] for k in P2KEYS}; NTR = {}; ovl = [0, 0]; t0 = time.time()
for s in inc:
    ds = xr.open_zarr(ZARR / f'{s}.zarr'); t = tr[tr.session == s].reset_index(drop=True)
    assert len(ds.trial) == len(t) and (ds['icue_start'].values == t.icue_start.values).all() and (ds['ccue_start'].values == t.ccue_start.values).all(), s
    assert (ds['cnd'].values == t.cnd.astype(str).values).all() and (ds['te'].values == t.te.astype(str).values).all()
    assert (ds['time'].values == TAX_I).all()
    nm = ds['name'].values.astype(str); keep = np.array([n in reg_of for n in nm])
    if not keep.any(): continue
    U = int(keep.sum()); J = len(t)
    cc = ds['ccue_aligned'].values[keep].astype(np.float32); ic = ds['icue_aligned'].values[keep].astype(np.float32); gr = ds['grey_aligned'].values[keep].astype(np.float32)
    alive = (ds['alive'].values[keep] == 'True'); corr = (t.te == 'correct').values
    c2i = (t.icue_start - t.ccue_start).values; assert (c2i == t.ctx_to_ins.values).all()
    meta += [dict(unit=n, session=s, region=reg_of[n]) for n in nm[keep]]
    # baseline (grey), exactly as Export_smoothed_FR.ipynb
    W = (corr[None, :] & alive).astype(np.float32)
    S = np.matmul(W[:, None, :], gr)[:, 0, :].astype(np.float64); N = W.sum(1)[:, None].astype(np.float64)
    bl = smooth(S / np.maximum(N, 1))[:, 500:700]; assert TAX_I[500] == -200 and TAX_I[699] == -1
    bm, bs = bl.mean(1), bl.std(1)
    # context-aligned, masked at the trial's own instruction onset
    X = np.zeros((U, J, L_C), np.float32); V = np.zeros((J, L_C), bool)
    X[:, :, :1400] = cc; V[:, :1400] = TAX_C[None, :1400] < c2i[:, None]
    for j in range(J):
        lo = max(700, c2i[j] - 700)
        hi = min(c2i[j], TAX_C[-1] + 1)
        if hi > lo:
            tt = np.arange(lo, hi); X[:, j, tt + 700] = ic[:, j, tt - c2i[j] + 700]; V[j, tt + 700] = True
        if c2i[j] < 1400:                              # overlap of ccue_aligned and icue_aligned: same spikes must be identical
            ov = np.arange(c2i[j] - 700, 700)
            a = cc[:, j, ov + 700]; b = ic[:, j, ov - c2i[j] + 700]; ovl[0] += a.size; ovl[1] += int((a != b).sum())
    X *= V[None].astype(np.float32); Vf = V.astype(np.float32)
    gm = grp_masks(t)
    for g in G_C:
        Wg = ((corr & gm[g])[None, :] & alive).astype(np.float32)
        Sg = np.matmul(Wg[:, None, :], X)[:, 0, :]; Ng = Wg @ Vf
        ZC[g].append(zs(smooth_nan(rate(Sg, Ng, MINN)), bm, bs)); NC[g].append(Ng.astype(np.int16))
        Ntr = (corr & gm[g]).astype(np.float32) @ Vf; NTR.setdefault(g, {}).setdefault(s, Ntr)
    del X
    for g in G_I:
        Wg = ((corr & gm[g])[None, :] & alive).astype(np.float32)
        Sg = np.matmul(Wg[:, None, :], ic)[:, 0, :]; Ng = Wg.sum(1)
        r = np.full(Sg.shape, np.nan); ok = Ng > 0; r[ok] = Sg[ok].astype(np.float64) / Ng[ok, None].astype(np.float64); z = np.full(Sg.shape, np.nan); z[ok] = zs(smooth(r[ok]), bm[ok], bs[ok]); ZI[g].append(z); NI[g].append(Ng.astype(np.int16))
    # Part 2 splits
    med = t[corr].groupby('cnd', observed=True).delay_len.median(); longm = (t.delay_len.values > t.cnd.map(med).astype(float).values)
    split_masks = {'delay': (~longm, longm), 'reset': (t.n_resets_delay.values == 0, t.n_resets_delay.values > 0)}
    for c_, cm in (('plan', t.ctx.values == 'prepare'), ('defer', t.ctx.values == 'defer')):
        for sp, (ma, mb) in split_masks.items():
            Wa = ((corr & cm & ma)[None, :] & alive).astype(np.float32); Wb = ((corr & cm & mb)[None, :] & alive).astype(np.float32)
            na, nb = Wa.sum(1), Wb.sum(1); good = (na >= MINN) & (nb >= MINN)
            for gname, Wg, ng in (('A', Wa, na), ('B', Wb, nb)):
                Sg = np.matmul(Wg[:, None, :], ic)[:, 0, :]; z = np.full((U, 900), np.nan)
                if good.any(): z[good] = zs(smooth(Sg[good].astype(np.float64) / ng[good, None].astype(np.float64)), bm[good], bs[good])[:, 400:1300]
                Z2[(c_, sp, gname)].append(z); N2[(c_, sp, gname)].append(ng.astype(np.int16))
    print(s, U, round(time.time() - t0), 's', flush=True)
meta = pd.DataFrame(meta); REG = meta.region.values
ZC = {g: np.concatenate(v) for g, v in ZC.items()}; NC = {g: np.concatenate(v) for g, v in NC.items()}
ZI = {g: np.concatenate(v) for g, v in ZI.items()}; NI = {g: np.concatenate(v) for g, v in NI.items()}
Z2 = {k: np.concatenate(v) for k, v in Z2.items()}; N2 = {k: np.concatenate(v) for k, v in N2.items()}
print('units', len(meta), meta.region.value_counts().to_dict(), '| overlap samples compared', ovl[0], 'differing', ovl[1])
assert len(meta) == 1049 and (REG == 'PL').sum() == 629 and (REG == 'MD').sum() == 420
assert ovl[1] == 0, 'ccue_aligned and icue_aligned disagree in their overlap'

# %% [markdown]
# ## 2. Verification against the original z-rates (`frz.zarr`, sd = 25 ms) and the original Fig 2a,b Wilcoxon p-values

# %%
fz = xr.open_zarr(FRZ25); fn = fz['name'].values.astype(str); pos = {n: i for i, n in enumerate(fn)}; idx = np.array([pos[n] for n in meta.unit])
fzv = fz['frz_concat']; cn = list(fz['cnds'].values)
chk = []
for g in ['lp', 'ld', 'rp', 'rd']:
    ref = fzv.isel(cnd=cn.index(g)).values[idx]                                   # (unit, 2800) = [ccue 1400 | icue 1400]
    chk.append(dict(check=f'instruction z-rate {g} vs frz.zarr', max_abs_diff=float(np.nanmax(np.abs(ZI[g] - ref[:, 1400:])))))
    if g in ('lp', 'rp'):
        w = (TAX_C >= -200) & (TAX_C <= 560)                                       # earliest ctx_to_ins is 680 ms; kernel radius 112 ms
        chk.append(dict(check=f'masked context z-rate {g} (-200...560 ms) vs frz.zarr ccue half', max_abs_diff=float(np.nanmax(np.abs(ZC[g][:, w] - ref[:, :1400][:, TAX_C[w] + 700])))))
chk = pd.DataFrame(chk); print(chk.to_string(index=False)); chk.to_csv(RES / 'check_vs_frz.csv', index=False)
assert chk.max_abs_diff.max() < 1e-5
PUBP = {('PL', 0, 100, 'lp', 'ld'): 'lt0.001', ('PL', 0, 100, 'rp', 'rd'): 0.010, ('PL', 100, 200, 'lp', 'ld'): 0.090, ('PL', 100, 200, 'rp', 'rd'): 0.146}
rows = []
for reg in ('PL', 'MD'):
    for a, b in ((0, 100), (100, 200)):
        for c1, c2 in (('lp', 'ld'), ('rp', 'rd')):
            m = (TAX_I >= a) & (TAX_I < b); sel = REG == reg
            x, y = ZI[c1][sel][:, m].mean(1), ZI[c2][sel][:, m].mean(1); p = stats.wilcoxon(x, y).pvalue
            rows.append(dict(region=reg, window=f'{a}-{b} ms', comparison=f'{c1}-{c2}', n_units=int(sel.sum()), p_recomputed=p, p_original=PUBP.get((reg, a, b, c1, c2), 'n.s.')))
fw = pd.DataFrame(rows); print(fw.round(4).to_string(index=False)); fw.to_csv(RES / 'check_fig2ab_wilcoxon.csv', index=False)

# %% [markdown]
# ## 3. Part 1 - expectation signal: context-aligned (masked at instruction onset) vs instruction-aligned z-rate
# Population = mean +- SEM (ddof = 0, as `sem` in the Fig 2a,b code) across units of the per-unit trial-averaged z-rate. Trial counts per bin: number of correct trials of the sessions of the region still before their instruction onset and with data at that bin (not conditioned on the unit-alive flag).

# %%
def popstat(z, sel, minu=1):
    a = z[sel]; n = np.isfinite(a).sum(0); m = np.nanmean(a, 0); sd_ = np.nanstd(a, 0); sem = sd_ / np.sqrt(np.maximum(n, 1)); bad = n < minu
    m = np.where(bad, np.nan, m); sem = np.where(bad, np.nan, sem); return m, sem, n
sess_reg = {r: [s for s in inc if ((meta.session == s) & (meta.region == r)).any()] for r in ('PL', 'MD')}
NTRR = {(r, g): sum(NTR[g][s] for s in sess_reg[r]) for r in sess_reg for g in G_C}
rows = []
for r in ('PL', 'MD'):
    sel = REG == r
    for g in G_C:
        m, sem, n = popstat(ZC[g], sel)
        for i, tt in enumerate(TAX_C):
            if -200 <= tt <= 2000: rows.append(dict(region=r, group=g, alignment='context', time_ms=int(tt), mean_z=m[i], sem_z=sem[i], n_units=int(n[i]), n_trials_region=float(NTRR[(r, g)][i]), median_trials_per_unit=float(np.median(NC[g][sel][:, i][np.isfinite(ZC[g][sel][:, i])])) if n[i] else np.nan))
    for g in ['lp', 'rp', 'defer', 'all']:
        m, sem, n = popstat(ZI[g], sel)
        for i, tt in enumerate(TAX_I):
            if -200 <= tt <= 600: rows.append(dict(region=r, group=g, alignment='instruction', time_ms=int(tt), mean_z=m[i], sem_z=sem[i], n_units=int(n[i]), n_trials_region=np.nan, median_trials_per_unit=float(np.median(NI[g][sel])) ))
TR1 = pd.DataFrame(rows); TR1.to_csv(RES / 'part1_traces.csv', index=False)
nu = TR1[(TR1.alignment == 'context') & (TR1.group == 'all')].pivot(index='time_ms', columns='region', values='n_units')
print('units contributing to the context-aligned population mean (all trials):'); print(nu.loc[[0, 300, 600, 700, 800, 1000, 1200, 1500, 1800, 2000]].to_string())
last = {r: int(nu.index[nu[r] >= MIN_UNITS].max()) for r in nu}; print('last time bin with >= %d units:' % MIN_UNITS, last)
print('trials per bin (region level, all trials):', {r: NTRR[(r, 'all')][[700 + k for k in (0, 600, 700, 1000, 1500, 2000)]].tolist() for r in ('PL', 'MD')})

# %%
# peak quantification (descriptive)
def metr(t, m, sem, n, ref_win, pk_win, onset, label, region, group, align):
    refm = (t >= ref_win[0]) & (t < ref_win[1]) & np.isfinite(m); ref = m[refm].mean()
    w = (t >= pk_win[0]) & (t <= pk_win[1]) & np.isfinite(m) & (n >= MIN_UNITS)
    if not w.any(): return None
    mm = np.where(w, m, -np.inf); i = int(np.argmax(mm)); mn = np.where(w, m, np.inf); j = int(np.argmin(mn))
    return dict(region=region, group=group, alignment=align, ref_window_ms=f'{ref_win[0]}...{ref_win[1]}', peak_window_ms=f'{pk_win[0]}...{pk_win[1]}', ref_mean_z=ref, peak_z=m[i], amplitude_above_ref_z=m[i] - ref,
                latency_from_alignment_ms=int(t[i]), latency_from_expected_instruction_ms=int(t[i] - onset), peak_sem_z=sem[i], n_units_at_peak=int(n[i]), peak_at_window_edge=bool(t[i] in (pk_win[0], pk_win[1])),
                trough_z=m[j], trough_depth_below_ref_z=ref - m[j], trough_latency_ms=int(t[j]), ref_n_units_min=int(n[refm].min()))
mr = []
for r in ('PL', 'MD'):
    sel = REG == r
    for g in G_C:
        m, sem, n = popstat(ZC[g], sel); mr.append(metr(TAX_C, m, sem, n, (400, 600), (600, 1000), T_EXP, 'ctx', r, g, 'context (expected instruction at %d ms)' % round(T_EXP)))
        gi = g; m, sem, n = popstat(ZI[gi], sel)
        for pk in ((0, 400), (0, 200)): mr.append(metr(TAX_I, m, sem, n, (-200, 0), pk, 0, 'ins', r, g, 'instruction'))
MR = pd.DataFrame([x for x in mr if x]); MR.to_csv(RES / 'part1_peak_metrics.csv', index=False)
pd.set_option('display.width', 250); print(MR[['region', 'group', 'alignment', 'peak_window_ms', 'ref_mean_z', 'peak_z', 'amplitude_above_ref_z', 'latency_from_alignment_ms', 'latency_from_expected_instruction_ms', 'peak_sem_z', 'n_units_at_peak', 'peak_at_window_edge', 'trough_depth_below_ref_z', 'trough_latency_ms']].round(3).to_string(index=False))

# %%
# Figure: expectation signal
COL = {'defer': plt.get_cmap('tab10')(7), 'lp': plt.get_cmap('tab10')(0), 'rp': plt.get_cmap('tab10')(1), 'all': 'k'}
LAB = {'defer': 'defer', 'lp': 'Lp', 'rp': 'Rp', 'all': 'all trials'}
fig = plt.figure(figsize=(13, 9.4)); outer = gridspec.GridSpec(2, 1, hspace=0.32, left=0.07, right=0.98, top=0.93, bottom=0.07)
gsr = [gridspec.GridSpecFromSubplotSpec(2, 3, subplot_spec=outer[i], height_ratios=[3, 1], hspace=0.1, wspace=0.28) for i in range(2)]
tcx = (TAX_C >= -200) & (TAX_C <= 2000); tix = (TAX_I >= -200) & (TAX_I <= 600)
for ir, r in enumerate(('PL', 'MD')):
    sel = REG == r; nreg = int(sel.sum())
    gs = gsr[ir]; A = fig.add_subplot(gs[0, 0]); An = fig.add_subplot(gs[1, 0], sharex=A); B = fig.add_subplot(gs[0, 1], sharey=A); C = fig.add_subplot(gs[0, 2])
    for g in ['defer', 'lp', 'rp', 'all']:
        m, sem, n = popstat(ZC[g], sel, MIN_UNITS); A.plot(TAX_C[tcx], m[tcx], color=COL[g], label=LAB[g], lw=1.5 if g != 'all' else 1.2, ls='-' if g != 'all' else '--'); A.fill_between(TAX_C[tcx], (m + sem)[tcx], (m - sem)[tcx], color=COL[g], alpha=0.1, lw=0)
        An.plot(TAX_C[tcx], NTRR[(r, g)][tcx], color=COL[g], lw=1.2, ls='-' if g != 'all' else '--')
        m, sem, n = popstat(ZI[g], sel); B.plot(TAX_I[tix], m[tix], color=COL[g], label=LAB[g], lw=1.5 if g != 'all' else 1.2, ls='-' if g != 'all' else '--'); B.fill_between(TAX_I[tix], (m + sem)[tix], (m - sem)[tix], color=COL[g], alpha=0.1, lw=0)
    for x in (0, 100): A.axvline(x, ls='--', color='tab:grey', lw=0.8)
    A.axvline(T_EXP, ls=':', color='tab:red', lw=1.2); An.axvline(T_EXP, ls=':', color='tab:red', lw=1.2); B.axvline(0, ls='--', color='tab:grey', lw=0.8)
    A.axvspan(600, 1000, color='k', alpha=0.04, lw=0); B.axvspan(0, 400, color='k', alpha=0.04, lw=0)
    A.set_ylabel('FR [z]'); A.set_title(f'{r} context-aligned (masked at own instruction onset), $n_{{unit}}={nreg}$', fontsize=8); B.set_title(f'{r} instruction-aligned, all correct trials', fontsize=8)
    An.set_ylabel('trials / bin'); An.set_xlabel('time from context-cue onset [ms]'); B.set_xlabel('time from instruction onset [ms]'); plt.setp(A.get_xticklabels(), visible=False)
    A.text(T_EXP + 15, 0.99, f'expected instruction\n(no reset, {T_EXP:.0f} ms)', color='tab:red', fontsize=6, transform=A.get_xaxis_transform(), va='top')
    if ir == 0: B.legend(fontsize=6, loc='upper right', ncol=2)
    # overlay normalised to peak, aligned to onset
    for al, tv, zz, ref_w, pk_w, onset, col, ls_ in (('context (expected instr.)', TAX_C, ZC['all'], (400, 600), (600, 1000), T_EXP, 'tab:red', '-'), ('instruction', TAX_I, ZI['all'], (-200, 0), (0, 400), 0, 'tab:blue', '-')):
        m, sem, n = popstat(zz, sel, MIN_UNITS); refv = m[(tv >= ref_w[0]) & (tv < ref_w[1])].mean(); w = (tv >= pk_w[0]) & (tv <= pk_w[1]) & np.isfinite(m); pk = np.nanmax(np.where(w, m, -np.inf)); a = (m - refv) / (pk - refv)
        sh = (tv - onset); ww = (sh >= -300) & (sh <= 600); C.plot(sh[ww], a[ww], color=col, ls=ls_, label=al, lw=1.5)
    C.axvline(0, ls='--', color='tab:grey', lw=0.8); C.axhline(0, color='tab:grey', lw=0.6); C.axhline(1, color='tab:grey', lw=0.6, ls=':'); C.set_xlabel('time from expected instruction / instruction onset [ms]'); C.set_ylabel('normalised to peak'); C.set_title(f'{r} all trials: shapes aligned to onset', fontsize=8)
    if ir == 0: C.legend(fontsize=6, loc='upper right')
fig.suptitle(': expectation signal during the delay (context-aligned) vs instruction response', fontsize=10, y=0.985)
savefig_all(fig, 'Fig_expectation_context_vs_instruction')

# %% [markdown]
# ## 4. Part 2 - instruction-aligned z-rate by delay length and reset, group level (Fig 2a,b style)
# Units need >= 5 trials in each group of the split (within context; the two conditions of the plan context are pooled; the median split is made within session x condition as in Part B). Wilcoxon signed-rank (two-sided, paired, units valid for both groups), per-unit mean z-rate in [-300,0), [0,100), [100,200) ms (window convention [t0,t1) as fixed for Fig 2a,b).

# %%
T2 = np.arange(-300, 600)
rows = []; trace_rows = []; cnt_rows = []; unit_rows = []
for r in ('PL', 'MD'):
    for c_ in ('plan', 'defer'):
        for sp, (la, lb) in SPL.items():
            za, zb = Z2[(c_, sp, 'A')], Z2[(c_, sp, 'B')]; na, nb = N2[(c_, sp, 'A')], N2[(c_, sp, 'B')]
            sel = (REG == r) & np.isfinite(za[:, 0]) & np.isfinite(zb[:, 0]); n = int(sel.sum())
            cnt_rows.append(dict(region=r, context=c_, split=sp, n_units_region=int((REG == r).sum()), n_units_valid=n, group_A=la, group_B=lb, median_trials_unit_A=float(np.median(na[sel])), median_trials_unit_B=float(np.median(nb[sel])), total_trials_unit_A=int(na[sel].sum()), total_trials_unit_B=int(nb[sel].sum())))
            for gname, lab, zz in (('A', la, za), ('B', lb, zb)):
                m = zz[sel].mean(0); sem = zz[sel].std(0) / np.sqrt(n)
                for i, tt in enumerate(T2): trace_rows.append(dict(region=r, context=c_, split=sp, group=lab, time_ms=int(tt), mean_z=m[i], sem_z=sem[i], n_units=n))
            for a, b in ((-300, 0), (0, 100), (100, 200)):
                w = (T2 >= a) & (T2 < b); x = za[sel][:, w].mean(1); y = zb[sel][:, w].mean(1); W_ = stats.wilcoxon(x, y)
                rows.append(dict(region=r, context=c_, split=sp, window=f'{a}...{b} ms', n_units=n, group_A=la, group_B=lb, mean_z_A=x.mean(), mean_z_B=y.mean(), mean_diff_A_minus_B=(x - y).mean(), median_diff_A_minus_B=np.median(x - y), n_units_A_gt_B=int((x > y).sum()), wilcoxon_W=float(W_.statistic), wilcoxon_p=float(W_.pvalue)))
                for un, xx, yy in zip(meta.unit[sel], x, y): unit_rows.append(dict(region=r, context=c_, split=sp, window=f'{a}...{b} ms', unit=un, z_A=xx, z_B=yy))
S2 = pd.DataFrame(rows); S2.to_csv(RES / 'part2_stats.csv', index=False); pd.DataFrame(trace_rows).to_csv(RES / 'part2_traces.csv', index=False); CNT = pd.DataFrame(cnt_rows); CNT.to_csv(RES / 'part2_unit_trial_counts.csv', index=False)
pd.DataFrame(unit_rows).to_csv(RES / 'part2_unit_window_means.csv', index=False)
print(CNT.round(1).to_string(index=False)); print(S2.round(4).to_string(index=False))

# %%
COL2 = {'short': plt.get_cmap('tab10')(0), 'long': plt.get_cmap('tab10')(3), 'no_reset': plt.get_cmap('tab10')(2), 'reset': plt.get_cmap('tab10')(4)}
def ptxt(v): return '$p<0.001$' if v < 0.001 else f'$p={v:.3f}$'
fig, axs = plt.subplots(2, 4, figsize=(15, 6.6), sharex=True)
cols = [('plan', 'delay'), ('defer', 'delay'), ('plan', 'reset'), ('defer', 'reset')]
for ir, r in enumerate(('PL', 'MD')):
    ymin = np.inf; ymax = -np.inf
    for ic_, (c_, sp) in enumerate(cols):
        ax = axs[ir, ic_]; la, lb = SPL[sp]; za, zb = Z2[(c_, sp, 'A')], Z2[(c_, sp, 'B')]; sel = (REG == r) & np.isfinite(za[:, 0]) & np.isfinite(zb[:, 0]); n = int(sel.sum())
        for lab, zz in ((la, za), (lb, zb)):
            m = zz[sel].mean(0); sem = zz[sel].std(0) / np.sqrt(n); ax.plot(T2, m, color=COL2[lab], label=lab.replace('_', ' ')); ax.fill_between(T2, m + sem, m - sem, color=COL2[lab], alpha=0.12, lw=0); ymin = min(ymin, (m - sem).min()); ymax = max(ymax, (m + sem).max())
        ax.axvline(0, ls='--', color='tab:grey'); ax.axvspan(0, 100, color='k', alpha=0.04, lw=0); ax.axvspan(100, 200, color='k', alpha=0.08, lw=0)
        txt = '\n'.join(f'{w}: {ptxt(S2[(S2.region == r) & (S2.context == c_) & (S2.split == sp) & (S2.window == w)].wilcoxon_p.iloc[0])}' for w in ('-300...0 ms', '0...100 ms', '100...200 ms'))
        txt = txt.replace('...', '-'); ax.text(0.98, 0.04, txt, transform=ax.transAxes, ha='right', va='bottom', fontsize=6.5)
        ax.set_title(f'{r} {c_}: ' + ('short vs long delay' if sp == 'delay' else 'no reset vs reset') + f', $n_{{unit}}={n}$', fontsize=8); ax.legend(fontsize=6, loc='upper left')
        if ic_ == 0: ax.set_ylabel('FR [z]')
        if ir == 1: ax.set_xlabel('time from instruction [ms]')
    for ax in axs[ir]: ax.set_ylim(ymin - 0.03 * (ymax - ymin), ymax + 0.03 * (ymax - ymin))
fig.suptitle(' Part B at group level: instruction-aligned z-rate by delay length and reset (mean $\\pm$ SEM across units; Wilcoxon signed-rank, as Fig 2a,b)', fontsize=9)
fig.tight_layout(rect=(0, 0, 1, 0.96)); savefig_all(fig, 'Fig_partB_group_rates')
print('done')

# %% [markdown]
# # Follow-up: (1) reset / no-reset control for Part 1; (2) Part 2 redone as Fig 2a-d for four trial subsets
# **Data and z-scoring as above** (same 629 PL / 420 MD units, correct trials with the unit alive, sd = 25 ms, baseline = grey-aligned -200..-1 ms). Subsets: `noreset` = n_resets_delay == 0, `reset` = n_resets_delay >= 1, `short` / `long` = delay median split within session x condition (as Part B), `all` = all correct trials (reference = original figure).
# **(1) Control for Part 1 (no masking).** Context-onset-aligned average z-rate (same z-rate as Fig 2a,b, -200...1400 ms) of no-reset (n_resets_delay == 0) and of reset (>= 1) trials, **not masked at instruction onset**, i.e. including the instruction response, per region and context (defer, Lp, Rp, all). The instruction-triggered average of the same trials (`icue_aligned`) is shifted by 683 ms (median ctx_to_ins of no-reset trials) and overlaid; descriptive comparison (max |difference|, RMS, Pearson r) for tau = -200...600 ms and 0...600 ms. A trial contributes at a time bin wherever `ccue_aligned` (t < 700 ms) or `icue_aligned` (t >= 700 ms, tau = t - ctx_to_ins in -700...699 ms) covers it; trials per bin (coverage) and the distribution of ctx_to_ins are shown underneath. Rules as before: >= 5 trials per unit and bin, >= 20 units per population bin.
# **(2) Fig 2a-d for each subset.** Plotting and statistics code of the original panels (kernel_sweep_fig2af`, sigma = 25 ms: `draw_fr`, `heat`, `draw_dfr`, `find_pk`/`all_peaks`, Wilcoxon on per-unit [0,100) and [100,200) ms means, Lp-Ld and Rp-Rd; a = context-aligned by context cue type (defer / prep left / prep right, -200..600 ms) and b = instruction-aligned (lp, ld, rp, rd, -200..400 ms); c,d = dFR/dt of the condition-averaged z-rate with heat map sorted by rate peak). Only the trial subset changes. A unit is included in a subset if it has >= 5 trials of the subset in each of lp, ld, rp, rd (the same units are used for panels a-d of that subset); n units is stated on every panel.

# %%
SUBS = ['all', 'short', 'long', 'noreset', 'reset']; CND4 = ['lp', 'ld', 'rp', 'rd']; CTC = {'wn': ('ld', 'rd'), 'lpn': ('lp',), 'hpn': ('rp',)}
GC2 = ['lp', 'rp', 'defer', 'all']; CSUB = ['noreset', 'reset']; XMAX = 1280
ZI4 = {s: {c: [] for c in CND4} for s in SUBS}; ZX = {s: {k: [] for k in CTC} for s in SUBS}
ZCm = {s: {g: [] for g in GC2} for s in CSUB}; ZIm = {s: {g: [] for g in GC2} for s in ('noreset', 'reset')}; NTRm = {s: {g: {} for g in GC2} for s in CSUB}
def zplain(W, A, bm, bs):
    S = np.matmul(W[:, None, :], A)[:, 0, :].astype(np.float64); N = W.sum(1).astype(np.float64)
    out = np.full(S.shape, np.nan); ok = N >= MINN
    if ok.any(): out[ok] = zs(smooth(S[ok] / N[ok, None]), bm[ok], bs[ok])
    return out
meta2 = []; t0 = time.time()
for s in inc:
    ds = xr.open_zarr(ZARR / f'{s}.zarr'); t = tr[tr.session == s].reset_index(drop=True)
    assert len(ds.trial) == len(t) and (ds['icue_start'].values == t.icue_start.values).all() and (ds['ccue_start'].values == t.ccue_start.values).all(), s
    nm = ds['name'].values.astype(str); keep = np.array([n in reg_of for n in nm])
    if not keep.any(): continue
    U = int(keep.sum()); J = len(t)
    cc = ds['ccue_aligned'].values[keep].astype(np.float32); ic = ds['icue_aligned'].values[keep].astype(np.float32); gr = ds['grey_aligned'].values[keep].astype(np.float32)
    alive = (ds['alive'].values[keep] == 'True'); corr = (t.te == 'correct').values; c2i = (t.icue_start - t.ccue_start).values
    meta2 += list(nm[keep])
    W = (corr[None, :] & alive).astype(np.float32); S = np.matmul(W[:, None, :], gr)[:, 0, :].astype(np.float64); N = W.sum(1)[:, None].astype(np.float64)
    bl = smooth(S / np.maximum(N, 1))[:, 500:700]; bm, bs = bl.mean(1), bl.std(1)
    cnd = t.cnd.astype(str).values; nres = t.n_resets_delay.values
    med = t[corr].groupby('cnd', observed=True).delay_len.median(); longm = (t.delay_len.values > t.cnd.map(med).astype(float).values)
    SM = {'all': np.ones(J, bool), 'short': ~longm, 'long': longm, 'noreset': nres == 0, 'reset': nres > 0}
    gm = grp_masks(t)
    def Wm(mask): return ((corr & mask)[None, :] & alive).astype(np.float32)
    for sub in SUBS:                                                           # Fig 2a-d inputs
        for c_ in CND4: ZI4[sub][c_].append(zplain(Wm(gm[c_] & SM[sub]), ic, bm, bs))
        for k, cs in CTC.items(): ZX[sub][k].append(zplain(Wm(np.isin(cnd, cs) & SM[sub]), cc, bm, bs))
    for sub in ('noreset', 'reset'):                                           # instruction-aligned response of the reset groups
        for g in GC2: ZIm[sub][g].append(zplain(Wm(gm[g] & SM[sub]), ic, bm, bs))
    X = np.zeros((U, J, L_C), np.float32); V = np.zeros((J, L_C), bool)        # context-aligned, NOT masked: every sample covered by ccue_aligned (t < 700) or icue_aligned (t >= 700)
    X[:, :, :1400] = cc; V[:, :1400] = True
    for j in range(J):
        lo = max(700, c2i[j] - 700); hi = min(c2i[j] + 700, TAX_C[-1] + 1)
        if hi > lo:
            tt = np.arange(lo, hi); assert (tt - c2i[j] + 700).min() >= 0 and (tt - c2i[j] + 700).max() <= 1399
            X[:, j, tt + 700] = ic[:, j, tt - c2i[j] + 700]; V[j, tt + 700] = True
    X *= V[None].astype(np.float32); Vf = V.astype(np.float32)
    for sub in CSUB:
        for g in GC2:
            msk = gm[g] & SM[sub]; Wg = Wm(msk)
            Sg = np.matmul(Wg[:, None, :], X)[:, 0, :]; Ng = Wg @ Vf
            ZCm[sub][g].append(zs(smooth_nan(rate(Sg, Ng, MINN)), bm, bs)); NTRm[sub][g][s] = (corr & msk).astype(np.float32) @ Vf
    del X
    print(s, U, round(time.time() - t0), 's', flush=True)
assert meta2 == list(meta.unit)
ZI4 = {s: {c: np.concatenate(v) for c, v in d_.items()} for s, d_ in ZI4.items()}; ZX = {s: {k: np.concatenate(v) for k, v in d_.items()} for s, d_ in ZX.items()}
ZCm = {s: {g: np.concatenate(v) for g, v in d_.items()} for s, d_ in ZCm.items()}; ZIm = {s: {g: np.concatenate(v) for g, v in d_.items()} for s, d_ in ZIm.items()}
# consistency with the first extraction: all-trial instruction z-rates where >= 5 trials exist
for c_ in CND4:
    ok = np.isfinite(ZI4['all'][c_]); assert np.nanmax(np.abs(ZI4['all'][c_][ok] - ZI[c_][ok])) < 1e-9
print('subset extraction done; all-trial instruction z-rates identical to the first extraction')

# %% [markdown]
# ## 6. Control for Part 1: no-reset vs reset trials, context-aligned average WITHOUT masking, with the instruction-triggered average of the same trials shifted by 683 ms

# %%
NTRRm = {(sub, r, g): sum(NTRm[sub][g][s_] for s_ in sess_reg[r]) for sub in CSUB for r in sess_reg for g in GC2}
SUBLAB = {'noreset': 'no-reset trials ($n_{resets}=0$)', 'reset': 'reset trials ($n_{resets}\\geq1$)'}
T_SH = int(round(T_EXP))
sp_rows = []
for sub, msk in (('noreset', dc.n_resets_delay == 0), ('reset', dc.n_resets_delay > 0)):
    for r in ('PL', 'MD'):
        v = dc[msk & dc.session.isin(sess_reg[r])].ctx_to_ins.values
        sp_rows.append(dict(subset=sub, region_sessions=r, n_trials=len(v), min=v.min(), q05=np.quantile(v, .05), q25=np.quantile(v, .25), median=np.median(v), q75=np.quantile(v, .75), q95=np.quantile(v, .95), max=v.max(), mean=v.mean(), sd=v.std(ddof=1), share_gt_1400=(v > 1400).mean(), share_gt_2000=(v > 2000).mean()))
SP = pd.DataFrame(sp_rows); SP.to_csv(RES / 'expectation_noreset_vs_reset_ctx_to_ins_spread.csv', index=False); print(SP.round(3).to_string(index=False))
trows = []
for sub in CSUB:
    for r in ('PL', 'MD'):
        sel = REG == r
        for g in GC2:
            m, sem, n = popstat(ZCm[sub][g], sel)
            for i, tt in enumerate(TAX_C):
                if -200 <= tt <= XMAX: trows.append(dict(region=r, subset=sub, group=g, alignment='context (unmasked)', time_ms=int(tt), mean_z=m[i], sem_z=sem[i], n_units=int(n[i]), n_trials_region=float(NTRRm[(sub, r, g)][i])))
            m, sem, n = popstat(ZIm[sub][g], sel)
            for i, tt in enumerate(TAX_I):
                if -600 <= tt <= 600: trows.append(dict(region=r, subset=sub, group=g, alignment='instruction (tau, unshifted)', time_ms=int(tt), mean_z=m[i], sem_z=sem[i], n_units=int(n[i]), n_trials_region=np.nan))
pd.DataFrame(trows).to_csv(RES / 'expectation_noreset_vs_reset_traces.csv', index=False)
cmp_rows = []
for sub in CSUB:
    for r in ('PL', 'MD'):
        sel = REG == r
        for g in GC2:
            mC, _, nC = popstat(ZCm[sub][g], sel, MIN_UNITS); mI, _, nI = popstat(ZIm[sub][g], sel, MIN_UNITS)
            for wname, (a_, b_) in (('tau -200..600 ms (t 483..1283)', (-200, 600)), ('tau 0..600 ms (t 683..1283)', (0, 600))):
                tau = np.arange(a_, b_ + 1); x = mC[tau + T_SH + 700]; y = mI[tau + 700]; ok = np.isfinite(x) & np.isfinite(y)
                if ok.sum() < 10: continue
                df_ = (x - y)[ok]; i_ = int(np.argmax(np.abs(df_)))
                cmp_rows.append(dict(subset=sub, region=r, group=g, window=wname, n_bins=int(ok.sum()), n_units_min_ctx=int(nC[tau + T_SH + 700][ok].min()), max_abs_diff_z=float(np.abs(df_).max()), tau_at_max_diff_ms=int(tau[ok][i_]), rms_diff_z=float(np.sqrt((df_ ** 2).mean())), mean_diff_ctx_minus_ins_z=float(df_.mean()),
                                     pearson_r=float(np.corrcoef(x[ok], y[ok])[0, 1]), peak_ctx_z=float(x[ok].max()), peak_ins_z=float(y[ok].max()), tau_peak_ctx_ms=int(tau[ok][np.argmax(x[ok])]), tau_peak_ins_ms=int(tau[ok][np.argmax(y[ok])]),
                                     sd_ins_trace_z=float(y[ok].std())))
CMP = pd.DataFrame(cmp_rows); CMP.to_csv(RES / 'expectation_noreset_vs_reset_comparison.csv', index=False)
pd.set_option('display.width', 260); pd.set_option('display.max_columns', 40)
print(CMP.round(3).to_string(index=False))
for sub in CSUB: print(sub, 'trials per bin (region level, all):', {r: {int(t_): float(NTRRm[(sub, r, 'all')][t_ + 700]) for t_ in (0, 400, 600, 683, 700, 900, 1283, 1400)} for r in ('PL', 'MD')})

# %%
fig = plt.figure(figsize=(15, 14.5)); outer = gridspec.GridSpec(2, 1, hspace=0.26, left=0.06, right=0.985, top=0.93, bottom=0.05)
gsr = [gridspec.GridSpecFromSubplotSpec(3, 2, subplot_spec=outer[i], height_ratios=[3.2, 1, 1], hspace=0.12, wspace=0.16) for i in range(2)]
tcx = (TAX_C >= -200) & (TAX_C <= XMAX); LST = {'defer': '-', 'lp': '-', 'rp': '-', 'all': '-'}
from matplotlib.lines import Line2D
for ir, r in enumerate(('PL', 'MD')):
    sel = REG == r; gs = gsr[ir]; A0 = fig.add_subplot(gs[0, 0]); A1 = fig.add_subplot(gs[0, 1], sharey=A0)
    for ic_, (A, sub) in enumerate(((A0, 'noreset'), (A1, 'reset'))):
        N_ = fig.add_subplot(gs[1, ic_], sharex=A); H_ = fig.add_subplot(gs[2, ic_], sharex=A)
        for g in ['defer', 'lp', 'rp', 'all']:
            m, sem, n = popstat(ZCm[sub][g], sel, MIN_UNITS); lw_ = 1.6 if g != 'all' else 1.3
            A.plot(TAX_C[tcx], m[tcx], color=COL[g], lw=lw_, ls='-' if g != 'all' else '-'); A.fill_between(TAX_C[tcx], (m + sem)[tcx], (m - sem)[tcx], color=COL[g], alpha=0.1, lw=0)
            mI, semI, nI = popstat(ZIm[sub][g], sel, MIN_UNITS); tsh = TAX_I + T_SH; w_ = (tsh >= -200) & (tsh <= XMAX) & (TAX_I >= -600) & (TAX_I <= 600)     # |tau| > 600 ms: within 4 sd of the array edge (zero-padded smoothing), not shown
            A.plot(tsh[w_], mI[w_], color=COL[g], lw=1.0, ls=(0, (3, 2)), alpha=0.95)
            N_.plot(TAX_C[tcx], NTRRm[(sub, r, g)][tcx], color=COL[g], lw=1.2, ls='-' if g != 'all' else '--')
        for x in (0, 100): A.axvline(x, ls='--', color='tab:grey', lw=0.8)
        A.axvline(T_SH, ls=':', color='tab:red', lw=1.3); N_.axvline(T_SH, ls=':', color='tab:red', lw=1.3); H_.axvline(T_SH, ls=':', color='tab:red', lw=1.3)
        A.set_title(f'{r}: {SUBLAB[sub]} - context-aligned (solid, unmasked) and instruction-triggered average shifted by {T_SH} ms (dashed)', fontsize=7.5)
        plt.setp(A.get_xticklabels(), visible=False); plt.setp(N_.get_xticklabels(), visible=False); N_.set_ylabel('trials / bin'); H_.set_ylabel('fraction of trials'); H_.set_xlabel('time from context-cue onset [ms]  (histogram: actual instruction time, ctx\\_to\\_ins)')
        v = dc[(dc.n_resets_delay == 0 if sub == 'noreset' else dc.n_resets_delay > 0) & dc.session.isin(sess_reg[r])].ctx_to_ins.values
        bins = np.arange(0, XMAX + 20, 20); H_.hist(np.clip(v, 0, XMAX + 10), bins=bins, weights=np.ones(len(v)) / len(v), color='0.4')
        H_.text(0.98, 0.95, f'$n={len(v)}$; median {np.median(v):.0f}, IQR {np.quantile(v, .25):.0f}-{np.quantile(v, .75):.0f}, range {v.min()}-{v.max()} ms' + (f'; {100 * (v > XMAX).mean():.1f}\\% $>{XMAX}$ ms (last bin)' if (v > XMAX).any() else ''), transform=H_.transAxes, ha='right', va='top', fontsize=6.5)
        A.set_xlim(-200, XMAX)
        if ic_ == 0: A.set_ylabel('FR [z]')
    if ir == 0:
        hd = [Line2D([0], [0], color=COL[g], label=LAB[g]) for g in ['defer', 'lp', 'rp', 'all']] + [Line2D([0], [0], color='k', ls='-', label='context-aligned'), Line2D([0], [0], color='k', ls=(0, (3, 2)), label=f'instruction-triggered, shifted {T_SH} ms'), Line2D([0], [0], color='tab:red', ls=':', label=f'{T_SH} ms (median ctx_to_ins, no reset)'.replace('_', '\\_'))]
        A0.legend(handles=hd, fontsize=6, loc='upper right', ncol=2)
fig.suptitle(' control: context-aligned z-rate without masking (incl. the instruction response), no-reset vs reset trials, with the instruction-triggered average of the same trials shifted by 683 ms', fontsize=9.5, y=0.985)
savefig_all(fig, 'Fig_expectation_noreset_vs_reset')

# %% [markdown]
# ## 7. Part 2 as Fig 2a-d: Wilcoxon and dFR/dt peaks per trial subset

# %%
from scipy.signal import find_peaks
TIm = (TAX_I >= -200) & (TAX_I < 400); TCm = (TAX_I >= -200) & (TAX_I < 600); T_INS = TAX_I[TIm]; T_CTX = TAX_I[TCm]; TD = T_INS[:-1]
ZIA = {s: {c: v[:, TIm] for c, v in d_.items()} for s, d_ in ZI4.items()}; ZXA = {s: {k: v[:, TCm] for k, v in d_.items()} for s, d_ in ZX.items()}
def incl(sub):
    ok = np.ones(len(REG), bool)
    for c_ in CND4: ok &= np.isfinite(ZIA[sub][c_][:, 0])
    for k in CTC: ok &= np.isfinite(ZXA[sub][k][:, 0])
    return ok
INC = {sub: incl(sub) for sub in SUBS}
for sub in SUBS: print(sub, 'units included PL/MD:', int((INC[sub] & (REG == 'PL')).sum()), int((INC[sub] & (REG == 'MD')).sum()))
assert INC['all'][REG == 'PL'].all() and INC['all'][REG == 'MD'].all()
def _peaks(m, t, prom=0.10):
    w = (t >= 0) & (t <= 250); mw = m[w]
    pk, _ = find_peaks(np.r_[mw.min(), mw, mw.min()], prominence=prom * np.ptp(mw)); pk = pk - 1
    return t[w][pk], mw[pk]
def find_pk(m, t, a, b, prom=0.10):
    tp, vp = _peaks(m, t, prom); s_ = (tp >= a) & (tp <= b)
    return float(tp[s_][np.argmax(vp[s_])]) if s_.any() else np.nan
def all_peaks(m, t, a=0, b=200, prom=0.10):
    tp, vp = _peaks(m, t, prom); return [float(x) for x in tp[(tp >= a) & (tp <= b)]]
WILS = {}; DFRS = {}; ARR = {}
for sub in SUBS:
    for reg in ('PL', 'MD'):
        sel = INC[sub] & (REG == reg); n = int(sel.sum())
        ARR[sub, reg] = dict(ctx={k: ZXA[sub][k][sel] for k in CTC}, ins={c_: ZIA[sub][c_][sel] for c_ in CND4}, n=n)
        for (a, b) in ((0, 100), (100, 200)):
            for (c1, c2) in (('lp', 'ld'), ('rp', 'rd')):
                w = (T_INS >= a) & (T_INS < b); x, y = ARR[sub, reg]['ins'][c1][:, w].mean(1), ARR[sub, reg]['ins'][c2][:, w].mean(1); W_ = stats.wilcoxon(x, y)
                WILS[sub, reg, a, b, c1, c2] = dict(n=n, W=float(W_.statistic), p=float(W_.pvalue), mean_diff=float((x - y).mean()), median_diff=float(np.median(x - y)), mean_A=float(x.mean()), mean_B=float(y.mean()))
        MF = np.stack([ARR[sub, reg]['ins'][c_] for c_ in CND4]).mean(0); d_ = np.diff(MF, axis=1); m = d_.mean(0); w0 = (T_INS >= 0) & (T_INS <= 250)
        DFRS[sub, reg] = dict(MF=MF, d=d_, m=m, n=n, p1=find_pk(m, TD, 0, 60), p2=find_pk(m, TD, 60, 200), allp=all_peaks(m, TD), glob=float(TD[(TD >= 0) & (TD <= 250)][np.argmax(m[(TD >= 0) & (TD <= 250)])]), zpk=float(T_INS[w0][np.argmax(MF.mean(0)[w0])]), zpk_val=float(MF.mean(0)[w0].max()))
pub_chk = DFRS['all', 'PL']['p1'], DFRS['all', 'PL']['p2'], DFRS['all', 'MD']['p1']
assert abs(pub_chk[0] - 12) <= 2 and abs(pub_chk[1] - 107) <= 2 and abs(pub_chk[2] - 46) <= 2, pub_chk
PUBW = {('PL', 0, 100, 'lp', 'ld'): '<0.001', ('PL', 0, 100, 'rp', 'rd'): '0.010', ('PL', 100, 200, 'lp', 'ld'): '0.090', ('PL', 100, 200, 'rp', 'rd'): '0.146'}
wrows = []
for (sub, reg, a, b, c1, c2), v in WILS.items():
    wrows.append(dict(subset=sub, region=reg, window=f'{a}-{b} ms', comparison=f'{c1}-{c2}', n_units=v['n'], mean_z_A=v['mean_A'], mean_z_B=v['mean_B'], mean_diff=v['mean_diff'], median_diff=v['median_diff'], wilcoxon_W=v['W'], wilcoxon_p=v['p'],
                      p_original=PUBW.get((reg, a, b, c1, c2), 'n.s.' if reg == 'MD' else ''), p_all_trials_recomputed=WILS['all', reg, a, b, c1, c2]['p']))
WT = pd.DataFrame(wrows); WT.to_csv(RES / 'fig2ad_wilcoxon_by_subset.csv', index=False)
PUBPK = {'PL': (12, 107), 'MD': (46, np.nan)}
prow = []
for (sub, reg), r_ in DFRS.items():
    prow.append(dict(subset=sub, region=reg, n_units=r_['n'], first_peak_0_60_ms=r_['p1'], second_peak_60_200_ms=r_['p2'], all_prominent_peaks_0_200_ms=', '.join('%g' % x for x in r_['allp']), global_dFRdt_max_0_250_ms=r_['glob'], z_rate_peak_time_0_250_ms=r_['zpk'], z_rate_peak_value=r_['zpk_val'],
                     original_first_peak_ms=PUBPK[reg][0], original_second_peak_ms=PUBPK[reg][1]))
PT = pd.DataFrame(prow); PT.to_csv(RES / 'fig2ad_dfr_peaks_by_subset.csv', index=False)
print(WT[['subset', 'region', 'window', 'comparison', 'n_units', 'mean_diff', 'wilcoxon_p', 'p_original']].round(4).to_string(index=False)); print(PT.round(2).to_string(index=False))

# %%
RC_AB = plt.rcParams.copy()
with mpl.rc_context():
    plt.style.use('default'); RC_CD = plt.rcParams.copy()
for d_ in (RC_AB, RC_CD): d_['pdf.fonttype'] = 42; d_['ps.fonttype'] = 42; d_['svg.fonttype'] = 'none'
cnd_map = {'lp': 'left prep', 'ld': 'left defr', 'rp': 'right prep', 'rd': 'right defr', 'wn': 'defer', 'lpn': 'prep left', 'hpn': 'prep right'}
tab20, tab10 = plt.get_cmap('tab20'), plt.get_cmap('tab10'); COL_INS = tab20(range(4)); COL_CTX = tab10([7, 0, 1]); CTCS = ['wn', 'lpn', 'hpn']
SUBNAME = {'all': 'all correct trials (original)', 'short': 'short delay', 'long': 'long delay', 'noreset': 'no reset', 'reset': 'reset'}
def sem_(a): return a.std(0) / np.sqrt(a.shape[0])
def ptxt(v): return '$p<0.001$' if v < 0.001 else f'$p={v:.3f}$'
def draw_fr(ax, sub, reg, kind, small=False):
    A_ = ARR[sub, reg]; n = A_['n']
    if kind == 'ccue': arrs = A_['ctx']; t = T_CTX; keys = CTCS; col = COL_CTX; vl = (0, 100); name = 'context'
    else: arrs = A_['ins']; t = T_INS; keys = CND4; col = COL_INS; vl = (0,); name = 'instruction'
    for x in vl: ax.axvline(x, ls='--', color='tab:grey')
    ax.set_prop_cycle(color=col)
    for k in keys:
        a = arrs[k]; m = a.mean(0); s_ = sem_(a); ax.plot(t, m, label=cnd_map[k]); ax.fill_between(t, m + s_, m - s_, alpha=0.1)
    ax.legend(); ax.set_xlabel('time from stimulus [ms]'); ax.set_ylabel('FR [z]')
    ax.set_title(f'{name}: firing rate across all units ({reg}, $n_{{unit}}={n}$)' if not small else f'{reg} {name}, $n={n}$', fontsize=8 if small else None)
    if kind == 'icue':
        for (a, b) in ((0, 100), (100, 200)): ax.axvspan(a, b, color='k', alpha=0.04, lw=0)
        txt = '\n'.join([f'{a}-{b} ms: Lp-Ld {ptxt(WILS[sub, reg, a, b, "lp", "ld"]["p"])}, Rp-Rd {ptxt(WILS[sub, reg, a, b, "rp", "rd"]["p"])}' for (a, b) in ((0, 100), (100, 200))])
        if small: ax.text(0.5, -0.5, txt, transform=ax.transAxes, ha='center', va='top', fontsize=5)
        else: ax.text(0.98, 0.04, txt, transform=ax.transAxes, ha='right', va='bottom', fontsize=7)
def draw_dfr(ax, sub, reg, small=False):
    r_ = DFRS[sub, reg]
    ax.plot(TD, r_['m'], color='k'); ax.axvline(x=0, color='gray', linestyle='--'); ax.set_xlabel('Time from instruction (ms)'); ax.set_xlim([-200, 400]); ax.set_ylabel('dFR/dt')
    ax.set_title(f'Temporal Derivative of Firing Rate ({reg})' if not small else f'{reg}', fontsize=8 if small else None)
    for v in all_peaks(r_['m'], TD, 0, 200): ax.plot([v], [r_['m'][TD == v][0]], 'o', color='tab:red', ms=3)
def heat(ax, sub, reg, fig):
    r_ = DFRS[sub, reg]; MF, d_ = r_['MF'], r_['d']; t0_ = np.where(T_INS >= 0)[0][0]
    idx = np.argsort(np.argmax(MF[:, t0_:], axis=1) + t0_)
    if reg == 'PL': vmax = np.percentile(np.abs(d_), 97); vmin = -vmax; vmin -= 0.025; vmax -= 0.025
    else: vmax = np.percentile(np.abs(d_), 98); vmin = -vmax
    im = ax.imshow(d_[idx, :], aspect='auto', cmap='bwr', origin='lower', vmin=vmin, vmax=vmax, extent=[T_INS[0], T_INS[-1], 0, MF.shape[0]])
    ax.axvline(x=0, color='gray', linestyle='--'); ax.invert_yaxis(); fig.colorbar(im, ax=ax, label='dF/dt'); ax.set_xlabel('Time from instruction (ms)'); ax.set_ylabel('Neuron')
    ax.set_title(f'Temporal Derivative of Firing Rate ({reg}, sorted by rate peak)', fontsize=8)
for sub in SUBS:
    fig = plt.figure(figsize=(11.6, 15.4)); outer = fig.add_gridspec(2, 1, height_ratios=[7.4, 8.0], hspace=0.16, left=0.07, right=0.97, top=0.95, bottom=0.04)
    gt = outer[0].subgridspec(2, 2, hspace=0.38, wspace=0.28); gb = outer[1].subgridspec(2, 2, height_ratios=[5, 1.4], hspace=0.3, wspace=0.42)
    for i, reg in enumerate(('PL', 'MD')):
        with mpl.rc_context(RC_AB):
            a1 = fig.add_subplot(gt[i, 0]); a2 = fig.add_subplot(gt[i, 1]); draw_fr(a1, sub, reg, 'ccue'); draw_fr(a2, sub, reg, 'icue')
            a1.annotate('ab'[i], xy=(-0.14, 1.08), xycoords='axes fraction', fontsize=14, fontweight='bold')
        with mpl.rc_context(RC_CD):
            h = fig.add_subplot(gb[0, i]); heat(h, sub, reg, fig); dd_ = fig.add_subplot(gb[1, i]); draw_dfr(dd_, sub, reg); h.annotate('cd'[i], xy=(-0.2, 1.08), xycoords='axes fraction', fontsize=14, fontweight='bold')
    with mpl.rc_context(RC_AB): fig.suptitle(f'Fig 2a-d  -  trial subset: {SUBNAME[sub]}  ($\\sigma=25$ ms)', fontsize=11)
    with mpl.rc_context(RC_AB): savefig_all(fig, {'all': 'Fig2ad_all_reference', 'short': 'Fig2ad_short', 'long': 'Fig2ad_long', 'noreset': 'Fig2ad_noreset', 'reset': 'Fig2ad_reset'}[sub])
# overview: rows = subsets, columns a-d (a, b: context | instruction epoch; c, d: dFR/dt); text sizes in points at the nominal figure width (18 in)
FS_T, FS_L, FS_K, FS_LG, FS_ROW, FS_P, FS_A = 11, 10, 9, 8, 12, 9, 14
from matplotlib.font_manager import FontProperties
def FP_B(sz): return FontProperties(family='DejaVu Sans', weight='bold', size=sz)
def draw_fr_ov(ax, sub, reg, kind):
    A_ = ARR[sub, reg]; n = A_['n']
    if kind == 'ccue': arrs = A_['ctx']; t = T_CTX; keys = CTCS; col = COL_CTX; vl = (0, 100); name = 'context'
    else: arrs = A_['ins']; t = T_INS; keys = CND4; col = COL_INS; vl = (0,); name = 'instruction'
    for x in vl: ax.axvline(x, ls='--', color='tab:grey', lw=1.0)
    ax.set_prop_cycle(color=col)
    for k in keys:
        a = arrs[k]; m = a.mean(0); s_ = sem_(a); ax.plot(t, m, label=cnd_map[k], lw=1.5); ax.fill_between(t, m + s_, m - s_, alpha=0.1)
    ax.legend(fontsize=FS_LG, loc='upper right', framealpha=0.6, borderpad=0.3, labelspacing=0.25, handlelength=1.4)
    ax.set_xlabel('time from stimulus [ms]', fontsize=FS_L); ax.set_ylabel('FR [z]', fontsize=FS_L)
    ax.set_title(f'{reg} {name}, $n_{{unit}}={n}$', fontsize=FS_T)
    if kind == 'icue':
        for (a, b) in ((0, 100), (100, 200)): ax.axvspan(a, b, color='k', alpha=0.04, lw=0)
        txt = '\n'.join([f'{a}-{b} ms: Lp-Ld {ptxt(WILS[sub, reg, a, b, "lp", "ld"]["p"])}, Rp-Rd {ptxt(WILS[sub, reg, a, b, "rp", "rd"]["p"])}' for (a, b) in ((0, 100), (100, 200))])
        ax.text(0.5, -0.30, txt, transform=ax.transAxes, ha='center', va='top', fontsize=FS_P, linespacing=1.25)
def draw_dfr_ov(ax, sub, reg):
    r_ = DFRS[sub, reg]
    ax.plot(TD, r_['m'], color='k', lw=1.5); ax.axvline(x=0, color='gray', linestyle='--', lw=1.0); ax.set_xlabel('time from instruction [ms]', fontsize=FS_L); ax.set_xlim([-200, 400]); ax.set_ylabel('dFR/dt', fontsize=FS_L)
    ax.set_title(f'{reg} dFR/dt', fontsize=FS_T)
    for v in all_peaks(r_['m'], TD, 0, 200): ax.plot([v], [r_['m'][TD == v][0]], 'o', color='tab:red', ms=5)
fig = plt.figure(figsize=(18, 16.2)); gs = fig.add_gridspec(len(SUBS), 6, hspace=0.72, wspace=0.36, width_ratios=[1, 1.3, 1, 1.3, 1, 1], left=0.066, right=0.992, top=0.965, bottom=0.05)
cols = [('a', 'PL', 'ccue'), ('a', 'PL', 'icue'), ('b', 'MD', 'ccue'), ('b', 'MD', 'icue'), ('c', 'PL', 'dfr'), ('d', 'MD', 'dfr')]
for i, sub in enumerate(SUBS):
    for j, (pan, reg, kind) in enumerate(cols):
        if pan in 'ab':
            with mpl.rc_context(RC_AB): ax = fig.add_subplot(gs[i, j]); draw_fr_ov(ax, sub, reg, kind)
        else:
            with mpl.rc_context(RC_CD): ax = fig.add_subplot(gs[i, j]); draw_dfr_ov(ax, sub, reg)
        ax.tick_params(labelsize=FS_K, pad=2)
        if i == 0 and j in (0, 2, 4, 5): ax.annotate(pan, xy=(-0.02, 1.2), xycoords='axes fraction', fontproperties=FP_B(FS_A), usetex=False)
        if j == 0: fig.text(0.014, ax.get_position().y0 + ax.get_position().height / 2, SUBNAME[sub].replace(' (original)', '\n(original)'), rotation=90, fontproperties=FP_B(FS_ROW), usetex=False, va='center', ha='center')
for ext in ('pdf', 'svg', 'png'): fig.savefig(FIG / f'Fig2ad_overview_by_subset.{ext}', dpi=300 if ext == 'png' else None)
plt.close(fig)
print('done follow-up')

# Instruction-locked responses of the DELAY split (short solid vs long dashed) with population dFR/dt overlay (Fig 2 style).
# Plot-only: per-unit arrays from dump_overview_arrays.py (unchanged nb_src.py code, asserted identical to the stored CSVs); Mann-Whitney bars/stars from the stored
# dFR/dt peaks from the stored results/fig2ad_dfr_peaks_by_subset.csv.
# Test (as the bin-wise plan-vs-defer test of the Fig 2e PEV panel): per region x condition (Lp, Ld, Rp, Rd) and per non-overlapping 20-ms bin from -100 to 400 ms after
# the instruction (25 bins; per-unit mean z-rate in the bin, sigma = 25 ms as plotted) two-sided Mann-Whitney U, short-delay units vs long-delay units (ALL units of each subset, independent
# samples), UNCORRECTED, alpha = 0.05; significant bins are marked by a black bar. No test on the population dFR/dt trace.
# (The earlier two-window version of this figure used results/subset_overlay_mannwhitney.csv; that table is kept.)
import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).resolve().parent))
from fig2style_helpers import *
from matplotlib.lines import Line2D
from scipy import stats
FS = 10; set_style(FS)
Z, meta, W_, P_ = load(); T = Z['T_INS']; assert T[0] == -200 and (np.diff(T) == 1).all() and T[-1] == 399
S1, S2 = 'short', 'long'; CONDS = [('lp', 'Lp'), ('ld', 'Ld'), ('rp', 'Rp'), ('rd', 'Rd')]; REGS = ['PL', 'MD']
BINS = [(a, a + 20) for a in range(-100, 400, 20)]; assert len(BINS) == 25
# ---- bin-wise two-sided Mann-Whitney U (independent samples, all units, uncorrected)
rows = []
for reg in REGS:
    for c_, cl in CONDS:
        A1, A2 = Z[f'{S1}|{reg}|ins|{c_}'], Z[f'{S2}|{reg}|ins|{c_}']; assert np.isfinite(A1).all() and np.isfinite(A2).all()
        for (a, b) in BINS:
            w = (T >= a) & (T < b); assert w.sum() == 20; x, y = A1[:, w].mean(1), A2[:, w].mean(1); U = stats.mannwhitneyu(x, y, alternative='two-sided')
            rows.append(dict(region=reg, cond=cl, bin_start=a, bin_end=b, n1=len(x), n2=len(y), U=float(U.statistic), p=float(U.pvalue), sig=bool(U.pvalue < 0.05), mean_z_short=float(x.mean()), mean_z_long=float(y.mean())))
BW = pd.DataFrame(rows); assert len(BW) == 200 and BW.groupby(['region', 'cond']).size().eq(25).all()
BW.to_csv(RES / 'delay_overlay_binwise_mannwhitney.csv', index=False)
# ---- stored peak times (CSV) == peaks drawn == expected text
def peaks_csv(sub, reg): return [float(v) for v in str(P_[(P_.subset == sub) & (P_.region == reg)].all_prominent_peaks_0_200_ms.iloc[0]).split(',')]
for sub in (S1, S2):
    for reg in REGS: assert peaks_csv(sub, reg) == [float(v) for v in meta[f'{sub}|{reg}']['allp']], (sub, reg)
EXPECT = {('PL', S1): '13/110', ('PL', S2): '11/103', ('MD', S1): '46', ('MD', S2): '43'}
for (reg, sub), e in EXPECT.items(): assert '/'.join('%g' % v for v in peaks_csv(sub, reg)) == e, (reg, sub, e, peaks_csv(sub, reg))
# ---- layout
WP, GP, WD, GD, H, LM, RM, TM, BM, VG = 1.05, 0.20, 1.65, 0.80, 1.85, 0.95, 0.15, 0.95, 1.20, 0.95
xs = [LM + k * (WP + GP) for k in range(4)]; xd = xs[3] + WP + GD
FIGW = xd + WD + RM; FIGH = TM + 2 * H + VG + BM
fig = plt.figure(figsize=(FIGW, FIGH))
YL = {r: ylims(Z, [S1, S2], r, 'ins', 0.74) for r in REGS}; YD = {r: dfr_ylim(Z, [S1, S2], r, 0.58) for r in REGS}
def ytop(ri): return BM + (1 - ri) * (H + VG) + H
def n_(sub, reg): return meta[f'{sub}|{reg}']['n']
for ri, reg in enumerate(REGS):
    for k, (c_, cl) in enumerate(CONDS):
        ax = fig.add_axes([xs[k] / FIGW, (ytop(ri) - H) / FIGH, WP / FIGW, H / FIGH])
        ax.axvspan(0, 400, color='0.5', alpha=0.12, lw=0); ax.axvline(0, color='k', ls='--', lw=1.2)
        for sub, ls in ((S1, '-'), (S2, (0, (4, 2)))):
            a_ = Z[f'{sub}|{reg}|ins|{c_}']; m = a_.mean(0); se = sem_(a_)
            ln, = ax.plot(T, m, color=COL_INS[c_], lw=1.8, ls=ls); ln.set_gid(f'{sub}|{reg}|ins|{c_}'); ax.fill_between(T, m + se, m - se, color=COL_INS[c_], alpha=0.15, lw=0)
        ax.set_xlim(-100, 400); ax.set_ylim(*YL[reg]); ax.xaxis.set_major_locator(FixedLocator([0, 200, 400])); ax.yaxis.set_major_locator(MaxNLocator(4, integer=True))
        if k > 0: ax.set_yticklabels([]); ax.tick_params(axis='y', length=0); ax.spines['left'].set_visible(False)
        else: ax.set_ylabel('Firing rate (z)')
        sg = BW[(BW.region == reg) & (BW.cond == cl) & BW.sig]; runs = []                   # significant 20-ms bins: black bar near the top, no stars (as the Fig 2e PEV test); adjacent bins drawn as one bar
        for _, r_ in sg.iterrows():
            if runs and runs[-1][1] == r_.bin_start: runs[-1][1] = r_.bin_end
            else: runs.append([r_.bin_start, r_.bin_end])
        for a, b in runs: ax.plot([a, b], [0.93, 0.93], color='k', lw=2.6, solid_capstyle='butt', transform=ax.get_xaxis_transform(), clip_on=False)
        if ri == 0: ax.set_title(cl, fontsize=FS + 1, pad=4)
    # dFR/dt overlay (population, all conditions pooled): short solid with arrows from the top, long dashed with arrows from the bottom
    ad = fig.add_axes([xd / FIGW, (ytop(ri) - H) / FIGH, WD / FIGW, H / FIGH]); dfr_axes(ad, YD[reg])
    draw_dfr(ad, Z, meta, S1, reg, YD[reg], ls='-', arrows='down', zorder=3); draw_dfr(ad, Z, meta, S2, reg, YD[reg], ls=(0, (4, 2)), arrows='up', zorder=3)
    ad.xaxis.set_major_locator(FixedLocator([-200, 0, 200, 400])); ad.set_ylabel('dFR/dt')
    txt = '\n'.join(f"{s} {'/'.join('%g' % v for v in meta[f'{s}|{reg}']['allp'])} ms" for s in (S1, S2))
    ad.text(0.97, 0.97, txt, transform=ad.transAxes, ha='right', va='top', fontsize=FS, linespacing=1.15, zorder=6, bbox=dict(boxstyle='square,pad=0.15', fc='white', ec='none', alpha=0.85))
    if ri == 0: ad.set_title('dFR/dt', fontsize=FS + 1, pad=4)
    else: ad.set_xlabel('Time (ms)')
    fig.text(xs[0] / FIGW, (ytop(ri) + 0.30) / FIGH, f'{reg} (n = {n_(S1, reg)} short / {n_(S2, reg)} long)', ha='left', va='bottom', fontsize=12, fontweight='bold')
    fig.text(0.03 / FIGW, (ytop(ri) + 0.30) / FIGH, 'ab'[ri], fontsize=12, fontweight='bold', ha='left', va='bottom')
fig.text(0.5, 1 - 0.10 / FIGH, 'Instruction responses after short and long delays', ha='center', va='top', fontsize=12, fontweight='bold')   # figure title (Fig. S3)
fig.text((xs[0] + (xs[3] + WP - xs[0]) / 2) / FIGW, (BM - 0.55) / FIGH, 'Time from instruction (ms)', ha='center', va='top', fontsize=FS)
hs = [Line2D([], [], color='k', lw=1.8), Line2D([], [], color='k', lw=1.8, ls=(0, (4, 2))), Line2D([], [], color='k', lw=2.6)]
fig.legend(hs, ['solid: short delay', 'dashed: long delay', 'black bars: 20-ms bins with p < 0.05, Mann-Whitney U, uncorrected'], loc='lower center', bbox_to_anchor=(0.5, 0.01 / FIGH), ncol=3, frameon=False, fontsize=FS, handlelength=2.0, columnspacing=1.4, handletextpad=0.5)
n_chk = verify_plotted(fig, Z)
LN = {ln.get_gid(): np.asarray(ln.get_ydata(), float) for ax in fig.axes for ln in ax.lines if ln.get_gid()}
for _, r_ in BW.iterrows():       # plotted bin means == bin means of the test table
    w = (T >= r_.bin_start) & (T < r_.bin_end); cd = {'Lp': 'lp', 'Ld': 'ld', 'Rp': 'rp', 'Rd': 'rd'}[r_.cond]
    assert np.isclose(LN[f'{S1}|{r_.region}|ins|{cd}'][w].mean(), r_.mean_z_short, rtol=1e-9, atol=1e-12) and np.isclose(LN[f'{S2}|{r_.region}|ins|{cd}'][w].mean(), r_.mean_z_long, rtol=1e-9, atol=1e-12)
assert (BW.n1 == BW.region.map(lambda r: n_(S1, r))).all() and (BW.n2 == BW.region.map(lambda r: n_(S2, r))).all()
for ext in ('pdf', 'png', 'svg'): fig.savefig(FIG / f'Fig2_instruction_delay_overlay.{ext}', dpi=300 if ext == 'png' else None)
sizes = sorted({round(t.get_fontsize(), 1) for t in fig.findobj(mpl.text.Text) if t.get_text().strip()})
print('curves verified:', n_chk, '| font sizes (pt):', sizes, '| figure in:', round(FIGW, 2), 'x', round(FIGH, 2), '=', round(FIGW * 25.4), 'mm wide | significant bins:', int(BW.sig.sum()), 'of', len(BW))

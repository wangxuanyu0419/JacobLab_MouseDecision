# Shared helpers for the compact Fig 2a-d overview and the instruction-by-split figure ( analysis).
# Plot-only: reads the per-unit arrays dumped by dump_overview_arrays.py (unchanged nb_src.py code, identical to the stored CSVs) and the
# stored Wilcoxon / peak CSVs of delay_activity/results. Style follows Fig 2 (Arial, white background, no top/right spines,
# condition-coloured text legends, dashed black line at 0, gray window shading, Lp-Ld / Rp-Rd significance bars with stars, arrows at dFR/dt peaks).
import json, numpy as np, pandas as pd
from pathlib import Path
import matplotlib as mpl; mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, FixedLocator

HERE = Path(__file__).resolve().parent; RES = HERE / 'results'; FIG = HERE / 'figures'
DUMP = Path('/mnt/storage/xuanyu/rebuttal_cache/R2_1c_fig2ad_dump')

def set_style(fs=10):
    mpl.rcdefaults()
    mpl.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'Liberation Sans', 'DejaVu Sans'], 'font.size': fs,
        'axes.labelsize': fs, 'axes.titlesize': fs + 1, 'xtick.labelsize': fs, 'ytick.labelsize': fs, 'legend.fontsize': fs,
        'axes.facecolor': 'white', 'figure.facecolor': 'white', 'axes.grid': False, 'axes.spines.top': False, 'axes.spines.right': False,
        'axes.linewidth': 1.0, 'xtick.direction': 'out', 'ytick.direction': 'out', 'xtick.major.size': 3.5, 'ytick.major.size': 3.5,
        'xtick.major.width': 1.0, 'ytick.major.width': 1.0, 'xtick.major.pad': 2, 'ytick.major.pad': 2, 'axes.labelpad': 2,
        'pdf.fonttype': 42, 'ps.fonttype': 42, 'svg.fonttype': 'none', 'mathtext.default': 'regular', 'text.usetex': False})

tab20, tab10 = plt.get_cmap('tab20'), plt.get_cmap('tab10')
COL_INS = {k: tab20(i) for i, k in enumerate(['lp', 'ld', 'rp', 'rd'])}          # original colours (as in nb_src.py: COL_INS = tab20[0:4])
COL_CTX = {'lpn': tab10(0), 'wn': tab10(7), 'hpn': tab10(1)}                    # context: prep left, defer, prep right (COL_CTX = tab10[7, 0, 1] in nb_src.py)
LAB_INS = {'lp': 'Lp', 'ld': 'Ld', 'rp': 'Rp', 'rd': 'Rd'}; LAB_CTX = {'lpn': 'Lp', 'wn': 'd', 'hpn': 'Rp'}
COL_REG = {'PL': '#ED1C24', 'MD': '#2E3192'}                                    # region colours sampled from the exported Fig 2 (c, d)
SUBLAB = {'all': 'All trials', 'short': 'Short delay', 'long': 'Long delay', 'noreset': 'No reset', 'reset': 'Reset'}

def load():
    Z = np.load(DUMP / 'fig2ad_subset_arrays.npz'); meta = json.load(open(DUMP / 'fig2ad_subset_meta.json'))
    W = pd.read_csv(RES / 'fig2ad_wilcoxon_by_subset.csv'); P = pd.read_csv(RES / 'fig2ad_dfr_peaks_by_subset.csv')
    # consistency of the dump with the stored outputs
    for (sub, reg), m in [(tuple(k.split('|')), v) for k, v in meta.items()]:
        row = P[(P.subset == sub) & (P.region == reg)].iloc[0]
        assert m['n'] == int(row.n_units) == int(W[(W.subset == sub) & (W.region == reg)].n_units.iloc[0]), (sub, reg)
        assert ', '.join('%g' % x for x in m['allp']) == str(row.all_prominent_peaks_0_200_ms), (sub, reg)
        assert Z[f'{sub}|{reg}|ins|lp'].shape[0] == m['n']
        MF = np.stack([Z[f'{sub}|{reg}|ins|{c}'] for c in ('lp', 'ld', 'rp', 'rd')]).mean(0)
        assert np.allclose(np.diff(MF, axis=1).mean(0), Z[f'{sub}|{reg}|dfr_m'], rtol=1e-9, atol=1e-12, equal_nan=True), (sub, reg)
    return Z, meta, W, P

def pstar(p): return '***' if p < 0.001 else '**' if p < 0.01 else '*' if p < 0.05 else ''

def sem_(a): return a.std(0) / np.sqrt(a.shape[0])          # same definition as nb_src.py

def ylims(Z, subs, reg, kind, top_frac):
    """shared y-limits over the displayed subsets of one region; the data occupy at most `top_frac` of the axis height"""
    lo, hi = np.inf, -np.inf
    for sub in subs:
        for k in (['lp', 'ld', 'rp', 'rd'] if kind == 'ins' else ['lpn', 'wn', 'hpn']):
            a = Z[f'{sub}|{reg}|{kind}|{k}']; m, s = a.mean(0), sem_(a); lo = min(lo, (m - s).min()); hi = max(hi, (m + s).max())
    lo = min(lo, 0) - 0.04 * (hi - min(lo, 0)); return lo, lo + (hi - lo) / top_frac

def text_legend(ax, keys, cols, labs, x, y, dy, ha='left', fs=10):
    for i, k in enumerate(keys): ax.text(x, y - i * dy, labs[k], color=cols[k], transform=ax.transAxes, ha=ha, va='top', fontsize=fs, fontweight='bold')

def draw_ctx(ax, Z, sub, reg, ylim, legend=False, nfs=10, n=None):
    t = Z['T_CTX']
    ax.axvspan(0, 100, color='0.5', alpha=0.12, lw=0); ax.axvline(0, color='k', ls='--', lw=1.2)
    for k in ('lpn', 'wn', 'hpn'):
        a = Z[f'{sub}|{reg}|ctx|{k}']; m = a.mean(0); s = sem_(a)
        ln, = ax.plot(t, m, color=COL_CTX[k], lw=1.8); ln.set_gid(f'{sub}|{reg}|ctx|{k}')
        ax.fill_between(t, m + s, m - s, color=COL_CTX[k], alpha=0.15, lw=0)
    ax.set_xlim(-200, 600); ax.set_ylim(*ylim); ax.xaxis.set_major_locator(FixedLocator([0, 200, 400, 600])); ax.yaxis.set_major_locator(MaxNLocator(4, integer=True))
    if legend: text_legend(ax, ['lpn', 'wn', 'hpn'], COL_CTX, LAB_CTX, 0.97, 0.97, 0.15, ha='right', fs=10)
    if n is not None: ax.text(0.97, 0.50 if legend else 0.97, f'n = {n}', transform=ax.transAxes, ha='right', va='top', fontsize=nfs)

def sig_bars(ax, W, sub, reg, ylevels, fs=11):
    """Fig 2a style: bar over the tested window (0-100, 100-200 ms) in the colour of the comparison, star label above; nothing if n.s."""
    out = []
    for comp, col, yl in (('lp-ld', COL_INS['lp'], ylevels[0]), ('rp-rd', COL_INS['rp'], ylevels[1])):
        for (a, b) in ((0, 100), (100, 200)):
            row = W[(W.subset == sub) & (W.region == reg) & (W.window == f'{a}-{b} ms') & (W.comparison == comp)]; assert len(row) == 1
            s = pstar(float(row.wilcoxon_p.iloc[0])); out.append((sub, reg, comp, a, b, float(row.wilcoxon_p.iloc[0]), s))
            if s:
                ax.plot([a + 3, b - 3], [yl, yl], color=col, lw=2.6, solid_capstyle='butt', transform=ax.get_xaxis_transform(), clip_on=False)
                ax.text((a + b) / 2, yl + 0.012, s, color=col, ha='center', va='bottom', fontsize=fs, transform=ax.get_xaxis_transform(), clip_on=False, linespacing=0.8)
    return out

def draw_ins(ax, Z, W, sub, reg, ylim, legend=False, n=None, nfs=10, n_pos=(0.97, 0.05), title_n=False):
    t = Z['T_INS']
    ax.axvspan(0, 400, color='0.5', alpha=0.12, lw=0); ax.axvline(0, color='k', ls='--', lw=1.2)
    for k in ('lp', 'ld', 'rp', 'rd'):
        a = Z[f'{sub}|{reg}|ins|{k}']; m = a.mean(0); s = sem_(a)
        ln, = ax.plot(t, m, color=COL_INS[k], lw=1.8); ln.set_gid(f'{sub}|{reg}|ins|{k}')
        ax.fill_between(t, m + s, m - s, color=COL_INS[k], alpha=0.15, lw=0)
    ax.set_xlim(-200, 400); ax.set_ylim(*ylim); ax.xaxis.set_major_locator(FixedLocator([-200, 0, 200, 400])); ax.yaxis.set_major_locator(MaxNLocator(4, integer=True))
    if legend: text_legend(ax, ['lp', 'ld', 'rp', 'rd'], COL_INS, LAB_INS, 0.03, 0.68, 0.13, ha='left', fs=10)
    if n is not None: ax.text(n_pos[0], n_pos[1], f'n = {n}', transform=ax.transAxes, ha='right', va='bottom', fontsize=nfs)
    return sig_bars(ax, W, sub, reg, (0.90, 0.75))

def draw_dfr(ax, Z, meta, sub, reg, ylim, ls='-', alpha=1.0, color=None, lw=1.8, arrows='down', zorder=3, tag=None):
    """dFR/dt (mean over units of the temporal derivative of the unit rate averaged over Lp, Ld, Rp, Rd)"""
    col = color or COL_REG[reg]; TD = Z['TD']; m = Z[f'{sub}|{reg}|dfr_m']
    ln, = ax.plot(TD, m, color=col, ls=ls, lw=lw, alpha=alpha, zorder=zorder); ln.set_gid(f'{sub}|{reg}|dfr_m')
    if arrows:
        for pk in meta[f'{sub}|{reg}']['allp']:
            y = m[TD == pk][0]; d = 0.045 * (ylim[1] - ylim[0])
            rg = ylim[1] - ylim[0]
            if arrows == 'down': ax.annotate('', xy=(pk, y + d), xytext=(pk, y + d + 0.13 * rg), arrowprops=dict(arrowstyle='-|>', color=col, lw=1.3, mutation_scale=9, shrinkA=0, shrinkB=0), zorder=zorder)
            else: ax.annotate('', xy=(pk, ylim[0] + 0.16 * rg), xytext=(pk, ylim[0] + 0.03 * rg), arrowprops=dict(arrowstyle='-|>', color=col, lw=1.3, mutation_scale=9, shrinkA=0, shrinkB=0), zorder=zorder)   # 'up': arrow from the bottom of the panel (second subset, dashed)

def dfr_axes(ax, ylim):
    ax.axvspan(0, 400, color='0.5', alpha=0.12, lw=0); ax.axvline(0, color='k', ls='--', lw=1.2)
    ax.set_xlim(-200, 400); ax.set_ylim(*ylim); ax.xaxis.set_major_locator(FixedLocator([-200, 0, 200, 400])); ax.yaxis.set_major_locator(MaxNLocator(3))

def dfr_ylim(Z, subs, reg, top_frac):
    lo = min(Z[f'{s}|{reg}|dfr_m'].min() for s in subs); hi = max(Z[f'{s}|{reg}|dfr_m'].max() for s in subs); lo = min(lo, 0) - 0.05 * (hi - lo)
    return lo, lo + (hi - lo) / top_frac

def verify_plotted(fig, Z):
    """every curve drawn with a gid must equal the stored array statistic exactly"""
    n_chk = 0
    for ax in fig.axes:
        for ln in ax.lines:
            g = ln.get_gid()
            if not g: continue
            ref = Z[g] if g.endswith('dfr_m') else Z[g].mean(0)
            assert np.array_equal(np.asarray(ln.get_ydata(), float), np.asarray(ref, float)), g
            n_chk += 1
    return n_chk

def key_legend(fig, y, extra=(), fs=10, ncol=None):
    """shared key (bottom): significance bars + star thresholds (+ optional line-style entries)"""
    from matplotlib.lines import Line2D
    hs = [Line2D([], [], color=COL_INS['lp'], lw=2.6), Line2D([], [], color=COL_INS['rp'], lw=2.6)] + [Line2D([], [], **kw) for kw, _ in extra]
    ls = ['Lp vs Ld', 'Rp vs Rd'] + [lab for _, lab in extra]
    hs.append(Line2D([], [], lw=0)); ls.append('Wilcoxon: * p<0.05, ** p<0.01, *** p<0.001')
    fig.legend(hs, ls, loc='lower center', bbox_to_anchor=(0.5, y), ncol=ncol or len(hs), frameon=False, fontsize=fs, handlelength=1.8, columnspacing=1.6, handletextpad=0.5)

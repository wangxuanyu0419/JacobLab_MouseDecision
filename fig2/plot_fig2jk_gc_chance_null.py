"""Fig 2j, k: chance level drawn as a null marker.
Reads results/gc_fraction_significant_stats.csv and the stored GC p-values via the original
GC/GC_significance.py functions. Layout, colours, bootstrap error bars and McNemar annotations as in
000Summary.ipynb c9 (condition order lp, ld, rp, rd)."""
import sys, os, random, warnings
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src", "shared"))
sys.path.insert(0, os.path.expanduser("~/Documents/xuanyu_mousedecision/Code/xuanyu/GC"))
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import rcParams
from matplotlib.lines import Line2D
import gc_stats as g
from GC_significance import process_pvalue_data, significance_bootstrap_error, mcneimartest   # original, unchanged
warnings.filterwarnings("ignore")
rcParams['pdf.fonttype'] = 42; rcParams['ps.fonttype'] = 42
plt.style.use("seaborn-v0_8-ticks" if "seaborn-v0_8-ticks" in plt.style.available else "seaborn-ticks")
OUT = "results"; GRAY = "0.45"; X_NULL = 0.2           # chance marker x offset to the right of each bar (bar + bootstrap error bar at x)
S = pd.read_csv(f"{OUT}/gc_fraction_significant_stats.csv").set_index(["epoch", "direction", "condition"])
sig_orig, connections = process_pvalue_data(path_to_results=g.GC_ROOT, path_to_sessions=g.GC_ROOT, threshold_pvalue=0.05)
random.seed(0)   # same seed as the notebook figure -> identical bootstrap error bars
col = {'lp': '#3375a2', 'rp': '#e1822c', 'd': '#808080', 'ld': '#b6c8e0', 'rd': '#edbb88'}
lab_c = ['lp', 'd', 'rp']; lab_i = ['lp', 'ld', 'rd', 'rp']
cfg = [(1, 0, 0, "PL-->PL", lab_c), (2, 0, 3, "MD-->MD", lab_c), (5, 0, 2, "PL-->MD", lab_c), (6, 0, 1, "MD-->PL", lab_c),
       (3, 1, 0, "PL-->PL", lab_i), (4, 1, 3, "MD-->MD", lab_i), (7, 1, 2, "PL-->MD", lab_i), (8, 1, 1, "MD-->PL", lab_i)]
fig = plt.figure(figsize=(15, 6.4), dpi=300)
fig.suptitle('Fraction of significant GC pairs: context epoch (columns 1-2) | instruction epoch (columns 3-4)', y=1.0)
n_checked = 0; lower_top = 0.0; lower_brk = 0.0
YLIM_LOW = (0, 14); BRK_LOW = 12.0     # lower row (PL<->MD): one shared y-axis fitted to the data
for idx, al, di, title, labs in cfg:
    ax = fig.add_subplot(2, 4, idx)
    dname = title.replace("-->", "->"); ep = "context" if al == 0 else "instruction"
    xaxis = [0, 1, 2] if al == 0 else [0, 1, 3, 2]
    lst = [sig_orig[al][j][di] for j in range(len(labs))]
    for i, cn in enumerate(labs):
        r = S.loc[(ep, dname, cn)]
        # the plotted bar and the chance interval are the values of the stored statistics
        assert len(lst[i]) == r.n_pairs and sum(lst[i]) == r.n_sig and abs(np.mean(lst[i]) - r.frac_sig) < 1e-12, (ep, dname, cn)
        assert abs(r.expected - 0.05) < 1e-12 and r.band_lo <= r.expected <= r.band_hi
        lo, hi = 100 * r.band_lo, 100 * r.band_hi
        ax.errorbar(x=xaxis[i], y=np.mean(lst[i]) * 100, yerr=significance_bootstrap_error(lst[i]), color=col[cn], fmt='o', markersize=4, zorder=3)
        ax.plot([xaxis[i] + X_NULL] * 2, [lo, hi], color=GRAY, lw=4, solid_capstyle='butt', zorder=2)   # exact binomial 2.5-97.5 % interval, no marker, no caps
        if idx >= 5: lower_top = max(lower_top, 100 * np.mean(lst[i]) + float(np.max(significance_bootstrap_error(lst[i]))), hi)
        n_checked += 1
    ax.set_xticks(xaxis); ax.set_xticklabels(labs)
    ax.set_title(f'{title} n={connections[di]}'); ax.set_ylabel('% significance')
    ax.set_xlim(-0.6, 3.6 if al == 1 else 2.6)
    if idx >= 5: ax.set_ylim(*YLIM_LOW); ax.set_yticks(np.arange(0, 15, 2))
    else: ax.set_ylim(0, 27)
    ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)
    last_y, y_max = (BRK_LOW if idx >= 5 else 21.0), 15
    pairs_ = sorted([(i, j) for i in range(len(labs)) for j in range(i + 1, len(labs))], key=lambda t: (t[1] - t[0] - 1))
    for i, j in pairs_:
        if al == 0 and i == 1:
            p = (mcneimartest(lst[i][:len(lst[i]) // 2], lst[j]) + mcneimartest(lst[i][len(lst[i]) // 2:], lst[j])) / 2
        elif al == 0 and j == 1:
            p = (mcneimartest(lst[i], lst[j][:len(lst[j]) // 2]) + mcneimartest(lst[i], lst[j][len(lst[j]) // 2:])) / 2
        else:
            p = mcneimartest(lst[i], lst[j])
        star = '***' if p < 0.001 else '**' if p < 0.01 else '*' if p < 0.05 else ''
        if star:
            x1, x2 = xaxis[i], xaxis[j]
            ax.plot([x1, x1, x2, x2], [last_y, last_y + 0.02 * y_max, last_y + 0.02 * y_max, last_y], color='k', lw=0.8)
            ax.text((x1 + x2) / 2, last_y + 0.015 * y_max, star, ha='center', fontsize=9, weight='bold')
            last_y += 0.05 * y_max
            if idx >= 5: lower_brk = max(lower_brk, last_y)
print('lower row: max(bar+bootstrap error, interval upper) = %.2f; bracket top = %.2f; ylim = %s' % (lower_top, lower_brk, YLIM_LOW))
assert lower_top < BRK_LOW - 0.3 and lower_brk < 13.0
print("bars and chance intervals checked against gc_fraction_significant_stats.csv:", n_checked)
assert n_checked == 28
leg = [Line2D([0], [0], color=GRAY, lw=4, solid_capstyle='butt', label='chance (5 %): binomial 95 % interval')]
fig.legend(handles=leg, loc='lower center', ncol=1, frameon=False, bbox_to_anchor=(0.5, -0.03))
fig.text(0.5, -0.075, 'Grey bar: exact binomial 2.5-97.5 % interval around the expected fraction under the null (5 %, as used in the stored statistics; exact P(p < 0.05) = 10/201 = 4.98 %) for the n pairs of the bar. '
         'McNemar test between conditions (unchanged): * p < 0.05; ** p < 0.01; *** p < 0.001.\n'
         'Exact binomial test vs 5 %: p < 1e-6 in all 28 conditions. BH-FDR (q = 0.05) over pairs: no pair survives at the 200-shuffle resolution (min p = 1/201).', ha='center', fontsize=8)
fig.tight_layout()
fig.savefig(f'{OUT}/Fig2jk_GC_significant_with_chance_null.pdf', format='pdf', bbox_inches='tight')
fig.savefig(f'{OUT}/Fig2jk_GC_significant_with_chance_null.png', format='png', bbox_inches='tight', dpi=300)
print("saved")

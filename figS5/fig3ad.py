"""movement-matched decoding: Fig 3a-d in ONE figure (layout of the original Fig 3a-d, as in hemisphere_balanced/Fig3_hemisphere_balanced, panels a-d only).
LAYOUT ONLY: all arrays are read from the stored results (cache scores of mm_sym.run_observed; original stored score files) - nothing is recomputed.
Rows: PL (a plan, c defer), MD (b plan, d defer); per panel top = diagonal accuracy (context / instruction aligned; movement-matched in colour, original all-trial curve in gray,
mean +/- SD over 100 shuffles), bottom = cross-temporal heatmap (square axes, viridis 0.5-0.8, shared colourbar).
With with_si=True (figure Fig3ad_movement_matched_with_SI) a narrow column of side-index histograms is added on the LEFT (next to the PL row: PL Lp, Rp, Ld, Rd; next to the MD row:
MD Lp, Rp, Ld, Rd; 0.1 bins, before = light gray, after mirror-bin balancing = region colour, semi-opaque, fraction of trials) and the movement-matched Fig 3k GA panel (plan, null A) on the RIGHT:
layout [SI column] [decoding a-d] [GA k].  GA values = stored results/ga_nullA_summary_lrp.csv (asserted against ga_per_shuffle_movement_matched.csv and nullA_ga_permutations_*.csv).  The histograms are computed from the stored side-index values (siaucctx600 of the decoding pool) and the stored resampling
(mm_sym.draw_cells with the seeds of the 100 observed-decoding shuffles; no new draws); 'after' = mean histogram over these 100 draws.  They are asserted against
results/movement_bias_by_condition.csv (n before / after, pooled mean side index before / after) and against the exact mirror symmetry of every draw."""
import pickle
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt, seaborn as sns
from matplotlib.lines import Line2D

CACHE = Path('/mnt/storage/xuanyu/rebuttal_cache/mm_symmetric')
PUBDIR = Path('/mnt/storage/xuanyu/xuanyu_mousedecision/svm_perm')
TC = np.arange(-588, 588, 25); NT = len(TC)
FS_T, FS_L, FS_K = 11, 10, 9
BLUE, GRAY = '#1f77b4', '0.55'
PANELS = [('a', 'PL', 'lrp', 'PL plan (Lp vs Rp)'), ('b', 'MD', 'lrp', 'MD plan (Lp vs Rp)'), ('c', 'PL', 'lrd', 'PL defer (Ld vs Rd)'), ('d', 'MD', 'lrd', 'MD defer (Ld vs Rd)')]
ALIGN = ('Context', 'Instruction')
SI_COND = [('PL', 'lrp', 'lp', 'Lp'), ('PL', 'lrp', 'rp', 'Rp'), ('PL', 'lrd', 'ld', 'Ld'), ('PL', 'lrd', 'rd', 'Rd'),
           ('MD', 'lrp', 'lp', 'Lp'), ('MD', 'lrp', 'rp', 'Rp'), ('MD', 'lrd', 'ld', 'Ld'), ('MD', 'lrd', 'rd', 'Rd')]
REGION_COL = {'PL': '#ED1C24', 'MD': '#2E3192'}      # region colours (red / navy; RGB sampled from the figure figure, as in plot_FigS4_top25.py); Fig 2 notebooks colour by condition, not region
GA_COL = {'PL': 'skyblue', 'MD': 'coral'}            # colours of the original Fig 3k (plot_lrp_only.py)
NDRAW = 100


def load():
    SC, PUB, NU = {}, {}, {}
    for _, region, case, _t in PANELS:
        z = np.load(CACHE / f'{region}_{case}_mirror_obs.npz'); SC[(region, case)] = z['scores'].astype(float); NU[(region, case)] = len(z['names'])
        with open(PUBDIR / f'svm_{case}_{region.lower()}.pkl', 'rb') as f: PUB[(region, case)] = pickle.load(f)['scores'][:, :2 * NT, :2 * NT]
        assert SC[(region, case)].shape == (100, 2 * NT, 2 * NT) and PUB[(region, case)].shape == (100, 2 * NT, 2 * NT)
    return SC, PUB, NU


def verify(SC, PUB, results_dir):
    """plotted curves == stored curve table (decoding_curves_movement_matched_vs_published.csv); heatmap = mean of the stored cache scores"""
    tab = pd.read_csv(Path(results_dir) / 'decoding_curves_movement_matched_vs_published.csv')
    tab.columns = tab.columns.str.replace('published', 'original'); worst = 0.0
    for pl, region, case, _ in PANELS:
        for b, al in enumerate(('context cue', 'instruction')):
            sl = slice(b * NT, (b + 1) * NT); sub = tab[(tab.panel == pl) & (tab.alignment == al)].sort_values('time_ms')
            assert len(sub) == NT and np.array_equal(sub.time_ms.values, TC)
            d = np.stack([np.diag(s) for s in SC[(region, case)]])[:, sl]; dp = np.stack([np.diag(s) for s in PUB[(region, case)]])[:, sl]
            for arr, col in ((d.mean(0), 'mm_mean'), (d.std(0), 'mm_sd'), (dp.mean(0), 'original_mean'), (dp.std(0), 'original_sd')):
                worst = max(worst, float(np.abs(arr - sub[col].values).max()))
    assert worst < 1e-9, worst
    return worst


def si_data(results_dir):
    """side-index histograms (0.1 bins on |SI|, mirror bins k = 0..9) before / after balancing per region x condition, pooled over sessions.
    before = decoding-pool trials; after = mean over the 100 stored draws (seeds (SEED, TAG_OBS, s, 0), s = 0..99, as in the notebook table).  Asserted against the stored table."""
    import mm_sym as M
    tab = pd.read_csv(Path(results_dir) / 'movement_bias_by_condition.csv'); out = {}
    for region in ('PL', 'MD'):
        for case in ('lrp', 'lrd'):
            d, pool = M.setup(region, case); cnds = M.E.case_cfg(case)['cnds']
            draws = [M.draw_cells(pool, (M.SEED, M.TAG_OBS, s, 0)) for s in range(NDRAW)]
            for icnd, cnd in enumerate(cnds):
                cells = [k for k in pool if k[0] == icnd]
                before = np.concatenate([pool[k]['si'] for k in cells]); sd, kb = M.mirror_bins(before)
                bp = np.array([((sd > 0) & (kb == b)).sum() for b in range(M.NB)], float); bn = np.array([((sd < 0) & (kb == b)).sum() for b in range(M.NB)], float)
                hp = np.zeros((NDRAW, M.NB)); hn = np.zeros((NDRAW, M.NB)); mean_after = []; n_after = []
                for j, dr in enumerate(draws):
                    a = np.concatenate([dr[k] for k in cells]); sa, ka = M.mirror_bins(a); mean_after.append(a.mean()); n_after.append(len(a))
                    assert (sa == 0).sum() == 0
                    for b in range(M.NB): hp[j, b] = ((sa > 0) & (ka == b)).sum(); hn[j, b] = ((sa < 0) & (ka == b)).sum()
                    assert np.array_equal(hp[j], hn[j]), (region, cnd, j)                          # exact mirror symmetry of every draw
                row = tab[(tab.region == region) & (tab.condition == cnd)]; assert len(row) == 1; row = row.iloc[0]
                assert len(before) == row.n_before and bp.sum() + bn.sum() == row.n_before
                assert all(n == row.n_after for n in n_after) and abs(hp.mean(0).sum() * 2 - row.n_after) < 1e-9
                assert abs(before.mean() - row.mean_SI_before) < 1e-9 and abs(np.mean(mean_after) - row.mean_SI_after) < 1e-9, (region, cnd)
                out[(region, cnd)] = dict(bp=bp, bn=bn, ap=hp.mean(0), an=hn.mean(0), n_before=int(row.n_before), n_after=int(row.n_after), mean_before=float(row.mean_SI_before), mean_after=float(row.mean_SI_after))
    return out


def ga_data(results_dir):
    """stored Fig 3k (plan, lrp) movement-matched GA with null A; asserted against the per-shuffle GA values and the stored null permutations"""
    from scipy.stats import sem
    R_ = Path(results_dir); gs = pd.read_csv(R_ / 'ga_nullA_summary_lrp.csv').set_index('region'); ps = pd.read_csv(R_ / 'ga_per_shuffle_movement_matched.csv'); out = {}
    for region in ('PL', 'MD'):
        g = gs.loc[region]; x = ps[f'GA_{region}_lrp'].values; nul = pd.read_csv(R_ / f'nullA_ga_permutations_{region}_lrp.csv')['GA'].values
        assert len(x) == 100 and len(nul) == g.n_perm == 1000
        assert abs(x.mean() - g.obs_GA) < 1e-12 and abs(sem(x) - g.obs_sem) < 1e-12, region
        assert abs(nul.mean() - g.null_mean) < 1e-12 and abs(np.percentile(nul, 2.5) - g.null_p2_5) < 1e-12 and abs(np.percentile(nul, 97.5) - g.null_p97_5) < 1e-12, region
        assert abs((((nul >= g.obs_GA).sum() + 1) / (len(nul) + 1)) - g.p_one_sided) < 1e-12
        out[region] = dict(obs=float(g.obs_GA), sem=float(g.obs_sem), null_mean=float(g.null_mean), lo=float(g.null_p2_5), hi=float(g.null_p97_5), stars=str(g.stars), p=float(g.p_one_sided))
    return out


def _main(out_dir, results_dir, with_si=False, stem='Fig3ad_movement_matched'):
    SC, PUB, NU = load(); worst = verify(SC, PUB, results_dir); SI = si_data(results_dir) if with_si else None; GA = ga_data(results_dir) if with_si else None
    matplotlib.rcdefaults()                                  # importing mm_sym (-> misc.svm) changes rcParams (usetex / serif); reset so that the figure style is identical to Fig3ad_movement_matched
    sns.set_style('ticks')
    plt.rcParams.update({'pdf.fonttype': 42, 'ps.fonttype': 42, 'font.size': FS_K, 'axes.titlesize': FS_L, 'axes.labelsize': FS_L, 'xtick.labelsize': FS_K, 'ytick.labelsize': FS_K, 'legend.fontsize': FS_K})
    # geometry in inches
    w, hc, gin, gpan, grow = 1.55, 0.95, 0.20, 0.75, 1.05           # heatmap/curve width = heatmap side, curve height, gap within panel pair, gap between panels, gap between PL and MD blocks
    left, right_cb, bottom, gap_ch, top_zone = 0.95, 0.95, 0.80, 0.18, 1.05
    si_w, si_gap, ga_w, ga_h = 1.45, 0.14, 1.45, 3.6
    si_x = 1.15                                            # left edge of the SI histogram column
    if with_si:
        left = si_x + si_w + 0.95; bottom = 1.05           # a-d start to the right of the SI column; 2-row legend below
        right_ga = 1.55 + ga_w + 0.25                       # tick labels / label of the GA axis + GA width + margin
    else:
        right_ga = 0.0
    W = left + 4 * w + 2 * gin + gpan + right_cb + right_ga
    H = bottom + 2 * (w + gap_ch + hc) + grow + top_zone
    fig = plt.figure(figsize=(W, H))
    def ax_at(x_in, y_in, wi, hi): return fig.add_axes([x_in / W, y_in / H, wi / W, hi / H])
    x0 = {0: left, 1: left + w + gin, 2: left + 2 * w + gin + gpan, 3: left + 3 * w + 2 * gin + gpan}
    y_heat = {'MD': bottom, 'PL': bottom + w + gap_ch + hc + grow}
    heat_axes, curve_axes = [], []
    for pl, region, case, ttl in PANELS:
        c0 = 0 if case == 'lrp' else 2; yh = y_heat[region]; yc = yh + w + gap_ch
        d = np.stack([np.diag(s) for s in SC[(region, case)]]); dp = np.stack([np.diag(s) for s in PUB[(region, case)]]); Mean = SC[(region, case)].mean(0)
        for b, al in enumerate(ALIGN):
            sl = slice(b * NT, (b + 1) * NT); xc = x0[c0 + b]
            ax = ax_at(xc, yc, w, hc); axm = ax_at(xc, yh, w, w); curve_axes.append(ax); heat_axes.append(axm)
            pm, ps = dp[:, sl].mean(0), dp[:, sl].std(0); ax.fill_between(TC, pm - ps, pm + ps, color=GRAY, alpha=0.25, lw=0); ax.plot(TC, pm, color=GRAY, lw=1.0)
            m, s_ = d[:, sl].mean(0), d[:, sl].std(0); ax.fill_between(TC, m - s_, m + s_, color=BLUE, alpha=0.25, lw=0); ax.plot(TC, m, color=BLUE, lw=1.6)
            ax.axhline(0.5, color='k', ls='--', lw=0.8); ax.axvline(0, color='k', ls='--', lw=0.8, dashes=(6, 3))
            ax.set_xlim(-500, 500); ax.set_ylim(0.2, 1.0); ax.set_xticks(np.arange(-400, 500, 200)); ax.set_xticklabels([]); ax.set_yticks([0.2, 0.6, 1.0])
            if b == 0 and c0 == 0: ax.set_ylabel('Accuracy')
            else: ax.set_yticklabels([])
            ax.set_title(al, fontsize=FS_L, pad=3); sns.despine(ax=ax); ax.tick_params(direction='out', length=3)
            im = axm.pcolormesh(TC, TC, Mean[sl, sl], shading='auto', vmin=0.5, vmax=0.8, cmap='viridis', rasterized=True)
            axm.set_xlim(-500, 500); axm.set_ylim(500, -500); axm.set_xticks([-400, 0, 400]); axm.set_yticks([-400, 0, 400]); axm.set_box_aspect(1)
            axm.axvline(0, ls='--', color='w', alpha=0.6); axm.axhline(0, ls='--', color='w', alpha=0.6); axm.axline((0, 0), slope=1, color='w', alpha=0.5, ls=':')
            axm.set_xlabel('Test time (ms)')
            if b == 0 and c0 == 0: axm.set_ylabel('Train time (ms)')
            else: axm.set_yticklabels([])
            axm.tick_params(direction='out', length=3)
        xa, xb = x0[c0], x0[c0 + 1] + w
        fig.text(((xa + xb) / 2) / W, (yc + hc + 0.38) / H, f'{ttl}, n = {NU[(region, case)]} units', ha='center', va='bottom', fontsize=FS_T, fontweight='bold')
        fig.text((xa - (0.70 if c0 == 0 else 0.45)) / W, (yc + hc + 0.36) / H, pl, ha='left', va='bottom', fontsize=FS_T + 5, fontweight='bold')
    for region in ('PL', 'MD'):
        yh = y_heat[region]; fig.text(0.12 / W, (yh + (w + gap_ch + hc) / 2) / H, region, fontsize=FS_T + 3, fontweight='bold', rotation=90, va='center', ha='left')
    cax = ax_at(x0[3] + w + 0.22, y_heat['MD'], 0.15, y_heat['PL'] + w - y_heat['MD']); cb = fig.colorbar(im, cax=cax); cb.set_label('Accuracy', fontsize=FS_L); cb.set_ticks([0.5, 0.6, 0.7, 0.8]); cb.ax.tick_params(labelsize=FS_K)
    fig.text(0.5, 1 - 0.30 / H, 'Movement-matched decoding: symmetric side-index pools (mirror-bin resampling), mean $\\pm$ SD over 100 shuffles', ha='center', va='center', fontsize=FS_T)
    hcur = [Line2D([], [], color=BLUE, lw=1.8, label='movement-matched'), Line2D([], [], color=GRAY, lw=1.2, label='all trials (original)')]
    if not with_si:
        fig.legend(handles=hcur, loc='lower center', ncol=2, frameon=False, fontsize=FS_K, bbox_to_anchor=(0.5, 0.0))
    else:
        from matplotlib.patches import Patch
        blk = w + gap_ch + hc; sh = (blk - 3 * si_gap) / 4
        # ---- left column: side-index histograms (four stacked panels per region, aligned with the decoding rows)
        ctr = (np.arange(10) + 0.5) / 10; xs = np.concatenate([-ctr[::-1], ctr]); ymax = 0.0
        for v in SI.values():
            ymax = max(ymax, (np.concatenate([v['bn'][::-1], v['bp']]) / v['n_before']).max(), (np.concatenate([v['an'][::-1], v['ap']]) / v['n_after']).max())
        ytop = ymax / 0.62; si_axes = {}
        for region in ('PL', 'MD'):
            ytop_blk = y_heat[region] + blk
            for j, cnd in enumerate(('lp', 'rp', 'ld', 'rd')):
                v = SI[(region, cnd)]; yb = ytop_blk - (j + 1) * sh - j * si_gap; ax = ax_at(si_x, yb, si_w, sh); si_axes[(region, cnd)] = ax
                fa = np.concatenate([v['an'][::-1], v['ap']]) / v['n_after']; fb = np.concatenate([v['bn'][::-1], v['bp']]) / v['n_before']
                ax.bar(xs, fb, width=0.1, facecolor='0.75', edgecolor='none', zorder=2)
                ax.bar(xs, fa, width=0.1, facecolor=REGION_COL[region], edgecolor='none', alpha=0.6, zorder=3)
                ax.axvline(0, color='k', ls='--', lw=0.8, dashes=(6, 3), zorder=5)
                ax.set_xlim(-1, 1); ax.set_ylim(0, ytop); ax.set_yticks([0, 0.1]); ax.set_xticks([-1, 0, 1])
                ax.text(0.03, 0.96, cnd[0].upper() + cnd[1], transform=ax.transAxes, ha='left', va='top', fontsize=FS_K, fontweight='bold', zorder=6)
                ax.text(0.97, 0.96, f"{v['mean_before']:+.3f} $\\to$ {v['mean_after']:+.3f}", transform=ax.transAxes, ha='right', va='top', fontsize=8, zorder=6, bbox=dict(boxstyle='square,pad=0.1', fc='w', ec='none', alpha=0.85))
                sns.despine(ax=ax); ax.tick_params(direction='out', length=3)
                if j < 3: ax.set_xticklabels([]); ax.tick_params(axis='x', length=0)
                else: ax.set_xlabel('Side index (> 0 leftward)', fontsize=FS_L)
            fig.text((si_x - 0.68) / W, (y_heat[region] + blk / 2) / H, 'Fraction of trials', rotation=90, va='center', ha='center', fontsize=FS_L)
        fig.text((si_x + si_w / 2) / W, (y_heat['PL'] + blk + 0.38) / H, 'Side index before / after\nbalancing (0.1 bins)', ha='center', va='bottom', fontsize=FS_L, fontweight='bold', linespacing=1.1)
        # ---- right column: Fig 3k GA (plan) with null A, original style (plot_lrp_only.py), vertically centred over the two rows
        x_ga = x0[3] + w + 0.22 + 0.15 + 1.55; y_mid = (y_heat['MD'] + y_heat['PL'] + blk) / 2; axg = ax_at(x_ga, y_mid - ga_h / 2, ga_w, ga_h)
        xpos = {'PL': -0.1, 'MD': 0.1}
        for region in ('PL', 'MD'):
            g = GA[region]; x = xpos[region]
            axg.errorbar(x, g['obs'], yerr=g['sem'], fmt='o', markersize=8, capsize=4, capthick=1.6, elinewidth=1.6, color=GA_COL[region], ecolor=GA_COL[region], zorder=3)
            axg.errorbar(x + 0.06, g['null_mean'], yerr=[[g['null_mean'] - g['lo']], [g['hi'] - g['null_mean']]], fmt='s', markersize=6, capsize=3, capthick=1.3, elinewidth=1.3, color=GRAY, ecolor=GRAY, zorder=2)
            axg.text(x, g['obs'] + g['sem'] + 0.0035, g['stars'], ha='center', va='bottom', fontsize=14 if g['stars'] != 'n.s.' else 9, color='k')
        axg.set_xlim(-0.35, 0.35); axg.set_ylim(0.48, 0.58); axg.set_xticks([-0.07, 0.13]); axg.set_xticklabels(['PL', 'MD'], fontsize=FS_K); axg.set_yticks([0.48, 0.50, 0.52, 0.54, 0.56, 0.58])
        axg.set_ylabel('Mean accuracy $\\pm$ SEM', fontsize=FS_L); sns.despine(ax=axg); axg.tick_params(direction='out', length=3)
        fig.text((x_ga + ga_w / 2) / W, (y_mid + ga_h / 2 + 0.38) / H, 'Generalization accuracy\n(plan, 0-200 ms block)', ha='center', va='bottom', fontsize=FS_L, fontweight='bold', linespacing=1.1)
        fig.text((x_ga - 0.80) / W, (y_mid + ga_h / 2 + 0.36) / H, 'k', ha='left', va='bottom', fontsize=FS_T + 5, fontweight='bold')
        fig.text((x_ga + ga_w / 2) / W, (y_mid - ga_h / 2 - 0.40) / H, 'null A (training-label shuffle,\n1000 permutations): mean, 95 % interval;\nstars: one-sided P', ha='center', va='top', fontsize=8, linespacing=1.1, color='0.3')
        hall = hcur + [Patch(facecolor='0.75', edgecolor='none', label='side index before balancing'), Patch(facecolor=REGION_COL['PL'], edgecolor='none', alpha=0.6, label='after balancing, PL (mean of 100 draws)'),
                       Patch(facecolor=REGION_COL['MD'], edgecolor='none', alpha=0.6, label='after balancing, MD (mean of 100 draws)'), Line2D([], [], marker='s', color=GRAY, lw=1.3, markersize=6, label='null A: mean, 95 % interval')]
        fig.legend(handles=hall, loc='lower center', ncol=3, frameon=False, fontsize=FS_K, bbox_to_anchor=(0.5, 0.0))
    # geometry checks (after the aspect is applied)
    fig.canvas.draw()
    for ax, axm in zip(curve_axes, heat_axes):
        pc, pm_ = ax.get_position(), axm.get_position()
        assert abs(pc.width - pm_.width) < 1e-6 and abs(pc.x0 - pm_.x0) < 1e-6, 'curve and heatmap widths differ'
        assert abs(pm_.width * W - pm_.height * H) < 1e-6, 'heatmap not square'
    Path(out_dir).mkdir(exist_ok=True)
    fig.savefig(Path(out_dir) / f'{stem}.pdf'); fig.savefig(Path(out_dir) / f'{stem}.png', dpi=300)
    plt.close(fig)
    return dict(max_abs_diff_vs_stored_curve_table=worst, units=NU, figsize_in=(W, H), si_checked=with_si, ga_checked=with_si)


def main(out_dir='figures', results_dir='results', with_si=False, stem=None):
    """runs in a clean rcParams context (the notebook kernel carries styles of earlier cells, e.g. seaborn-v0_8-ticks / serif fonts)"""
    with matplotlib.rc_context():
        matplotlib.rcdefaults()
        return _main(out_dir, results_dir, with_si=with_si, stem=stem or ('Fig3ad_movement_matched_with_SI' if with_si else 'Fig3ad_movement_matched'))


if __name__ == '__main__':
    import sys
    print(main(with_si=('with_si' in sys.argv)))

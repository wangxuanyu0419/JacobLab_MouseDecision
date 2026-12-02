"""Write the source-data tables of Fig. S5 (movement-matched decoding) from the stored results.
Side-index histograms (a,b) and the GA summary (g) are produced by the plotting module's
data-preparation functions (fig3ad.si_data, fig3ad.ga_data), which use the stored pool/side-index
values and fixed resampling seeds and are asserted against the stored summary tables.
"""
import sys
import pickle
import numpy as np
import pandas as pd
from pathlib import Path

HERE = Path('/home/xuanyu/Documents/xuanyu_mousedecision/Code/xuanyu/Rebuttal_ComBio/R2_1a_MovementMatchedDecoding/movement_matched_symmetric')
sys.path.insert(0, str(HERE))
RESDIR = HERE / 'results'
OUT = Path('source_data')
OUT.mkdir(exist_ok=True)

import fig3ad as F  # the final movement-matched Fig 3a-d/S5 plotting module (unchanged)

TC, NT = F.TC, F.NT
PANELS = F.PANELS  # [('a','PL','lrp',...), ('b','MD','lrp',...), ('c','PL','lrd',...), ('d','MD','lrd',...)]
S5_PANEL = {'a': 'c', 'b': 'd', 'c': 'e', 'd': 'f'}  # Fig. 3a-d layout -> Fig. S5c-f panel letters
DISPLAY_LO, DISPLAY_HI = -500, 500
DISP = (TC >= DISPLAY_LO) & (TC <= DISPLAY_HI)

# ---------------------------------------------------------------------------
# Panels c-f: movement-matched diagonal curves (mean +/- SD) and cross-temporal matrices.
# The original ("all trials") overlay curve is numerically identical to Fig3ad_diagonal_accuracy.csv
# (verified below) and is therefore NOT re-exported; the Fig3 CSV already covers it.
# ---------------------------------------------------------------------------
SC, PUB, NU = F.load()
F.verify(SC, PUB, str(RESDIR))  # raises AssertionError if the cache no longer matches the stored curve table

fig3_curves = pd.read_csv(Path('../fig3/source_data/Fig3ad_diagonal_accuracy.csv'))

curve_rows, mat_rows = [], []
for pl, region, case, _title in PANELS:
    sc = SC[(region, case)]
    pub = PUB[(region, case)]
    for b, al_short in enumerate(('context cue', 'instruction')):
        sl = slice(b * NT, (b + 1) * NT)
        d = np.stack([np.diag(s) for s in sc])[:, sl]       # movement-matched diagonal, (100, 48)
        dp = np.stack([np.diag(s) for s in pub])[:, sl]     # original ("all trials") diagonal, (100, 48)
        mm_mean, mm_sd = d.mean(0), d.std(0)
        pub_mean = dp.mean(0)
        ref = fig3_curves[(fig3_curves.panel == pl) & (fig3_curves.alignment == al_short)].sort_values('time_ms')
        ref_mean = ref.set_index('time_ms').reindex(TC)['accuracy_mean'].values
        assert np.nanmax(np.abs(pub_mean[DISP] - ref_mean[DISP])) < 1e-9, 'original overlay curve differs from Fig3ad_diagonal_accuracy.csv'
        mat_mean = sc.mean(0)[sl, sl]
        for i, t in enumerate(TC):
            if not DISP[i]:
                continue
            curve_rows.append(dict(panel=S5_PANEL[pl], region=region, case=case, alignment=al_short,
                                     time_ms=int(t), accuracy_mean_movement_matched=mm_mean[i], accuracy_sd_movement_matched=mm_sd[i]))
        for i, ti in enumerate(TC):
            if not DISP[i]:
                continue
            for j, tj in enumerate(TC):
                if not DISP[j]:
                    continue
                mat_rows.append(dict(panel=S5_PANEL[pl], region=region, case=case, alignment=al_short,
                                      train_time_ms=int(ti), test_time_ms=int(tj), accuracy_mean_movement_matched=mat_mean[i, j]))

pd.DataFrame(curve_rows).to_csv(OUT / 'FigS5cf_diagonal_accuracy_movement_matched.csv', index=False)
pd.DataFrame(mat_rows).round(6).to_csv(OUT / 'FigS5cf_crosstemporal_matrix_movement_matched.csv', index=False)
print('FigS5 c-f: wrote', len(curve_rows), 'curve rows,', len(mat_rows), 'matrix cells; original-overlay check passed')

# ---------------------------------------------------------------------------
# Panels a,b: side-index (SI) distributions before/after mirror-bin balancing, per region x condition.
# ---------------------------------------------------------------------------
SI = F.si_data(str(RESDIR))  # {(region, cnd): dict(bp, bn, ap, an, n_before, n_after, mean_before, mean_after)}
NB = 10  # bins of |SI|, width 0.1: [0,0.1) ... [0.9,1.0]
si_rows = []
for (region, cnd), d in SI.items():
    for b in range(NB):
        lo, hi = round(b * 0.1, 2), round((b + 1) * 0.1, 2)
        si_rows.append(dict(region=region, condition=cnd, si_bin_abs_lo=lo, si_bin_abs_hi=hi,
                             n_trials_before_positive=d['bp'][b], n_trials_before_negative=d['bn'][b],
                             mean_n_trials_after_balancing_positive=d['ap'][b], mean_n_trials_after_balancing_negative=d['an'][b]))
si_df = pd.DataFrame(si_rows)
si_df.to_csv(OUT / 'FigS5ab_side_index_histograms.csv', index=False)
# condition-level totals (n, mean SI before/after), already stored and asserted against by si_data()
si_cond_rows = [dict(region=region, condition=cnd, n_trials_before=d['n_before'], n_trials_after=d['n_after'],
                      mean_SI_before=d['mean_before'], mean_SI_after=d['mean_after']) for (region, cnd), d in SI.items()]
pd.DataFrame(si_cond_rows).to_csv(OUT / 'FigS5ab_side_index_condition_totals.csv', index=False)
print('FigS5 a,b: wrote', len(si_rows), 'histogram-bin rows for', len(SI), 'region x condition groups')

# ---------------------------------------------------------------------------
# Panel g: movement-matched GA (plan, lrp) with null-A permutation reference.
# ---------------------------------------------------------------------------
GA = F.ga_data(str(RESDIR))  # {region: dict(obs, sem, null_mean, lo, hi, stars, p)}
ga_rows = [dict(region=region, case='lrp', obs_GA=d['obs'], obs_sem=d['sem'], null_mean=d['null_mean'],
                 null_p2_5=d['lo'], null_p97_5=d['hi'], p_one_sided=d['p'], stars=d['stars']) for region, d in GA.items()]
pd.DataFrame(ga_rows).to_csv(OUT / 'FigS5g_GA_observed_and_nullA.csv', index=False)
print('FigS5 g:')
print(pd.DataFrame(ga_rows).to_string(index=False))

print('DONE')

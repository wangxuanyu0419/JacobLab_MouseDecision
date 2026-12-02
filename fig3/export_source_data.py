"""Write the source-data tables of Fig. 3a-d, f-g and i-j from the stored decoding results.

Inputs:
  - /mnt/storage/xuanyu/xuanyu_mousedecision/svm_perm/svm_{case}_{region}.pkl
    cross-temporal SVM decoding scores (100 train/test resamples, 3 concatenated alignments
    [context cue, instruction, response threshold crossing] x 48 time bins -> 144 x 144);
    case in {lrp: plan Lp vs Rp, lrd: defer Ld vs Rd}, region in {pl, md}. Panels a-d use the
    context and instruction alignments.
  - /mnt/storage/xuanyu/rebuttal_cache/hemi_balanced/{region}_{case}_strat_all.npz
    one-vs-one hyperplane coefficients of the instruction-aligned classifiers (same 100 pseudo-trial
    resamples, seed 42, all units), used for the plan/defer hyperplane cosine similarity (i-j).
"""
import pickle
import numpy as np
import pandas as pd
from pathlib import Path

import sys


def unit_vector(x):
    return x / np.linalg.norm(x)


def svm_angle(a, b):
    # identical to misc.svm.svm.angle() (= public repo src/misc_svm/svm.py); inlined here to
    # avoid importing that module's unrelated plotting-style side effects at import time.
    return np.degrees(np.arccos(np.clip(np.dot(unit_vector(a), unit_vector(b)), -1.0, 1.0)))

PUB = Path('/mnt/storage/xuanyu/xuanyu_mousedecision/svm_perm')
HB_CACHE = Path('/mnt/storage/xuanyu/rebuttal_cache/hemi_balanced')  # cached classifier coefficients (all-unit mode), see header
OUT = Path('source_data')
OUT.mkdir(exist_ok=True)

TC = np.arange(-588, 588, 25)
NT = len(TC)  # 48
REGIONS = ('PL', 'MD')
CASES = ('lrp', 'lrd')
ALIGN_NAMES = ('context cue', 'instruction')
PANEL_OF = {('PL', 'lrp'): 'a', ('MD', 'lrp'): 'b', ('PL', 'lrd'): 'c', ('MD', 'lrd'): 'd'}
DISPLAY_LO, DISPLAY_HI = -500, 500  # Fig 3a-d display window (as plotted: ax.set_xlim(-500, 500))


def load_scores(region, case):
    with open(PUB / f'svm_{case}_{region.lower()}.pkl', 'rb') as f:
        d = pickle.load(f)
    return d['scores'].astype(np.float64)  # (100, 144, 144)


# ---------------------------------------------------------------------------
# Fig 3a-d: diagonal accuracy (top) and within-alignment cross-temporal matrix (bottom)
# ---------------------------------------------------------------------------
DISP = (TC >= DISPLAY_LO) & (TC <= DISPLAY_HI)  # bins inside the plotted axis window (40 of 48)

curve_rows, mat_rows = [], []
SCORES = {}
for region in REGIONS:
    for case in CASES:
        sc = load_scores(region, case)[:, :2 * NT, :2 * NT]  # crop to context+instruction blocks (as plotted)
        SCORES[(region, case)] = sc
        panel = PANEL_OF[(region, case)]
        for b, al in enumerate(ALIGN_NAMES):
            sl = slice(b * NT, (b + 1) * NT)
            block = sc[:, sl, sl]                      # (100, 48, 48) train x test, within this alignment
            diag = np.stack([np.diag(m) for m in block])  # (100, 48)
            mean_diag, sd_diag = diag.mean(0), diag.std(0)
            mean_mat = block.mean(0)
            for i, t in enumerate(TC):
                if not DISP[i]:
                    continue
                curve_rows.append(dict(panel=panel, region=region, case=case, alignment=al,
                                        time_ms=int(t), accuracy_mean=mean_diag[i], accuracy_sd=sd_diag[i]))
            for i, ti in enumerate(TC):
                if not DISP[i]:
                    continue
                for j, tj in enumerate(TC):
                    if not DISP[j]:
                        continue
                    mat_rows.append(dict(panel=panel, region=region, case=case, alignment=al,
                                          train_time_ms=int(ti), test_time_ms=int(tj), accuracy_mean=mean_mat[i, j]))

pd.DataFrame(curve_rows).to_csv(OUT / 'Fig3ad_diagonal_accuracy.csv', index=False)
pd.DataFrame(mat_rows).round(6).to_csv(OUT / 'Fig3ad_crosstemporal_matrix.csv', index=False)
print('Fig3a-d: wrote', len(curve_rows), 'curve rows and', len(mat_rows), 'matrix cells')

# ---------------------------------------------------------------------------
# Fig 3f,g: within-context (instruction epoch) decoding, plan vs defer, with the original
# cluster-mass permutation test (Code/misc_xy/svm/shuffle_test.py: clustercorr_2samp, imported
# unchanged; only its internal random generator is seeded here for an exactly reproducible
# significance call -- the cluster boundaries themselves are deterministic functions of the
# observed (already-computed, stored) decoding scores, only the null threshold is stochastic).
# ---------------------------------------------------------------------------
import types
import importlib.util
# load shuffle_test.py by explicit file path from the shared-helpers copy (a sibling directory of the
# same name elsewhere would otherwise shadow the module under a plain `import shuffle_test`)
_SHUFFLE_TEST_PATH = Path(__file__).resolve().parent.parent / 'src' / 'misc_svm' / 'shuffle_test.py'
_spec = importlib.util.spec_from_file_location('shuffle_test_orig', str(_SHUFFLE_TEST_PATH))
ST = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ST)

SEEDSTAT = 12345
CUT_PRE, MINRUN = 22, 3


class _NPShim:
    random = types.SimpleNamespace(default_rng=lambda *a, **k: np.random.default_rng(SEEDSTAT))

    def __getattr__(self, n):
        return getattr(np, n)


ST.np = _NPShim()  # seed only the one unseeded call inside clustercorr_2samp; function itself unchanged


def cluster_bars(da, db, alpha, align):
    idx = np.arange(align * NT + CUT_PRE, (align + 1) * NT)
    ext, beg, val = ST.clustercorr_2samp(da[:, idx], db[:, idx], alpha=alpha)
    out = []
    for e, b in zip(ext[val], beg[val]):
        if e >= MINRUN:
            d = (da[:, idx][:, b:b + e].mean(0) - db[:, idx][:, b:b + e].mean(0)).mean()
            out.append(dict(t_start_ms=float(TC[idx[b] - align * NT]), t_end_ms=float(TC[idx[b + e - 1] - align * NT]),
                             n_bins=int(e), mean_diff_in_cluster=float(d)))
    return out


FG_PANEL = {'PL': 'f', 'MD': 'g'}
bar_rows = []
for region in REGIONS:
    da = np.stack([np.diag(m) for m in SCORES[(region, 'lrp')]])  # plan
    db = np.stack([np.diag(m) for m in SCORES[(region, 'lrd')]])  # defer
    for alpha in (0.05, 0.01):
        for r in cluster_bars(da, db, alpha, align=1):  # align=1: instruction epoch
            bar_rows.append(dict(panel=FG_PANEL[region], region=region, comparison='plan vs defer (instruction)', alpha=alpha, **r))
bars = pd.DataFrame(bar_rows)
bars.to_csv(OUT / 'Fig3fg_permutation_bars.csv', index=False)
print(bars.round(3).to_string(index=False))

# curves for f,g are the same instruction-aligned diagonal already exported in Fig3ad_diagonal_accuracy.csv
# (panel a/instruction = plan curve of panel f; panel c/instruction = defer curve of panel f; etc.)

# ---------------------------------------------------------------------------
# Fig 3i,j: cosine similarity between the plan and defer instruction-epoch hyperplanes
# ---------------------------------------------------------------------------
INS = np.arange(NT, 2 * NT)  # instruction-block bin indices within the 2*NT (context+instruction) crop
SUB = np.where((TC >= -200) & (TC <= 400))[0]  # plotted display window (ax.set_xlim(-200, 400) / set_ylim(400, -200))


def load_coef(region, case_strat):
    z = np.load(HB_CACHE / f'{region}_{case_strat}_all.npz')
    return z['coef'].astype(np.float64)  # (100 shuffles, len(INS), n_units)


cos_rows = []
for region in REGIONS:
    cp = load_coef(region, 'lrp_strat')  # plan hyperplane coefficients, instruction bins
    cd = load_coef(region, 'lrd_strat')  # defer hyperplane coefficients, instruction bins
    up = cp / np.linalg.norm(cp, axis=-1, keepdims=True)
    ud = cd / np.linalg.norm(cd, axis=-1, keepdims=True)
    cs = np.einsum('sin,sjn->sij', ud, up)  # (shuffle, defer_time, plan_time)
    ang = np.degrees(np.arccos(np.clip(cs, -1, 1)))
    # sanity check against the original angle() function on one arbitrary (shuffle, i, j) triple
    assert abs(ang[3, 5, 7] - svm_angle(cd[3, 5], cp[3, 7])) < 1e-6
    cos_of_mean_angle = np.cos(np.radians(ang.mean(0)))
    mean_cos, sd_cos = cs.mean(0), cs.std(0)
    n_units = cp.shape[-1]
    for ii in SUB:
        for jj in SUB:
            cos_rows.append(dict(region=region, t_defer_ms=int(TC[ii]), t_plan_ms=int(TC[jj]),
                                  mean_angle_deg=ang.mean(0)[ii, jj], cos_of_mean_angle=cos_of_mean_angle[ii, jj],
                                  mean_cos=mean_cos[ii, jj], sd_cos=sd_cos[ii, jj], n_units=int(n_units)))

cos_df = pd.DataFrame(cos_rows).round(6)
cos_df.to_csv(OUT / 'Fig3ij_cosine_similarity.csv', index=False)
print('Fig3i-j: wrote', len(cos_df), 'cosine-map cells for', REGIONS)

# ---------------------------------------------------------------------------
# Fig 3k: cross-epoch generalization, plan (lrp) only, PL and MD.
#   - matrix: trained during context cue, tested during instruction (cross-block of the same
#     original scores used in a-d), display window (ax.set_xlim(-100, 225); ax.set_ylim(225, -100))
#   - GA bar plot + null-A permutation reference: already computed and stored by the final
#     generalization-null analysis (nullA_balancedN); copied unchanged below.
# ---------------------------------------------------------------------------
K_LO, K_HI = -112.5, 237.5  # bin visible if its [-12.5,+12.5 ms] pixel overlaps the (-100, 225) display window
KDISP = (TC > K_LO) & (TC < K_HI)
k_mat_rows = []
for region in REGIONS:
    sc = SCORES[(region, 'lrp')]
    M = sc.mean(0)[:NT, NT:]  # rows: context-cue train time, columns: instruction test time
    for i, tc_ in enumerate(TC):
        if not KDISP[i]:
            continue
        for j, ti_ in enumerate(TC):
            if not KDISP[j]:
                continue
            k_mat_rows.append(dict(region=region, context_train_time_ms=int(tc_), instruction_test_time_ms=int(ti_),
                                    accuracy_mean=M[i, j]))
pd.DataFrame(k_mat_rows).round(6).to_csv(OUT / 'Fig3k_crossepoch_matrix.csv', index=False)
print('Fig3k matrix: wrote', len(k_mat_rows), 'cells')

NULLA_DIR = Path('/home/xuanyu/Documents/xuanyu_mousedecision/Code/xuanyu/Rebuttal_ComBio/R2_1e_GAShuffleNull/nullA_balancedN/results')
ga = pd.read_csv(NULLA_DIR / 'nullA_balancedN_summary.csv')
ga = ga[ga.design.isin(['PL_balanced422', 'MD_422'])][['region', 'case', 'n_units', 'n_perm', 'obs_GA', 'obs_sem',
                                                         'null_mean', 'null_sd', 'null_p2_5', 'null_p97_5', 'z', 'p_one_sided', 'stars']]
ga.to_csv(OUT / 'Fig3k_GA_observed_and_nullA.csv', index=False)
print('Fig3k GA:')
print(ga.to_string(index=False))

print('DONE')

"""Write the source-data tables of Fig. 2a-l from the stored analysis outputs.
Each section below reads one stored result and writes the CSV(s) for its panel(s) into source_data/.
"""
import json, pickle, random, sys
import numpy as np
import pandas as pd
from pathlib import Path

OUT = Path(__file__).resolve().parent / "source_data"
OUT.mkdir(parents=True, exist_ok=True)

# =============================================================================
# Fig 2a-d: context/instruction-aligned mean +/- SEM firing rate (a, b), dFR/dt mean
# trace and per-unit heat map sorted by rate-peak time (c, d). All correct trials.
# Source: per-unit z-rate / dFR-dt arrays cached by the firing-rate dynamics pipeline
# (firing_rate_dynamics.py in this folder), plus the stored Wilcoxon and dFR/dt-peak
# tables it also wrote.
# =============================================================================
CACHE = Path("/mnt/storage/xuanyu/rebuttal_cache/R2_1c_fig2ad_dump")
FR_RESULTS = Path("/home/xuanyu/Documents/xuanyu_mousedecision/Code/xuanyu/Rebuttal_ComBio/R2_1c_DelayLength/delay_activity/results")

Z = np.load(CACHE / "fig2ad_subset_arrays.npz")
T_INS = Z["T_INS"]; T_CTX = Z["T_CTX"]; TD = Z["TD"]
REGS = ["PL", "MD"]; CND4 = ["lp", "ld", "rp", "rd"]
CTC = ["lpn", "wn", "hpn"]; CTC_LABEL = {"lpn": "Lp", "wn": "defer", "hpn": "Rp"}

def sem_(a):
    return a.std(0) / np.sqrt(a.shape[0])

rows_ab = []
for reg in REGS:
    for k in CTC:
        a = Z[f"all|{reg}|ctx|{k}"]; m = a.mean(0); s = sem_(a)
        for t_, m_, s_ in zip(T_CTX, m, s):
            rows_ab.append(dict(region=reg, alignment="context", condition=CTC_LABEL[k],
                                 time_ms=int(t_), firing_rate_z_mean=m_, firing_rate_z_sem=s_, n_units=a.shape[0]))
    for k in CND4:
        a = Z[f"all|{reg}|ins|{k}"]; m = a.mean(0); s = sem_(a)
        for t_, m_, s_ in zip(T_INS, m, s):
            rows_ab.append(dict(region=reg, alignment="instruction", condition=k.capitalize(),
                                 time_ms=int(t_), firing_rate_z_mean=m_, firing_rate_z_sem=s_, n_units=a.shape[0]))
AB = pd.DataFrame(rows_ab)
AB[["firing_rate_z_mean", "firing_rate_z_sem"]] = AB[["firing_rate_z_mean", "firing_rate_z_sem"]].round(6)
AB.to_csv(OUT / "Fig2ab_mean_firing_rate.csv", index=False)

W = pd.read_csv(FR_RESULTS / "fig2ad_wilcoxon_by_subset.csv")
W[W.subset == "all"][["region", "window", "comparison", "n_units", "mean_z_A", "mean_z_B", "mean_diff", "wilcoxon_W", "wilcoxon_p"]] \
    .to_csv(OUT / "Fig2ab_wilcoxon_instruction_window.csv", index=False)

rows_cd_mean = []; rows_heat = {}
for reg in REGS:
    MF = np.stack([Z[f"all|{reg}|ins|{c}"] for c in CND4]).mean(0)
    d_ = np.diff(MF, axis=1); m = d_.mean(0)
    assert np.allclose(m, Z[f"all|{reg}|dfr_m"], rtol=1e-9, atol=1e-12)
    for t_, m_ in zip(TD, m):
        rows_cd_mean.append(dict(region=reg, time_ms=int(t_), dfr_dt_mean=m_, n_units=MF.shape[0]))
    t0 = np.where(T_INS >= 0)[0][0]
    order = np.argsort(np.argmax(MF[:, t0:], axis=1) + t0)
    rows_heat[reg] = d_[order, :]
CD = pd.DataFrame(rows_cd_mean); CD["dfr_dt_mean"] = CD["dfr_dt_mean"].round(6)
CD.to_csv(OUT / "Fig2cd_mean_dFRdt.csv", index=False)
for reg in REGS:
    H = pd.DataFrame(np.round(rows_heat[reg], 5), columns=[f"t{int(t_)}" for t_ in TD])
    H.insert(0, "unit_rank", np.arange(H.shape[0]))
    H.to_csv(OUT / f"Fig2cd_heatmap_dFRdt_{reg}_sorted_by_peak.csv", index=False)
P = pd.read_csv(FR_RESULTS / "fig2ad_dfr_peaks_by_subset.csv")
P[P.subset == "all"][["region", "n_units", "first_peak_0_60_ms", "second_peak_60_200_ms", "all_prominent_peaks_0_200_ms"]] \
    .to_csv(OUT / "Fig2cd_dFRdt_peak_times.csv", index=False)
print("Fig 2a-d done:", len(AB), "FR rows,", len(CD), "dFR rows, heatmaps", {r: rows_heat[r].shape for r in REGS})

# =============================================================================
# Fig 2e, f: omega-squared PEV of instructed side (L vs R), plan vs defer context,
# context- and instruction-aligned. Source: stored per-unit, per-permutation PEV
# arrays (ccue_aligned_split.pkl, icue_aligned_split.pkl; 100 trial-balancing
# permutations each), written by PEV_all_neurons.ipynb. Only the population mean
# +/- SEM (averaging first over permutations per unit, then over units, exactly as
# in the notebook) is computed.
# =============================================================================
PEV_DIR = Path("/home/xuanyu/nas/neon/mousedecision/analysis_neuro/260121_PEV")
WIN_SIZE_MS, STEP_SIZE_MS, FS = 200, 20, 1000
win_size = int(WIN_SIZE_MS * FS / 1000); step_size = int(STEP_SIZE_MS * FS / 1000)
t = np.arange(-700, 700)
starts = np.arange(0, len(t) - win_size + 1, step_size)
t_pev = t[starts + win_size // 2]
ALIGN_LABEL = {"ccue_aligned": "context", "icue_aligned": "instruction"}
FACT_LABEL = {"PEV_PRE": "plan", "PEV_DEF": "defer"}

rows = []
for align in ("ccue_aligned", "icue_aligned"):
    with open(PEV_DIR / f"{align}_split.pkl", "rb") as f:
        data = pickle.load(f)
    for reg in ("PL", "MD"):
        for fact in ("PEV_PRE", "PEV_DEF"):
            arr = data[fact][reg]
            assert arr.shape[2] == len(t_pev)
            d = np.nanmean(arr, axis=1)
            mean = np.nanmean(d, axis=0); sem = np.nanstd(d, axis=0, ddof=1) / np.sqrt(d.shape[0])
            for tt, m_, s_ in zip(t_pev, mean, sem):
                rows.append(dict(region=reg, alignment=ALIGN_LABEL[align], context=FACT_LABEL[fact],
                                  time_ms=int(tt), pev_omega2_mean=m_, pev_omega2_sem=s_, n_units=d.shape[0]))
EF = pd.DataFrame(rows)
EF[["pev_omega2_mean", "pev_omega2_sem"]] = EF[["pev_omega2_mean", "pev_omega2_sem"]].round(6)
EF.to_csv(OUT / "Fig2ef_PEV_plan_vs_defer.csv", index=False)
print("Fig 2e,f done:", len(EF), "rows")

# =============================================================================
# Fig 2g, h: zeta-test-derived single-unit response latencies (629 PL / 420 MD
# units), by context cue and instruction condition, with the PL-MD first-KDE-mode
# difference, bootstrap 95% CI and permutation p per condition. Source: stored ZETA
# output (context.pkl, instructioncnd.pkl) via the unmodified load_latency_table
# helper. The PL-MD statistics table is read from the stored test output.
# =============================================================================
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src" / "shared"))
import latency_helpers as LH

COND_LABEL_CTX = {"prep left": "Lp", "defer": "d", "prep right": "Rp"}
COND_LABEL_INS = {"left prep": "Lp", "left defr": "Ld", "right prep": "Rp", "right defr": "Rd"}

df_ctx = LH.load_latency_table("context")[["region", "cond", "unit_idx", "latency", "zeta_p"]].copy()
df_ctx["epoch"] = "context"; df_ctx["condition"] = df_ctx["cond"].map(COND_LABEL_CTX)
df_ins = LH.load_latency_table("instructioncnd")[["region", "cond", "unit_idx", "latency", "zeta_p"]].copy()
df_ins["epoch"] = "instruction"; df_ins["condition"] = df_ins["cond"].map(COND_LABEL_INS)
UNITS = pd.concat([df_ctx, df_ins], ignore_index=True)[["epoch", "region", "condition", "unit_idx", "latency", "zeta_p"]]
UNITS = UNITS.rename(columns={"latency": "latency_ms"})
UNITS["latency_ms"] = UNITS["latency_ms"].round(2); UNITS["zeta_p"] = UNITS["zeta_p"].round(6)
UNITS.to_csv(OUT / "Fig2gh_unit_latencies.csv", index=False)

STATS_SRC = Path("/home/xuanyu/Documents/xuanyu_mousedecision/Code/xuanyu/Rebuttal_ComBio/R2_M2_LatencyTest/results/latency_tests_fig2gh.csv")
S = pd.read_csv(STATS_SRC)
S["epoch"] = S["epoch"].replace({"instructioncnd": "instruction"})
S["condition"] = S["cond"].map({**COND_LABEL_CTX, **COND_LABEL_INS})
S = S[["epoch", "condition", "n_PL", "n_MD", "mode_PL", "mode_MD", "diff", "ci_low", "ci_high", "p_perm", "stars"]].copy()
for col in ("mode_PL", "mode_MD", "diff", "ci_low", "ci_high"):
    S[col] = S[col].round(2)
S["p_perm"] = S["p_perm"].round(6)
S.to_csv(OUT / "Fig2gh_PL_MD_mode_difference.csv", index=False)
print("Fig 2g,h done:", len(UNITS), "unit rows,", len(S), "stats rows")

# =============================================================================
# Fig 2j, k, l: % intraregional (PL->PL, MD->MD) unit pairs with significant spike
# GC, context and instruction epochs, with bootstrap error bars, the exact-binomial
# 95% chance band around 5%, McNemar condition-pair tests (j, k), and the derived
# descriptive context/instruction main effects (l). The bootstrap error bars use the same fixed seed (0) as the original figure.
# =============================================================================
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src" / "shared"))
import gc_stats as g
from GC_significance import process_pvalue_data, significance_bootstrap_error, mcneimartest

S_GC = pd.read_csv("/home/xuanyu/Documents/xuanyu_mousedecision/Code/xuanyu/Rebuttal_ComBio/R2_8c_GCMultipleComparisons/results/gc_fraction_significant_stats.csv")
S_GC = S_GC[S_GC.direction.isin(["PL->PL", "MD->MD"])].copy()

sig_orig, connections = process_pvalue_data(path_to_results=g.GC_ROOT, path_to_sessions=g.GC_ROOT, threshold_pvalue=0.05)
random.seed(0)

lab_c = ["lp", "d", "rp"]; lab_i = ["lp", "ld", "rd", "rp"]
cfg = [(0, 0, "PL->PL", lab_c), (3, 0, "MD->MD", lab_c), (0, 1, "PL->PL", lab_i), (3, 1, "MD->MD", lab_i)]

bar_rows, mcnemar_rows = [], []
for di, al, dname, labs in cfg:
    ep = "context" if al == 0 else "instruction"
    lst = [sig_orig[al][j][di] for j in range(len(labs))]
    for i, cn in enumerate(labs):
        r = S_GC[(S_GC.epoch == ep) & (S_GC.direction == dname) & (S_GC.condition == cn)].iloc[0]
        assert len(lst[i]) == r.n_pairs and sum(lst[i]) == r.n_sig
        err = significance_bootstrap_error(lst[i])
        bar_rows.append(dict(epoch=ep, direction=dname, condition=cn, n_pairs=int(r.n_pairs),
                              frac_significant_pct=100 * r.frac_sig,
                              bootstrap_err_low_pct=float(err[0]), bootstrap_err_high_pct=float(err[1]),
                              chance_band_lo_pct=100 * r.band_lo, chance_band_hi_pct=100 * r.band_hi,
                              expected_pct=100 * r.expected))
    for i in range(len(labs)):
        for j in range(i + 1, len(labs)):
            if al == 0 and i == 1:
                p = (mcneimartest(lst[i][:len(lst[i]) // 2], lst[j]) + mcneimartest(lst[i][len(lst[i]) // 2:], lst[j])) / 2
            elif al == 0 and j == 1:
                p = (mcneimartest(lst[i], lst[j][:len(lst[j]) // 2]) + mcneimartest(lst[i], lst[j][len(lst[j]) // 2:])) / 2
            else:
                p = mcneimartest(lst[i], lst[j])
            mcnemar_rows.append(dict(epoch=ep, direction=dname, condition_a=labs[i], condition_b=labs[j],
                                      mcnemar_p=float(p), significant=bool(p < 0.05)))

BAR = pd.DataFrame(bar_rows)
for c_ in ("frac_significant_pct", "bootstrap_err_low_pct", "bootstrap_err_high_pct", "chance_band_lo_pct", "chance_band_hi_pct"):
    BAR[c_] = BAR[c_].round(4)
BAR.to_csv(OUT / "Fig2jk_GC_significant_fraction.csv", index=False)
MCN = pd.DataFrame(mcnemar_rows); MCN["mcnemar_p"] = MCN["mcnemar_p"].round(6)
MCN.to_csv(OUT / "Fig2jk_GC_mcnemar_condition_pairs.csv", index=False)

rows_l = []
for dname in ("PL->PL", "MD->MD"):
    ins = BAR[(BAR.epoch == "instruction") & (BAR.direction == dname)].set_index("condition").frac_significant_pct
    plan_mean = (ins["lp"] + ins["rp"]) / 2; defer_mean = (ins["ld"] + ins["rd"]) / 2
    left_mean = (ins["lp"] + ins["ld"]) / 2; right_mean = (ins["rp"] + ins["rd"]) / 2
    rows_l.append(dict(direction=dname, main_effect="context (|plan - defer|)", value_pct=abs(plan_mean - defer_mean)))
    rows_l.append(dict(direction=dname, main_effect="instruction (|left - right|)", value_pct=abs(left_mean - right_mean)))
L = pd.DataFrame(rows_l); L["value_pct"] = L["value_pct"].round(4)
L.to_csv(OUT / "Fig2l_GC_main_effects.csv", index=False)
print("Fig 2j,k,l done:", len(BAR), "bars,", len(MCN), "McNemar tests,", len(L), "main effects")

print("all Fig 2 source data written to", OUT)

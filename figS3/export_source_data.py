"""Write the source-data tables of Fig. 2a-d (all correct trials) and Fig. S3a-d (short- vs
long-delay trials) from the per-unit z-rate / dFR-dt arrays of the firing-rate pipeline
(fig2ad_subset_arrays.npz, fig2ad_subset_meta.json) and the stored Wilcoxon and dFR/dt-peak tables:
population mean +/- SEM, dFR/dt mean trace, sorted dFR/dt heat map and the test tables.
"""
import json
import numpy as np
import pandas as pd
from pathlib import Path

CACHE = Path("/mnt/storage/xuanyu/rebuttal_cache/R2_1c_fig2ad_dump")
SRC_RESULTS = Path("/home/xuanyu/Documents/xuanyu_mousedecision/Code/xuanyu/Rebuttal_ComBio/R2_1c_DelayLength/delay_activity/results")
OUT_FIG2 = Path(__file__).resolve().parent.parent / "fig2" / "source_data"
OUT_FIGS3 = Path(__file__).resolve().parent / "source_data"
OUT_FIG2.mkdir(parents=True, exist_ok=True)
OUT_FIGS3.mkdir(parents=True, exist_ok=True)

Z = np.load(CACHE / "fig2ad_subset_arrays.npz")
meta = json.load(open(CACHE / "fig2ad_subset_meta.json"))
T_INS = Z["T_INS"]; T_CTX = Z["T_CTX"]; TD = Z["TD"]
REGS = ["PL", "MD"]
CND4 = ["lp", "ld", "rp", "rd"]
CTC = ["lpn", "wn", "hpn"]          # prep-left, defer, prep-right
CTC_LABEL = {"lpn": "Lp", "wn": "defer", "hpn": "Rp"}

def sem_(a):
    return a.std(0) / np.sqrt(a.shape[0])

# ---------------------------------------------------------------------------
# Fig 2a, b: context- and instruction-aligned mean +/- SEM z-rate, all correct trials
# ---------------------------------------------------------------------------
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
AB["firing_rate_z_mean"] = AB["firing_rate_z_mean"].round(6)
AB["firing_rate_z_sem"] = AB["firing_rate_z_sem"].round(6)
AB.to_csv(OUT_FIG2 / "Fig2ab_mean_firing_rate.csv", index=False)

# significance marks: paired Wilcoxon of per-unit window means, Lp-Ld / Rp-Rd, 0-100 / 100-200 ms (instruction-aligned)
W = pd.read_csv(SRC_RESULTS / "fig2ad_wilcoxon_by_subset.csv")
Wab = W[W.subset == "all"][["region", "window", "comparison", "n_units", "mean_z_A", "mean_z_B", "mean_diff", "wilcoxon_W", "wilcoxon_p"]].copy()
Wab.to_csv(OUT_FIG2 / "Fig2ab_wilcoxon_instruction_window.csv", index=False)

# ---------------------------------------------------------------------------
# Fig 2c, d: dFR/dt population mean trace + per-unit heat map sorted by rate-peak time
# ---------------------------------------------------------------------------
rows_cd_mean = []
rows_heat = {}
for reg in REGS:
    MF = np.stack([Z[f"all|{reg}|ins|{c}"] for c in CND4]).mean(0)   # per-unit z-rate averaged over Lp,Ld,Rp,Rd
    d_ = np.diff(MF, axis=1)                                          # per-unit dFR/dt (n_units, len(TD))
    m = d_.mean(0)
    assert np.allclose(m, Z[f"all|{reg}|dfr_m"], rtol=1e-9, atol=1e-12)
    for t_, m_ in zip(TD, m):
        rows_cd_mean.append(dict(region=reg, time_ms=int(t_), dfr_dt_mean=m_, n_units=MF.shape[0]))
    t0 = np.where(T_INS >= 0)[0][0]
    order = np.argsort(np.argmax(MF[:, t0:], axis=1) + t0)
    rows_heat[reg] = d_[order, :]
CD = pd.DataFrame(rows_cd_mean)
CD["dfr_dt_mean"] = CD["dfr_dt_mean"].round(6)
CD.to_csv(OUT_FIG2 / "Fig2cd_mean_dFRdt.csv", index=False)

for reg in REGS:
    H = pd.DataFrame(np.round(rows_heat[reg], 5), columns=[f"t{int(t_)}" for t_ in TD])
    H.insert(0, "unit_rank", np.arange(H.shape[0]))
    H.to_csv(OUT_FIG2 / f"Fig2cd_heatmap_dFRdt_{reg}_sorted_by_peak.csv", index=False)

P = pd.read_csv(SRC_RESULTS / "fig2ad_dfr_peaks_by_subset.csv")
Pab = P[P.subset == "all"][["region", "n_units", "first_peak_0_60_ms", "second_peak_60_200_ms", "all_prominent_peaks_0_200_ms"]]
Pab.to_csv(OUT_FIG2 / "Fig2cd_dFRdt_peak_times.csv", index=False)

# ---------------------------------------------------------------------------
# Fig S3a, b: instruction-aligned mean +/- SEM z-rate, short vs long delay (plotted range -100..400 ms)
# ---------------------------------------------------------------------------
crop = (T_INS >= -100) & (T_INS <= 400)
rows_s3ab = []
for reg in REGS:
    for sub in ("short", "long"):
        for k in CND4:
            a = Z[f"{sub}|{reg}|ins|{k}"][:, crop]; m = a.mean(0); s = sem_(a)
            for t_, m_, s_ in zip(T_INS[crop], m, s):
                rows_s3ab.append(dict(region=reg, delay_split=sub, condition=k.capitalize(),
                                       time_ms=int(t_), firing_rate_z_mean=m_, firing_rate_z_sem=s_, n_units=a.shape[0]))
S3AB = pd.DataFrame(rows_s3ab)
S3AB["firing_rate_z_mean"] = S3AB["firing_rate_z_mean"].round(6)
S3AB["firing_rate_z_sem"] = S3AB["firing_rate_z_sem"].round(6)
S3AB.to_csv(OUT_FIGS3 / "FigS3ab_mean_firing_rate_short_vs_long_delay.csv", index=False)

BW = pd.read_csv(SRC_RESULTS / "delay_overlay_binwise_mannwhitney.csv")
BW.to_csv(OUT_FIGS3 / "FigS3ab_binwise_mannwhitney.csv", index=False)

# ---------------------------------------------------------------------------
# Fig S3c, d: dFR/dt population mean trace, short vs long delay (full TD range, within plotted xlim -200..400 ms)
# ---------------------------------------------------------------------------
rows_s3cd = []
for reg in REGS:
    for sub in ("short", "long"):
        m = Z[f"{sub}|{reg}|dfr_m"]
        n_units = meta[f"{sub}|{reg}"]["n"]
        for t_, m_ in zip(TD, m):
            rows_s3cd.append(dict(region=reg, delay_split=sub, time_ms=int(t_), dfr_dt_mean=m_, n_units=n_units))
S3CD = pd.DataFrame(rows_s3cd)
S3CD["dfr_dt_mean"] = S3CD["dfr_dt_mean"].round(6)
S3CD.to_csv(OUT_FIGS3 / "FigS3cd_mean_dFRdt_short_vs_long_delay.csv", index=False)

Ps3 = P[P.subset.isin(["short", "long"])][["subset", "region", "n_units", "first_peak_0_60_ms", "second_peak_60_200_ms", "all_prominent_peaks_0_200_ms"]]
Ps3.to_csv(OUT_FIGS3 / "FigS3cd_dFRdt_peak_times.csv", index=False)

print("Fig2 rows:", len(AB), len(CD), "heatmap shapes:", {r: rows_heat[r].shape for r in REGS})
print("FigS3 rows:", len(S3AB), len(S3CD))
print("done")

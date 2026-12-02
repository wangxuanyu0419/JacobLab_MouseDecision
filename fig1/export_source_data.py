
"""Write the source-data tables of Fig. 1b,c (per-session accuracy and reaction time by
condition Lp/Ld/Rp/Rd, context-effect insets and their Wilcoxon signed-rank tests) and Fig. 1h,i
(selectivity transition counts and chi-square tests).

Per-session values follow summary_behavior_metrics.ipynb (cells 20, 25, 26): task-variable table
taskvars_summary.csv restricted to sessions passing session_valid.csv (valid1 & valid2 & valid3).
"""
import os
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

DATADIR = os.path.expanduser("~/nas/neon/mousedecision/analysis_bhv/240919_performance")
OUTDIR = "source_data"
os.makedirs(OUTDIR, exist_ok=True)

taskvars_summary = pd.read_csv(os.path.join(DATADIR, "taskvars_summary.csv"))
session_valid = pd.read_csv(os.path.join(DATADIR, "session_valid.csv"))

valid_daniel = session_valid[["valid1", "valid2", "valid3"]].all(axis=1)
taskvars_daniel = taskvars_summary.loc[valid_daniel.values].reset_index(drop=True)
taskvars_daniel.insert(0, "session_idx", np.arange(len(taskvars_daniel)))
print("n valid sessions:", len(taskvars_daniel))

conds_srt = ["lp", "ld", "rp", "rd"]

# --- panels b, c: per-session accuracy and reaction time by condition ---
rows = []
for metric_col, metric_name in [("perf", "accuracy"), ("rt", "reaction_time_ms")]:
    for cond in conds_srt:
        for session_idx, val in zip(taskvars_daniel["session_idx"], taskvars_daniel[f"{metric_col}_{cond}"]):
            rows.append({"metric": metric_name, "condition": cond.capitalize(), "session_idx": int(session_idx), "value": round(float(val), 6)})
df_main = pd.DataFrame(rows)
df_main.to_csv(os.path.join(OUTDIR, "Fig1bc_accuracy_reactiontime_bycondition.csv"), index=False)
print("Fig1bc main:", df_main.shape)

# --- insets: context effect (prepare - defer) per side, and Wilcoxon tests ---
inset_rows = []
stats_rows = []
for metric_col, metric_name in [("perf", "accuracy"), ("rt", "reaction_time_ms")]:
    diffs = {}
    for side in ["l", "r"]:
        s1 = taskvars_daniel[f"{metric_col}_{side}p"]
        s2 = taskvars_daniel[f"{metric_col}_{side}d"]
        d = s1 - s2
        diffs[side] = d
        for session_idx, val in zip(taskvars_daniel["session_idx"], d):
            inset_rows.append({"metric": metric_name, "side": side.upper(), "session_idx": int(session_idx), "context_effect": round(float(val), 6)})
        stat, p_val = wilcoxon(d, alternative="two-sided")
        stats_rows.append({"metric": metric_name, "comparison": f"{side}p_vs_{side}d", "wilcoxon_stat": round(float(stat), 6), "p_value": round(float(p_val), 6), "n": int(len(d))})
    stat, p_val = wilcoxon(diffs["l"] - diffs["r"], alternative="two-sided")
    stats_rows.append({"metric": metric_name, "comparison": "L_vs_R_context_effect", "wilcoxon_stat": round(float(stat), 6), "p_value": round(float(p_val), 6), "n": int(len(diffs["l"]))})

df_inset = pd.DataFrame(inset_rows)
df_inset.to_csv(os.path.join(OUTDIR, "Fig1bc_contexteffect_inset.csv"), index=False)
print("Fig1bc inset:", df_inset.shape)

df_stats = pd.DataFrame(stats_rows)
df_stats.to_csv(os.path.join(OUTDIR, "Fig1bc_contexteffect_wilcoxon.csv"), index=False)
print("Fig1bc wilcoxon stats:")
print(df_stats)

"""Export the unit counts and chi-square statistics plotted in Fig. 1 panels
h (selectivity transition: context-cue preference category -> subsequent
instruction-cue preference, bar heights = unit counts) and i (the reverse
direction: instruction-cue preference category -> context-cue preference),
for PL and MD.

Code/xuanyu/neuro/TuningChange.ipynb builds these counts by hand from the
unit-by-unit selectivity classification (the classification itself is typed
directly into the notebook cells rather than recomputed here); this script
reproduces exactly those literal counts and the scipy chi2_contingency
statistics the notebook prints for each grouping.
"""
import os
import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency

OUTDIR = "source_data"
os.makedirs(OUTDIR, exist_ok=True)

context_bins = ["prep left", "defer", "prep right", "n.s."]
instruction_bins = ["go left", "go right", "n.s."]

# --- panel h: context-cue preference -> instruction-cue preference ---
counts_h = {
    "PL": {"go left": [17, 108, 29, 101], "go right": [6, 41, 23, 58], "n.s.": [14, 54, 15, 163]},
    "MD": {"go left": [4, 73, 34, 76], "go right": [1, 28, 20, 46], "n.s.": [5, 40, 14, 79]},
}
rows_h = []
for region, instr_counts in counts_h.items():
    for instr_pref, counts in instr_counts.items():
        for context_bin, n in zip(context_bins, counts):
            rows_h.append({"region": region, "context_bin": context_bin, "instruction_pref": instr_pref, "unit_count": int(n)})
df_h = pd.DataFrame(rows_h)
df_h.to_csv(os.path.join(OUTDIR, "Fig1h_selectivity_context_to_instruction.csv"), index=False)
print("Fig1h:", df_h.shape)

# --- panel i: instruction-cue preference -> context-cue preference ---
counts_i = {
    "PL": {"prep left": [17, 6, 14], "defer": [108, 41, 54], "prep right": [29, 23, 15]},
    "MD": {"prep left": [4, 1, 5], "defer": [73, 28, 40], "prep right": [34, 20, 14]},
}
rows_i = []
for region, ctx_counts in counts_i.items():
    for context_pref, counts in ctx_counts.items():
        for instruction_bin, n in zip(instruction_bins, counts):
            rows_i.append({"region": region, "instruction_bin": instruction_bin, "context_pref": context_pref, "unit_count": int(n)})
df_i = pd.DataFrame(rows_i)
df_i.to_csv(os.path.join(OUTDIR, "Fig1i_selectivity_instruction_to_context.csv"), index=False)
print("Fig1i:", df_i.shape)

# --- chi-square contingency statistics drawn on panels h and i ---
stats_rows = []
for region, instr_counts in counts_h.items():
    go_left, go_right = np.array(instr_counts["go left"]), np.array(instr_counts["go right"])
    chi2, p, dof, _ = chi2_contingency([go_left, go_right])
    stats_rows.append({"panel": "h", "region": region, "chi2": round(float(chi2), 4), "p_value": round(float(p), 4), "dof": int(dof)})
for region, ctx_counts in counts_i.items():
    prepl, defer, prepr = np.array(ctx_counts["prep left"]), np.array(ctx_counts["defer"]), np.array(ctx_counts["prep right"])
    chi2, p, dof, _ = chi2_contingency([prepl, defer, prepr])
    stats_rows.append({"panel": "i", "region": region, "chi2": round(float(chi2), 4), "p_value": round(float(p), 4), "dof": int(dof)})
df_stats = pd.DataFrame(stats_rows)
df_stats.to_csv(os.path.join(OUTDIR, "Fig1hi_chisquare_stats.csv"), index=False)
print("Fig1hi stats:")
print(df_stats)

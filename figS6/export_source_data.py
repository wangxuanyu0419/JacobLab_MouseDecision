"""Write the source-data table of Fig. S6 (cross-epoch generalization accuracy of the top-25
SC1-3 subpopulations and the size-matched remaining units in PL and MD, with permutation-null intervals
and one-sided p values) from the stored outputs of ga_null_permutation.py and ns_matched_subsampling.py.
"""
from pathlib import Path

from plot_figS6 import load_values

HERE = Path(__file__).resolve().parent
OUT = HERE / "source_data"
OUT.mkdir(exist_ok=True)

V = load_values()
for col in ("mean_GA", "error", "null_lo", "null_hi", "p_one_sided"):
    V[col] = V[col].round(6)
V.to_csv(OUT / "FigS6_ga_null_summary.csv", index=False)
print("wrote", OUT / "FigS6_ga_null_summary.csv")
print(V.round(5).to_string())

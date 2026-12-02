
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from pathlib import Path
from scipy.stats import sem
from matplotlib.lines import Line2D
style = "seaborn-v0_8-ticks" if "seaborn-v0_8-ticks" in plt.style.available else "seaborn-ticks"
plt.style.use(style)
plt.rcParams["pdf.fonttype"]=42; plt.rcParams["ps.fonttype"]=42; plt.rcParams["svg.fonttype"]="none"
RES=Path("results"); T=pd.read_csv(RES/"nullA_balancedN_summary.csv")
T=T[T.design.isin(["PL_balanced422","MD_422"])]
colors={"PL":"skyblue","MD":"coral"}; GRAY="0.45"
fig, ax = plt.subplots(figsize=(5, 6))
x_offset={"PL":-0.1,"MD":0.1}; x_null=0.06
files={"PL":"observed_ga_resamples_PL_lrp_balanced422.npy","MD":"observed_ga_resamples_MD_lrp.npy"}
for region in ["PL","MD"]:
    dm=np.load(RES/files[region]); x=x_offset[region]; y=np.nanmean(dm); err=sem(dm)
    ax.errorbar(x,y,yerr=err,fmt="o",markersize=10,capsize=5,capthick=2,color=colors[region],ecolor=colors[region],label=region)
    t=T[T.region==region].iloc[0]
    assert abs(t.obs_GA-y)<1e-12 and int(t.n_units)==422
    ax.errorbar(x+x_null,t.null_mean,yerr=[[t.null_mean-t.null_p2_5],[t.null_p97_5-t.null_mean]],fmt="s",markersize=7,capsize=4,capthick=1.5,elinewidth=1.5,color=GRAY,ecolor=GRAY,zorder=2)
    ax.text(x,y+err+0.0035,t.stars,ha="center",va="bottom",fontsize=14 if t.stars!="n.s." else 9,color="k")
    ax.text(x,y-err-0.0025,"n = 422",ha="center",va="top",fontsize=9,color="k")
    print(region, round(y,4), t.stars, t.p_one_sided)
ax.set_xticks([0]); ax.set_xticklabels(["lrp"]); ax.set_xlim(-0.4,0.4)
ax.set_xlabel("Case",fontsize=12); ax.set_ylabel("Mean Accuracy ± SEM",fontsize=12); ax.set_title("Accuracy by Region (plan), PL subsampled to n = 422",fontsize=12)
h,l=ax.get_legend_handles_labels(); h.append(Line2D([0],[0],marker="s",color=GRAY,markersize=7,lw=1.5)); l.append("Null A: mean, 95% interval")
ax.legend(h,l,title="Region",fontsize=9); ax.set_ylim([0.48,0.58]); plt.tight_layout()
for ext in ("pdf","svg","png"): fig.savefig(RES/f"Fig3k_GA_with_nullA_lrp_balancedN.{ext}",format=ext,bbox_inches="tight",dpi=300)

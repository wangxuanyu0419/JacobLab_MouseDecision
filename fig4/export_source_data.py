"""Write the source-data tables of Fig. 4 panels b, c/g/k/o/s/w, d/h/l/p/t/x, e/i/m/q/u/y
and f/j/n/r/v/z from the dSCA fit (results.pkl) and the stored top-25 decoding maps (maps_top25_*.npz).
SC activity of the defer conditions is the least-squares projection of the defer-trial data onto the
SC axes fitted on plan trials.
"""
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from dsca_loadings_and_activity import load_results, per_unit_loadings, sc_activity_per_condition, SORT_IDX
from top25_loadings import loadings_with_top25
from histogram_panels import histogram_data, cutoff_stats, dominant_unit_overlay
from decoding_map_panels import within_epoch_blocks, cross_epoch_crop

HERE = Path(__file__).resolve().parent
OUT = HERE / "source_data"
OUT.mkdir(exist_ok=True)

DOM_IDXS_REGTHR = Path.home() / "nas/neon/mousedecision/dSCA/000_Summary/dom_idxs_regthr.pkl"
MAPS_DIR = Path.home() / "Documents/xuanyu_mousedecision/Code/xuanyu/Rebuttal_ComBio/R2_7b_SCThresholds/topN/fig4_panels_top25/results"

REGIONS, SCS = ("PL", "MD"), ("SC1", "SC2", "SC3")

results = load_results()
dom = pickle.load(open(DOM_IDXS_REGTHR, "rb"))

# ---- panel b + d: per-unit loadings (shared) + kurtosis (b) + histogram/cutoff/overlay (d) ----
loadings_rows, kurtosis_rows = [], []
hist_rows, cutoff_rows, overlay_rows = [], [], []
for region in REGIONS:
    loadings_df = loadings_with_top25(results, region, dom[region])
    _, kurtosis = per_unit_loadings(results, region)
    for _, r in loadings_df.iterrows():
        loadings_rows.append((region, int(r.unit_idx), round(r.V_SC1, 6), round(r.V_SC2, 6), round(r.V_SC3, 6),
                               bool(r.top25_SC1), bool(r.top25_SC2), bool(r.top25_SC3)))
    for sc in SCS:
        kurtosis_rows.append((region, sc, round(kurtosis[sc], 6)))
        left, right, counts = histogram_data(loadings_df, sc)
        for l_, r_, cnt in zip(left, right, counts):
            hist_rows.append((region, sc, round(float(l_), 6), round(float(r_), 6), int(cnt)))
        cutoff_rows.append({k: (round(v, 6) if isinstance(v, float) else v)
                             for k, v in dict(region=region, SC=sc, **cutoff_stats(loadings_df, sc)).items()})
        for dom_sc, unit_idx, loading in dominant_unit_overlay(loadings_df, sc):
            overlay_rows.append((region, sc, dom_sc, unit_idx, round(loading, 6)))

pd.DataFrame(loadings_rows, columns=["region", "unit_idx", "V_SC1", "V_SC2", "V_SC3",
                                      "top25_SC1", "top25_SC2", "top25_SC3"]
             ).to_csv(OUT / "Fig4bd_loadings.csv", index=False)
pd.DataFrame(kurtosis_rows, columns=["region", "SC", "kurtosis"]).to_csv(OUT / "Fig4b_kurtosis.csv", index=False)
pd.DataFrame(hist_rows, columns=["region", "SC", "bin_left", "bin_right", "count"]
             ).to_csv(OUT / "Fig4d_histogram_bins.csv", index=False)
pd.DataFrame(cutoff_rows).to_csv(OUT / "Fig4d_cutoff_stats.csv", index=False)
pd.DataFrame(overlay_rows, columns=["region", "plotted_SC", "dominant_in_SC", "unit_idx", "loading_on_plotted_SC"]
             ).to_csv(OUT / "Fig4d_dominant_unit_overlay.csv", index=False)

# ---- panel c/g/k/o/s/w: SC activity per condition + percent variance ----
activity_rows, variance_rows = [], []
for region in REGIONS:
    rows, pct_variance = sc_activity_per_condition(results, region)
    activity_rows += [(r, s, e, c, t, round(v, 6)) for r, s, e, c, t, v in rows]
    for sc, pct in pct_variance.items():
        variance_rows.append((region, sc, round(pct, 6)))
pd.DataFrame(activity_rows, columns=["region", "SC", "epoch", "condition", "time_ms", "activity_au"]
             ).to_csv(OUT / "Fig4cgkosw_SC_activity.csv", index=False)
pd.DataFrame(variance_rows, columns=["region", "SC", "percent_variance"]
             ).to_csv(OUT / "Fig4cgkosw_variance_explained.csv", index=False)

# ---- panel e/i/m/q/u/y: within-epoch decoding accuracy maps (stored, top-25 groups) ----
map_rows = []
for region in REGIONS:
    for sc in SCS:
        npz = np.load(MAPS_DIR / f"maps_top25_{region}_{sc}.npz")
        blocks = within_epoch_blocks(npz)
        for block_name, (time_coords, matrix) in blocks.items():
            for i, train_t in enumerate(time_coords):
                for j, test_t in enumerate(time_coords):
                    map_rows.append((region, sc, block_name, int(train_t), int(test_t), round(float(matrix[i, j]), 6)))
pd.DataFrame(map_rows, columns=["region", "SC", "block", "train_time_ms", "test_time_ms", "accuracy"]
             ).to_csv(OUT / "Fig4eimquy_decoding_maps.csv", index=False)

# ---- panel f/j/n/r/v/z: cross-epoch decoding, cropped to -100..200 ms ----
crop_rows = []
for region in REGIONS:
    for sc in SCS:
        npz = np.load(MAPS_DIR / f"maps_top25_{region}_{sc}.npz")
        time_coords, crop = cross_epoch_crop(npz)
        for i, train_t in enumerate(time_coords):
            for j, test_t in enumerate(time_coords):
                crop_rows.append((region, sc, int(train_t), int(test_t), round(float(crop[i, j]), 6)))
pd.DataFrame(crop_rows, columns=["region", "SC", "train_time_ms_ctxcue", "test_time_ms_instrc", "accuracy"]
             ).to_csv(OUT / "Fig4fjnrvz_crossepoch_crop.csv", index=False)

print("wrote", sorted(p.name for p in OUT.glob("*.csv")))

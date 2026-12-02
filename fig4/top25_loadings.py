"""Top-25 dominant-neuron definition used by Fig. 4 panels d/h/l/p/t/x (loading
histograms) and e/i/m/q/u/y (cross-temporal decoding): per sparse component
(SC), the 25 units with the largest |loading - mean(loading)| (population mean
and SD over all dSCA units of the region).

This replaces an earlier region-specific SD threshold (2 SD for PL, 1.5 SD for
MD, stored in `dom_idxs_regthr.pkl`) with a fixed count so that PL and MD
dominant subpopulations are the same size. The rank rule with N set to the
original count exactly reproduces `dom_idxs_regthr.pkl` (asserted below), so
the top-25 set differs from the earlier original groups only in how many
units are kept, not in how they are ranked.

Writes `results/dsca_loadings_top25_{PL,MD}.csv`: one row per dSCA unit with
its loading on each SC and its top-25 membership flags.
"""
import pickle
import numpy as np
import pandas as pd
from pathlib import Path

HERE = Path(__file__).resolve().parent
RESULTS_PKL = Path.home() / "nas/neon/mousedecision/dSCA/results.pkl"
DOM_IDXS_REGTHR = Path.home() / "nas/neon/mousedecision/dSCA/000_Summary/dom_idxs_regthr.pkl"

SORT_IDX = {"PL": [1, 0, 2], "MD": [2, 0, 1]}
ORIGINAL_THRESHOLD_SD = {"PL": 2.0, "MD": 1.5}  # earlier region-specific SD threshold, kept only for the cross-check
N_TOP = 25


def loadings_with_top25(results, region, original_dominant_idx=None):
    """Per-unit loadings on SC1-3 plus top-25 membership flags for one region.
    If `original_dominant_idx` (the `dom_idxs_regthr.pkl` entry for this
    region) is given, asserts the rank rule reproduces it at the original
    per-SC count."""
    V = results[region]["V"] / 100
    n_units = V.shape[1]
    df = pd.DataFrame({"unit_idx": np.arange(n_units)})
    for k in range(3):
        Vi = V[SORT_IDX[region][k]]
        mean, sd = Vi.mean(), Vi.std()
        dev = np.abs(Vi - mean)
        order = np.argsort(-dev, kind="stable")
        if original_dominant_idx is not None:
            n_pub = len(original_dominant_idx[k])
            assert set(order[:n_pub]) == set(original_dominant_idx[k]), (region, k)
        df[f"V_SC{k + 1}"] = Vi
        df[f"top25_SC{k + 1}"] = np.isin(np.arange(n_units), order[:N_TOP])
    return df


if __name__ == "__main__":
    res = pickle.load(open(RESULTS_PKL, "rb"))
    dom = pickle.load(open(DOM_IDXS_REGTHR, "rb"))
    (HERE / "results").mkdir(exist_ok=True)
    for region in ("PL", "MD"):
        df = loadings_with_top25(res, region, dom[region])
        df.to_csv(HERE / "results" / f"dsca_loadings_top25_{region}.csv", index=False)

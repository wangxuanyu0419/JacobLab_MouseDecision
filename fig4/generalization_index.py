"""Reproduce the final dSCA generalization-index reduction.

This follows cells 25–26 of the final ``dSCA_svm`` workflow. It reduces each
100-shuffle cross-temporal score matrix to the 0–200 ms context-to-instruction
window used in the summary figure. The score files themselves are external
inputs and are intentionally not stored in this public repository.
"""

from __future__ import annotations

from pathlib import Path
import pickle

import numpy as np


REGIONS = ("PL", "MD")
COMPONENTS = (1, 2, 3)
CASE = "lrp_strat"


def final_window_indices(n_time_per_alignment: int = 24) -> tuple[slice, slice]:
    """Return the exact y/x slices used by the final notebook.

    The final condition data use 50-ms bin centers from -575 to 575 ms.
    The first 24 coordinates are the context alignment and the second 24
    are the instruction alignment in the 72x72 score matrix.
    """

    time = np.arange(-575, -575 + 50 * n_time_per_alignment, 50)
    selected = np.flatnonzero((time >= 0) & (time <= 200))
    if selected.size != 4 or not np.all(np.diff(selected) == 1):
        raise ValueError("Unexpected time coordinate layout")
    start, stop = int(selected[0]), int(selected[-1] + 1)
    return slice(start, stop), slice(n_time_per_alignment + start, n_time_per_alignment + stop)


def reduce_scores(scores: np.ndarray) -> np.ndarray:
    """Average each shuffle over the final context-to-instruction window."""

    if scores.ndim != 3 or scores.shape[1] != scores.shape[2] or scores.shape[1] % 3:
        raise ValueError("Expected (shuffle, 3-alignments*time, 3-alignments*time) scores")
    n_time = scores.shape[1] // 3
    y_slice, x_slice = final_window_indices(n_time)
    return np.nanmean(scores[:, y_slice, x_slice], axis=(1, 2))


def load_generalization_scores(results_dir: str | Path) -> dict[str, dict[str, np.ndarray]]:
    """Load the final lrp_strat score files and return shuffle summaries."""

    results_dir = Path(results_dir)
    summaries: dict[str, dict[str, np.ndarray]] = {}
    for region in REGIONS:
        summaries[region] = {}
        for component in COMPONENTS:
            name = f"SVM_accuracy_total_pLR_validunits_dSCA{component}_{region}_{CASE}_new.pkl"
            with (results_dir / name).open("rb") as handle:
                summaries[region][f"SC{component}"] = reduce_scores(pickle.load(handle))
        name = f"SVM_accuracy_total_pLR_validunits_nondom_{region}_{CASE}_new.pkl"
        with (results_dir / name).open("rb") as handle:
            summaries[region]["ns"] = reduce_scores(pickle.load(handle))
    return summaries


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("results_dir", type=Path)
    args = parser.parse_args()
    for region, groups in load_generalization_scores(args.results_dir).items():
        print(region, {name: (len(values), float(np.mean(values))) for name, values in groups.items()})

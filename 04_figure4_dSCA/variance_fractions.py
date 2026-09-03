"""Component-wise variance fractions for the final dSCA result.

The denominator follows the final analysis convention: total variance of the
demixed input matrix used to train SCA (``tmpX_p``), not raw firing rates and
not ``tmpX_d``.
"""

from __future__ import annotations

from pathlib import Path
import pickle

import numpy as np


def component_variance_fractions(
    U: np.ndarray, V: np.ndarray, tmpX_p: np.ndarray
) -> tuple[np.ndarray, np.ndarray, float]:
    """Return component variances, fractions, and the input total variance."""

    if U.ndim != 2 or V.ndim != 2 or tmpX_p.ndim != 2:
        raise ValueError("U, V, and tmpX_p must be two-dimensional arrays")
    if U.shape[0] != tmpX_p.shape[0] or V.shape[1] != tmpX_p.shape[1]:
        raise ValueError("SCA arrays do not match the input matrix")

    total_variance = float(np.sum(np.var(tmpX_p, axis=0)))
    component_variance = np.empty(V.shape[0], dtype=float)
    for i in range(V.shape[0]):
        component = np.outer(U[:, i], V[i, :])
        component_variance[i] = np.sum(np.var(component, axis=0))
    return component_variance, component_variance / total_variance, total_variance


def load_result(path: str | Path) -> dict:
    """Load the numeric final-result dictionary written by the analysis."""

    with Path(path).open("rb") as handle:
        result = pickle.load(handle)
    if not isinstance(result, dict):
        raise TypeError("Expected a region-keyed result dictionary")
    return result


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("results", type=Path)
    args = parser.parse_args()
    for region, result in load_result(args.results).items():
        variances, fractions, total = component_variance_fractions(
            result["U"], result["V"], result["tmpX_p"]
        )
        print(f"{region}: total={total:.6f}")
        for i, (variance, fraction) in enumerate(zip(variances, fractions), 1):
            print(f"  SC{i}: variance={variance:.6f}, fraction={fraction:.8f}")

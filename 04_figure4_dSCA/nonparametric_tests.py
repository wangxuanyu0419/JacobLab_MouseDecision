"""Non-parametric tests for the final generalization-index summaries."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
from scipy.stats import ranksums, wilcoxon


def signed_rank_against_baseline(values: np.ndarray, baseline: float = 0.5) -> dict[str, float]:
    """Two-sided one-sample Wilcoxon signed-rank test against baseline."""

    values = np.asarray(values, dtype=float)
    result = wilcoxon(values - baseline, zero_method="wilcox", method="auto")
    return {"n": float(values.size), "statistic": float(result.statistic), "p": float(result.pvalue)}


def rank_sum(first: np.ndarray, second: np.ndarray) -> dict[str, float]:
    """Two-sided Wilcoxon rank-sum test for two independent shuffle sets."""

    result = ranksums(np.asarray(first, dtype=float), np.asarray(second, dtype=float))
    return {"statistic": float(result.statistic), "p": float(result.pvalue)}


def test_all_groups(groups: Mapping[str, Mapping[str, np.ndarray]]) -> dict[str, dict]:
    """Return baseline and within-region pairwise tests for reduced scores."""

    baseline = {}
    pairwise = {}
    for region, region_groups in groups.items():
        baseline[region] = {
            label: signed_rank_against_baseline(values)
            for label, values in region_groups.items()
        }
        labels = list(region_groups)
        pairwise[region] = {
            f"{labels[i]}_vs_{labels[j]}": rank_sum(
                region_groups[labels[i]], region_groups[labels[j]]
            )
            for i in range(len(labels))
            for j in range(i + 1, len(labels))
        }
    return {"baseline": baseline, "pairwise_within_region": pairwise}

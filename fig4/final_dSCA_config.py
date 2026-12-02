"""Final dSCA configuration used for the article's PL/MD analysis.

The saved beta result was trained on the prepare-trial matrix and projected
to all conditions. The dSCA optimizer itself is an external project module;
this file keeps the final, region-specific configuration explicit so that a
rerun cannot silently fall back to the older four-component exploratory run.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class FinalDSCAConfig:
    region: str
    n_components: int
    alpha: float
    beta: float
    seed: int
    n_iter: int


FINAL_CONFIG = {
    "PL": FinalDSCAConfig(
        region="PL",
        n_components=3,
        alpha=11.220184543019636,
        beta=0.695,
        seed=2,
        n_iter=5000,
    ),
    "MD": FinalDSCAConfig(
        region="MD",
        n_components=3,
        alpha=8.912509381337456,
        beta=0.695,
        seed=2,
        n_iter=5000,
    ),
}


if __name__ == "__main__":
    for config in FINAL_CONFIG.values():
        print(config)

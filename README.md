# JacobLab_MouseDecision

Curated, reproducible analysis code for the Jacob Lab MouseDecision study.

This repository is intentionally smaller than the working analysis repository. It contains the final analysis entry points needed to reproduce the article-level results, organized by preprocessing and figure-level analyses. Raw neural/behavioral data, generated result files, caches, and machine-specific environments are not included.

## Provenance

The source snapshot was taken from the beta server repository:

`/home/xuanyu/Documents/xuanyu_mousedecision`

The complete beta repository was committed and pushed as commit `69cd7d1` before this curated repository was assembled. The curated files are selected from that committed snapshot and the final result locations under `/home/xuanyu/nas/neon/mousedecision`.

## Organization

- [`00_preprocessing/`](00_preprocessing/) — shared data preparation and analysis conventions.
- [`01_figure1_behavior/`](01_figure1_behavior/) — behavioral and submovement summaries.
- [`02_figure2_neural_dynamics/`](02_figure2_neural_dynamics/) — PCA, cross-temporal decoding, and cross-region neural dynamics.
- [`03_figure3_PEV/`](03_figure3_PEV/) — population explained-variance analysis.
- [`04_figure4_dSCA/`](04_figure4_dSCA/) — final sparse component analysis and SVM generalization analysis.
- [`05_figure5_cross_region/`](05_figure5_cross_region/) — cross-region/Granger-causality analyses.
- [`src/`](src/) — shared utilities copied from the final beta snapshot.

The figure numbering is the current article-oriented organization inferred from the final analysis outputs; the manuscript figure map should be checked against the submitted article before release.

## Data convention

The original notebooks use machine-specific absolute paths. Before running them, replace those paths with the local data root, keeping the expected directory structure from the original project. Do not commit raw data or generated result files to this public repository.

## Environment

The dSCA notebook includes the original environment specification in [`04_figure4_dSCA/environment.yml`](04_figure4_dSCA/environment.yml). Other analyses use the shared Python scientific stack plus the project utility modules under [`src/`](src/).

# Article-oriented figure map

This map records the final analysis entry points selected from the beta snapshot. It is deliberately limited to code needed for the article-level conclusions; raw data and generated figures remain external.

| Order | Analysis | Selected entry point(s) | Final external output/provenance |
|---|---|---|---|
| Preprocessing | alignment, binning, condition definitions, smoothed FR | [`src/misc_utils/`](src/misc_utils/), [`src/misc_svm/`](src/misc_svm/), [`04_figure4_dSCA/Export_smoothed_FR.ipynb`](04_figure4_dSCA/Export_smoothed_FR.ipynb) | `/home/xuanyu/nas/neon/mousedecision/analysis_neuro/` |
| Figure 1 | behavior and submovement measures | [`01_figure1_behavior/`](01_figure1_behavior/) | `analysis_bhv/` and corresponding behavior output folders |
| Figure 2 | population dynamics, PCA, and decoding | [`02_figure2_neural_dynamics/`](02_figure2_neural_dynamics/) | `analysis_neuro/241017_neuraldynamics/`, `251212_SVMsig/`, and later final outputs |
| Figure 3 | population explained variance | [`03_figure3_PEV/`](03_figure3_PEV/) | `analysis_neuro/260121_PEV/` |
| Figure 4 | sparse components, loadings, dominant neurons, and generalization index | [`04_figure4_dSCA/`](04_figure4_dSCA/) | `analysis_neuro/260210_dSCA/`, especially `Cross_epoch_ROI_0-200_new.pdf` |
| Figure 5 | cross-region communication/GC | [`05_figure5_cross_region/`](05_figure5_cross_region/) | `analysis_neuro/241218_spikegc/` and related final outputs |

## Version rules

- The beta working repository was first committed and pushed at `69cd7d1`.
- dSCA uses the final saved PL/MD result with three components per region; the final parameters are in [`04_figure4_dSCA/final_dSCA_config.py`](04_figure4_dSCA/final_dSCA_config.py).
- The final generalization summary is the `*_new` workflow using `dom_idxs_regthr.pkl`; its exact reduction is implemented in [`generalization_index.py`](04_figure4_dSCA/generalization_index.py).
- The older four-component exploratory notebook was intentionally excluded from this curated repository.

The numbering above is an article-oriented organization inferred from the final analysis folders. If the submitted manuscript uses different panel numbering, only this map and directory labels need to be adjusted; the underlying selected entry points are unchanged.

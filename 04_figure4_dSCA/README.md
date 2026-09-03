# Figure 4 — sparse component analysis

The final dSCA workflow has two stages:

1. `Export_smoothed_FR.ipynb` prepares the smoothed firing-rate matrices.
2. `final_dSCA_config.py` records the final PL/MD fit configuration, while `dSCA_svm.ipynb` evaluates the component-specific high-loading subsets with cross-temporal SVM decoding and creates the generalization-index summary.

The compact functions in `variance_fractions.py` and `generalization_index.py` expose the two final summary reductions without requiring the original notebook state.

The final saved result has three components in each region:

- PL: `n_SC=3`, `alpha=11.2201845430`, `beta=0.695`, `seed=2`, `n_iter=5000`.
- MD: `n_SC=3`, `alpha=8.9125093813`, `beta=0.695`, `seed=2`, `n_iter=5000`.

The final decoder uses `LinearSVC` in a one-versus-one pipeline. The final dominant-neuron selection uses the region-specific threshold file `dom_idxs_regthr.pkl` (PL: 2 SD; MD: 1.5 SD). Result files are not included.

Use only the final cells in `dSCA_svm.ipynb` (the all-region loop and the generalization-index reduction), or use the compact Python modules in this directory. The exploratory four-component notebook from the beta workspace is not included.

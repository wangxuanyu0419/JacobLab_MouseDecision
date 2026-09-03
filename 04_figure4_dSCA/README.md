# Figure 4 — sparse component analysis

The final dSCA workflow has two stages:

1. `Export_smoothed_FR.ipynb` prepares the smoothed firing-rate matrices.
2. `dSCA_byconditions.ipynb` fits and inspects the components; `dSCA_svm.ipynb` evaluates the final PL/MD component-specific high-loading subsets with cross-temporal SVM decoding and creates the generalization-index summary.

The final saved result has three components in each region:

- PL: `n_SC=3`, `alpha=11.2201845430`, `beta=0.695`, `seed=2`, `n_iter=5000`.
- MD: `n_SC=3`, `alpha=8.9125093813`, `beta=0.695`, `seed=2`, `n_iter=5000`.

The final decoder uses `LinearSVC` in a one-versus-one pipeline. The final dominant-neuron selection uses the region-specific threshold file `dom_idxs_regthr.pkl` (PL: 2 SD; MD: 1.5 SD). Result files are not included.

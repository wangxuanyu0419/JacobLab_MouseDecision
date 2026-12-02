"""Fig. 4 panel b (per-unit dSCA loadings, 3-D scatter + projections, kurtosis) and
panels c/g/k/o/s/w (SC activity per condition, with percent variance explained).

Source: final dSCA fit result for PL and MD (`dSCA/results.pkl`, 3 sparse
components (SC) per region, fitted with n_SC=3, beta=0.695; see
`dSCA/dSCA_splitreg_stats_final.ipynb` cells 1-2 for how `results.pkl` itself
was written from the per-region optimizer checkpoints). This script only reads
the stored fit (U, V, tmpX_p, tmpX_d, Var_all) and reproduces the deterministic
derived quantities used in the two panel groups: it does not refit dSCA.

SCs are stored in fit order and re-sorted here by explained variance
(`sort_idx`), as in the original notebook, so "SC1/SC2/SC3" in the figure
match sorted positions 0/1/2.
"""
import pickle
import numpy as np
import matplotlib.pyplot as plt

RESULTS_PKL = "/home/xuanyu/nas/neon/mousedecision/dSCA/results.pkl"

REGIONS = ("PL", "MD")
SORT_IDX = {"PL": [1, 0, 2], "MD": [2, 0, 1]}  # sort each region's 3 SCs by explained variance
CONDITIONS = ["lp", "ld", "rp", "rd"]
EPOCHS = ["context", "instruction"]

# centered-fourth-moment kurtosis (not excess kurtosis): mean(x^4) / mean(x^2)^2
kurtosis_centered = lambda x: ((x ** 4).sum() / x.size) / ((x ** 2).sum() / x.size) ** 2


def load_results(path=RESULTS_PKL):
    with open(path, "rb") as f:
        return pickle.load(f)


def per_unit_loadings(results, region):
    """Panel b: per-unit loading on SC1-3 (loading matrix V, divided by 100 as in the
    original plot) plus the population kurtosis of each SC's loading distribution."""
    V = results[region]["V"] / 100
    order = SORT_IDX[region]
    loadings = {f"SC{i + 1}": V[order[i], :] for i in range(3)}
    kurtosis = {f"SC{i + 1}": float(kurtosis_centered(V[order[i], :])) for i in range(3)}
    return loadings, kurtosis


def sc_activity_per_condition(results, region):
    """Panels c/g/k/o/s/w: population activity of each SC projected onto the
    pL/pR (press) and the deferred-trial dL/dR conditions, split into the
    0-600 ms context-cue epoch and the 0-600 ms instruction epoch, plus the
    percent of total input variance explained by each SC.

    Reproduces the projection of the deferred-trial data (`tmpX_d`) onto the
    stored loading matrix V by ordinary least squares -- the same deterministic
    projection as the original analysis notebook (there performed with
    `tf.linalg.lstsq`; done here with `numpy.linalg.lstsq`, the same exact
    least-squares solve, no fitting/randomness involved) -- and the per-SC
    variance fraction already computed during the dSCA fit (`U`, `V`, `Var_all`).
    """
    U, V = results[region]["U"], results[region]["V"]
    tmpX_d = results[region]["tmpX_d"]
    total_variance = results[region]["Var_all"]
    order = SORT_IDX[region]

    U_d = np.linalg.lstsq(V.T, tmpX_d.T, rcond=None)[0].T

    rows = []
    pct_variance = {}
    for i in range(3):
        sc_name = f"SC{i + 1}"
        comp = order[i]
        X_i = np.outer(U[:, comp], V[comp, :])
        pct_variance[sc_name] = 100 * np.sum(np.var(X_i, axis=0)) / total_variance

        Ur = U[:, comp].reshape(2, 1200).T  # pressed-trial activity, (time, side)
        Ur_d = U_d[:, comp].reshape(2, 1200).T  # deferred-trial activity, (time, side)
        for iep, epoch in enumerate(EPOCHS):
            idx = slice(iep * 600, iep * 600 + 600)
            d = np.column_stack([Ur[idx, 0], Ur_d[idx, 0], Ur[idx, 1], Ur_d[idx, 1]]) * 100
            if iep == 0:
                d[:, 1] = (d[:, 1] + d[:, 3]) / 2  # context epoch: merge Ld/Rd into one "deferred" trace
                active_conditions = ["lp", "d", "rp"]
            else:
                active_conditions = CONDITIONS
            for icnd, cnd in enumerate(active_conditions):
                for t, value in enumerate(d[:, icnd]):
                    rows.append((region, sc_name, epoch, cnd, t, float(value)))
    return rows, pct_variance


def loading_scatter_panel(ax, loadings, kurtosis, region):
    """Panel b: per-unit loading on SC1-3 (3-D scatter with projections onto
    each pair of axes) and the population kurtosis of each SC."""
    x, y, z = loadings["SC1"], loadings["SC2"], loadings["SC3"]
    ax.scatter(x, y, z, s=18, c="black", alpha=0.6, depthshade=False)
    margin = 0.5
    ax.set_xlim(x.min() - margin, x.max() + margin)
    ax.set_ylim(y.min() - margin, y.max() + margin)
    ax.set_zlim(z.min() - margin, z.max() + margin)
    xmin, xmax = ax.get_xlim(); ymin, ymax = ax.get_ylim(); zmin, zmax = ax.get_zlim()
    ax.scatter(x, y, np.full_like(z, zmin), s=10, c="gray", alpha=0.25, depthshade=False)  # XY shadow
    ax.scatter(x, np.full_like(y, ymax), z, s=10, c="gray", alpha=0.25, depthshade=False)   # XZ shadow
    ax.scatter(np.full_like(x, xmin), y, z, s=10, c="gray", alpha=0.25, depthshade=False)   # YZ shadow
    ax.set_xlabel(f"Loading on SC1\nK = {kurtosis['SC1']:.1f}", labelpad=9)
    ax.set_ylabel(f"Loading on SC2\nK = {kurtosis['SC2']:.1f}", labelpad=9)
    ax.set_zlabel(f"Loading on SC3\nK = {kurtosis['SC3']:.1f}", labelpad=9)
    ax.set_title(region)
    return ax


def sc_activity_panel(ax, activity_df, region, sc, epoch):
    """Panels c/g/k/o/s/w: one SC x epoch subplot (left press / deferred / right
    press traces in context; all 4 conditions in instruction)."""
    color = {"lp": "#3375a2", "rp": "#e1822c", "d": "#808080", "ld": "#b6c8e0", "rd": "#edbb88"}
    sub = activity_df[(activity_df.region == region) & (activity_df.SC == sc) & (activity_df.epoch == epoch)]
    for cnd, g in sub.groupby("condition", sort=False):
        ax.plot(g.time_ms, g.activity_au, label=cnd, color=color[cnd])
    ax.set_ylabel(sc); ax.set_title(f"{region} {epoch}")
    return ax

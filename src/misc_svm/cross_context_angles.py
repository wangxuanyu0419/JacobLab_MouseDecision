import numpy as np
import pickle
import matplotlib.pyplot as plt
from pathlib import Path
from tqdm import trange
from plotutils.core import set_size, savefig


def comparisons():
    datapath = Path.home().joinpath("units_ball", "svm")
    base = "clf_pl_1_1200_bsz25_smo50_LinearSVCL2_pseudo50_"
    defr = "lrd_strat"
    prep = "lrp_strat"
    comparisons = {}
    for region in ["PL", "MD"]:
        comp = []
        for ctx in [defr, prep]:
            comp.append(
                datapath.joinpath("_".join((base, ctx, region))).with_suffix(".pkl")
            )
        comparisons[region] = comp
    return comparisons


def unit_vector(x):
    return x / np.linalg.norm(x)


def angle(a, b):
    return np.degrees(
        np.arccos(np.clip(np.dot(unit_vector(a), unit_vector(b)), -1.0, 1.0))
    )


def angles_cross(a, b):
    nshuffle, na = a.shape
    nb = b.shape[1]
    X_angles = np.zeros((nshuffle, na, nb))
    for ishfl in trange(nshuffle):
        for ia in range(na):
            ashfi = a[ishfl, ia]
            acoef = np.squeeze(ashfi["onevsoneclassifier"].estimators_[0].coef_)
            for ib in range(nb):
                bshfi = b[ishfl, ib]
                bcoef = np.squeeze(bshfi["onevsoneclassifier"].estimators_[0].coef_)
                X_angles[ishfl, ia, ib] = angle(acoef, bcoef)
    return X_angles


if __name__ == "__main__":
    savepath = Path("/").joinpath(
        "mnt",
        "office_share",
        "DANIEL",
        "MICE_DATA",
        "analysis_neuro",
        "220203_svm_bsz25_smo50_LinearSVCL2_pseudo50_",
    )
    cmp = comparisons()
    toi = np.arange(48, 48 * 2)
    t = np.linspace(-600, 600, len(toi))
    for region, (fa, fb) in cmp.items():
        # defer classifier
        with open(fa, "rb") as f:
            a = pickle.load(f)[:, toi]
        # prepare classifier
        with open(fb, "rb") as f:
            b = pickle.load(f)[:, toi]

        phi = angles_cross(a, b)

        fig, ax = plt.subplots(figsize=set_size())
        ax.set_aspect("equal")
        ax.set_xlabel("train time prepare decoder\n(ms post instruction)")
        ax.set_ylabel("train time defer decoder\n(ms post instruction)")
        im = ax.pcolormesh(
            t,
            t,
            phi.mean(0),
            cmap="inferno_r",
            vmin=70,
            vmax=90,
            shading="auto",
            rasterized=True,
        )
        ax.axline((0, 0), (1, 1), ls="--", color="tab:grey")
        ax.axvline(0, ls="--", color="tab:grey")
        ax.axhline(0, ls="--", color="tab:grey")
        ax.set_xlim(-200, 600)
        ax.set_ylim(600, -200)  # invert yaxis

        cb = plt.colorbar(im, extend="max", label="hyperplane angle [deg]")
        cb.ax.set_facecolor("none")

        ax.set_title(" ".join(("cross-context angle instruction", region)))
        fig.tight_layout()
        savefig(fig, savepath.joinpath(region, "angle_crosscontext"))

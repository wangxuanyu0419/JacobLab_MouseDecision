import pickle
import numpy as np
import pandas as pd
import itertools as ittls
import matplotlib.pyplot as plt
import argparse
from plotutils.core import set_size, rle, savefig  # noqa F401
from pathlib import Path
from statsmodels.stats.multitest import multipletests
from misc.svm.svm import load_config_preprocess

plt.ion()


def shuffle_test(a, b, nshuffle=1000, alternative="two-tailed", seed=None):
    """
    Performance a two-sample non-paired shuffle test.

    Parameters
    ----------
    a, b : np.ndarray (nobsa, ...), (nobsb, ...)
       Samples to compare. First dimension must be the observations.
    nshuffle : int
        Number of times to permute observations across the two samples.
    alternative : str
        Whether the p-value is computed one-tailed or two-tailed.
        If "less": Test whether the difference of the means of `a` and `b` is less than
        the shuffle distribution.
        If "greater": Test whether the difference of the means of `a` and `b` is greater
        than the shuffle distribution.
    """
    permissible_alternatives = ["two-tailed", "less", "greater"]
    if alternative not in permissible_alternatives:
        raise ValueError(
            f"Argument `alternative` must be one of {permissible_alternatives}"
        )

    rng = np.random.default_rng(seed)

    nobsa = len(a)
    nobsb = len(b)
    merged = np.concatenate((a, b), axis=0)
    diffs = np.zeros((nshuffle,) + a.shape[1:], dtype=a.dtype)

    for i in range(nshuffle):
        shuffled = rng.choice(merged, size=(nobsa + nobsb), replace=False)
        diffs[i] = np.mean(shuffled[:nobsa] - shuffled[nobsa:], axis=0)

    diff_obs = np.mean(a, axis=0) - np.mean(b, axis=0)
    if alternative == "two-tailed":
        p = 1 - np.mean(np.abs(diff_obs) > np.abs(diffs), axis=0)
    if alternative == "less":
        p = 1 - np.mean(diff_obs < diffs, axis=0)
    if alternative == "greater":
        p = 1 - np.mean(diff_obs > diffs, axis=0)
    out = (np.mean(diffs, 0), p)
    return out


# def permutation_against_chance(data, chance_level=0.5, nshuffle=1000, random_seed=None):
#     """
#     Are pseudotrial samples significantly different from chance-level?
#
#     Tests the differences from chance-level against 0-mean.
#     data : (npseudotrialshuffles, ntime)
#     """
#     x = data.copy()
#     npseudoshfl = data.shape[0]
#     # subtract chance level
#     x -= chance_level
#     # randomly change sign of observations
#     rng = np.random.default_rng(random_seed)
#     signs_shuffled = rng.choice([-1, 1], (nshuffle, npseudoshfl))
#     if x.ndim == 2:
#         # broadcast to time points
#         signs_shuffled = signs_shuffled[..., None]
#         x = x[None]
#     x_shuffled = x * signs_shuffled
#     # mean across pseudotrial shuffles
#     mean_shuffled = x_shuffled.mean(1)
#     mean_observed = (data - chance_level).mean(0)
#     return mean_observed, mean_shuffled


# def cluster_correction(x, nboot=1000, seed=None, chance_level=0.5, cluster_stat=np.sum):
#     npseudoshuffle, ntime = x.shape
#     # observed clusters
#     b_obs, l_obs, st_obs = get_clusters(
#         x.mean(0) - chance_level, cluster_stat=cluster_stat
#     )
#
#     rng = np.random.default_rng(seed)
#     st_obs = np.zeros(nboot)
#     bs_sample = np.zeros((nboot, ntime))
#     for i in range(nboot):
#         bs_ind = rng.choice(npseudoshuffle, npseudoshuffle)
#         bs_sample[i] = x[bs_ind].mean(0)
#         s = get_clusters(bs_sample[i] - chance_level, cluster_stat=cluster_stat)[-1]
#         # observed max cluster statistic
#         if len(s) > 0:
#             st_obs[i] = np.max(s)
#     return st_obs, bs_sample


def clustercorr_2samp(
    a, b, nshfl=1000, alternative="two-tailed", cluster_stat="sum", alpha=0.05
):
    if cluster_stat == "sum":
        cluster_stat = lambda x: np.abs(np.sum(x))
    nobs_a = a.shape[0]
    # observed
    beg_obs, len_obs, stat_obs = get_clusters(
        a.mean(0) - b.mean(0), cluster_stat=cluster_stat, alternative=alternative
    )
    # shuffle observations across samples
    max_stat = np.zeros(nshfl)
    x = np.row_stack((a, b))
    rng = np.random.default_rng()
    for i in range(nshfl):
        x = rng.permutation(x)
        a_shfl = x[:nobs_a]
        b_shfl = x[nobs_a:]
        stat = get_clusters(
            a_shfl.mean(0) - b_shfl.mean(0),
            cluster_stat=cluster_stat,
            alternative=alternative,
        )[-1]
        if len(stat) > 0:
            max_stat[i] = np.max(stat)
    p = (stat_obs[None] < max_stat[..., None]).mean(0)
    sig = p < alpha
    return len_obs[sig], beg_obs[sig], np.ones(sig.sum(), dtype=bool)


def get_clusters(x, cluster_stat=np.sum, alternative="two-tailed"):
    """
    b: beginning
    l: length
    stat: statistic
    """
    l, b, v = rle(x > 0)
    n = len(l)
    if alternative == "greater":
        n = v.sum()
        # retain above 0 runs
        l = l[v]
        b = b[v]
    # calculate the cluster statistics
    stat = np.zeros(n)
    for i in range(n):
        stat[i] = cluster_stat(x[b[i] : b[i] + l[i]])
    return b, l, stat


def get_comparisons():
    """
    Config DataFrame for different comparisons
    """
    comparisons = pd.DataFrame.from_dict(
        {
            "ctc__c_vs_cw": (
                "context cue: correct vs correct+wrong",
                "correct",
                "ctx",
                "correct+wrong",
                "ctx_cw",
                "greater",
                1 / 3,
                (0.25, 0.7),
                tuple(ittls.combinations(("wn", "lpn", "hpn"), 2)),
                {},
                {},
            ),
            "lrp__c_vs_cw": (
                "left vs right (prepare): correct vs correct+wrong",
                "correct",
                "lrp",
                "correct+wrong",
                "lrp_cw",
                "greater",
                1 / 2,
                (0.4, 1),
                None,
                {},
                {},
            ),
            "lrd__c_vs_cw": (
                "left vs right (defer): correct vs correct+wrong",
                "correct",
                "lrd",
                "correct+wrong",
                "lrd_cw",
                "greater",
                1 / 2,
                (0.4, 1),
                None,
                {},
                {},
            ),
            "ctc__ctx_rightish_v_leftish": (
                "context cue: rightish vs leftish (context epoch)",
                "rightish",
                "ctx_siaucctx600_rightish",
                "leftish",
                "ctx_siaucctx600_leftish",
                "two-tailed",
                1 / 3,
                (0.25, 0.7),
                tuple(ittls.combinations(("wn", "lpn", "hpn"), 2)),
                {},
                {},
            ),
            "ctc__ctx_calm_v_active": (
                "context cue: calm vs active (context epoch)",
                "calm",
                "ctx_plctx600_calm",
                "active",
                "ctx_plctx600_active",
                "two-tailed",
                1 / 3,
                (0.25, 0.7),
                tuple(ittls.combinations(("wn", "lpn", "hpn"), 2)),
                {},
                {},
            ),
            "lrp__ctx_calm_v_active": (
                "instruction (prepare): calm vs active (context epoch)",
                "calm",
                "lrp_plctx600_calm",
                "active",
                "lrp_plctx600_active",
                "two-tailed",
                1 / 2,
                (0.4, 1.0),
                None,
                {},
                {},
            ),
            "lrd__ctx_calm_v_active": (
                "instruction (defer): calm vs active (context epoch)",
                "calm",
                "lrd_plctx600_calm",
                "active",
                "lrd_plctx600_active",
                "two-tailed",
                1 / 2,
                (0.4, 1.0),
                None,
                {},
                {},
            ),
            "lrwithin__lrp_v_lrd": (
                "instruction: prepare vs defer (within-context decoding)",
                "prepare",
                "lrp",
                "defer",
                "lrd",
                "greater",
                1 / 2,
                (0.4, 1.05),
                None,
                {"color": plt.get_cmap("Accent")(0), "lw": 4},
                {"color": plt.get_cmap("Accent")(1), "lw": 4},
            ),
            "lrp_within_v_across": (
                "instruction (prepare trials): classifier trained on defer, tested on prepare",
                r"cross (lrd $\rightarrow$ lrp)",
                "clf_lrd__tested_lrp",
                r"intra (lrp $\rightarrow$ lrp)",
                "lrp",
                "two-tailed",
                1 / 2,
                (0.4, 1.05),
                None,
                {"color": plt.get_cmap("Accent")(0), "lw": 4, "ls": "-"},
                {"color": plt.get_cmap("Accent")(0), "lw": 2, "ls": "--"},
            ),
            "lrd_within_v_across": (
                "instruction (defer trials): classifier trained on prepare, tested on defer",
                r"cross (lrp $\rightarrow$ lrd)",
                "clf_lrp__tested_lrd",
                r"intra (lrd $\rightarrow$ lrd)",
                "lrd",
                "two-tailed",
                1 / 2,
                (0.4, 1.05),
                None,
                {"color": plt.get_cmap("Accent")(1), "lw": 4, "ls": "-"},
                {"color": plt.get_cmap("Accent")(1), "lw": 2, "ls": "--"},
            ),
            "lrwithin__lrp_v_lrd__strat": (
                "instruction: prepare vs defer (within-context decoding)",
                "prepare",
                "lrp_strat",
                "defer",
                "lrd_strat",
                "greater",
                1 / 2,
                (0.4, 1.05),
                None,
                {"color": plt.get_cmap("Accent")(0), "lw": 4},
                {"color": plt.get_cmap("Accent")(1), "lw": 4},
            ),
            "lrp_within_v_across__strat": (
                "instruction (prepare trials): classifier trained on defer, tested on prepare",
                r"cross (train: defer, test: prepare)",
                "clf_lrd_strat__tested_lrp_strat",
                r"intra (train: prepare, test: prepare)",
                "lrp_strat",
                "two-tailed",
                1 / 2,
                (0.4, 1.05),
                None,
                {"color": plt.get_cmap("Accent")(0), "lw": 4, "ls": "-"},
                {"color": plt.get_cmap("Accent")(0), "lw": 2, "ls": "--"},
            ),
            "lrd_within_v_across__strat": (
                "instruction (defer trials): classifier trained on prepare, tested on defer",
                r"cross (train: prepare, test: defer)",
                "clf_lrp_strat__tested_lrd_strat",
                r"intra (train: defer, test: defer)",
                "lrd_strat",
                "two-tailed",
                1 / 2,
                (0.4, 1.05),
                None,
                {"color": plt.get_cmap("Accent")(1), "lw": 4, "ls": "-"},
                {"color": plt.get_cmap("Accent")(1), "lw": 2, "ls": "--"},
            ),
        },
        orient="index",
        columns=(
            "title",
            "alabel",
            "a",
            "blabel",
            "b",
            "alternative",
            "chance",
            "ylim",
            "ovo",
            "a_lkw",
            "b_lkw",
        ),
    )
    return comparisons


def plot_comparisons(
    a,
    b,
    shfl_p=None,
    title=None,
    alabel=None,
    blabel=None,
    a_lkw=None,
    b_lkw=None,
    alignments=None,
    time_coords=None,
    chance=None,
    ylim=None,
    ax=None,
    sig_minrun=3,
    multi_correct="bonferroni",
):
    """
    Plot the two compared lines and if shuffle test is below thresholds 0.05 or 0.01
    """
    if ylim is None:
        ylim = (0, 1)
    # number of time points per alignment
    ax.plot(
        time_coords,
        a.mean(0),
        label=alabel,
        marker=".",
        markersize=2,
        **a_lkw,
    )
    ax.plot(time_coords, b.mean(0), label=blabel, marker=".", markersize=2, **b_lkw)
    for alpha, lw in ((0.05, 1), (0.01, 2)):
        if multi_correct is None:
            extent, start, val = rle(shfl_p < alpha)
        elif multi_correct == "bonferroni":
            extent, start, val = rle(
                multipletests(shfl_p, alpha=alpha, method=multi_correct)[0]
            )
        elif multi_correct == "cluster":
            extent, start, val = clustercorr_2samp(a, b, alpha=alpha)

        for e, s in zip(extent[val], start[val]):
            if e >= sig_minrun:
                ax.plot(
                    time_coords[s : s + e],
                    np.ones(e) * ylim[1],
                    color="black",
                    lw=lw,
                    ls="-",
                )
    if chance is not None:
        ax.axhline(chance, color="tab:grey", ls="--")
    ax.axvline(0, ls="--", color="tab:grey")
    ax.legend(bbox_to_anchor=(0, 1), loc="lower left", ncol=1)
    ax.set_ylabel("accuracy")
    ax.set_ylim(ylim[0], ylim[1] * 1.02)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--region", type=str, nargs="*", required=True)
    args = parser.parse_args()
    region = args.region

    datapath = Path.home().joinpath("units_ball", "svm")
    (_, _, _, _, _, _, savepath, dumpnames,) = load_config_preprocess(
        region=region,
    )
    region = "_".join(region)
    dumpname = dumpnames["score"]
    bin_sz = 25
    # 3 alignments, bin size `bsz` ms, Gaussian smoothing `smo` ms SD
    # time coordinates for all conditions except those below:
    #   -600 to 600, centered on -587.5, ...
    # exceptions: "ce", "ce_left", "ce_prep", "ce_defr", "ce_prep_right",
    # "ce_defr_right", "ce_prep_left", "ce_defr_left":
    #   -600 to 1200, bin size 25 ms, centered on -587.5, ...
    time_coords = np.arange(-600 + bin_sz / 2, 600, bin_sz)
    alignments = ["ctc", "ins", "thx"]
    nalign = len(alignments)
    comparisons = get_comparisons()
    nshuffle = 1000
    multi_correct = "cluster"

    for v in comparisons.iloc[-3:].itertuples():
        f_a = datapath.joinpath("_".join((dumpname, v.a, region))).with_suffix(".pkl")
        with f_a.open("rb") as f:
            scores_a = pickle.load(f)
        f_b = datapath.joinpath("_".join((dumpname, v.b, region))).with_suffix(".pkl")
        with f_b.open("rb") as f:
            scores_b = pickle.load(f)

        title = "\n".join(
            (
                v.title,
                f"$n_{{shuffle}}={nshuffle}$, $p<0.05$, $p<0.01$," f" {v.alternative}",
            )
        )
        data_a = np.diagonal(scores_a, axis1=1, axis2=2)
        data_b = np.diagonal(scores_b, axis1=1, axis2=2)
        # shfl_mean, shfl_p = shuffle_test(
        #     data_a,
        #     data_b,
        #     nshuffle=nshuffle,
        #     alternative=v.alternative,
        # )
        ntime = 144
        ntime_single = 144 // 3
        cut_pre = 22
        for i, algn in enumerate(alignments):
            idx = range((i * ntime_single) + cut_pre, (i + 1) * ntime_single)
            fig, ax = plt.subplots(figsize=set_size() * np.array([0.5, 1]))
            plot_comparisons(
                data_a[:, idx],
                data_b[:, idx],
                # shfl_p=shfl_p[idx],
                alignments=[algn],
                time_coords=time_coords[cut_pre:],
                alabel=v.alabel,
                blabel=v.blabel,
                chance=v.chance,
                ylim=v.ylim,
                ax=ax,
                sig_minrun=3,
                a_lkw=v.a_lkw,
                b_lkw=v.b_lkw,
                multi_correct=multi_correct,
            )
            fig.suptitle(
                ", ".join((title, multi_correct.replace("_", "\_"), algn)), fontsize=5
            )
            fig.tight_layout(rect=[0, 0, 1, 1.05])
            savefig(fig, savepath.joinpath(f"shuffle_accuracy_{v.Index}_{algn}"))
            plt.close(fig)

# TODO: adapt 1v1 to new score dump file scheme
#         if v.ovo is not None:
#             data_a = np.diagonal(scores_1v1[v.a], axis1=2, axis2=3)
#             data_b = np.diagonal(scores_1v1[v.b], axis1=2, axis2=3)
#             shfl_mean, shfl_p = shuffle_test(
#                 data_a,
#                 data_b,
#                 nshuffle=nshuffle,
#                 alternative=v.alternative,
#             )
#             ncmb = len(v.ovo)
#             fig, axs = plt.subplots(
#                 nrows=ncmb,
#                 ncols=nalign,
#                 figsize=(5.79, ncmb * 1.59),
#                 sharex=True,
#                 sharey=True,
#             )
#             for i, cmb in enumerate(v.ovo):
#                 ax = axs[i]
#                 plot_comparisons(
#                     data_a[:, i],
#                     data_b[:, i],
#                     shfl_p=shfl_p[i],
#                     alignments=alignments,
#                     time_coords=time_coords,
#                     alabel=v.alabel,
#                     blabel=v.blabel,
#                     chance=0.5,
#                     ylim=(0.4, 1.05),
#                     axs=ax,
#                     sig_minrun=3,
#                 )
#                 ax[0].set_ylabel(" vs ".join(cmb))
#             fig.suptitle(title)
#             for ax in axs[1:].flatten():
#                 ax.set_title(None)
#             fig.tight_layout()
#             fig.savefig(savepath.joinpath(f"shuffle_accuracy1v1_{v.Index}.pdf"))
#             plt.close(fig)

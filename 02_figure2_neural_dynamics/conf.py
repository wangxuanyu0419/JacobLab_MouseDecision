import numpy as np
from scipy.signal.windows import gaussian
from matplotlib.colors import to_rgb as rgb
from misc.utils.unit import get_significant_units
from matplotlib.pyplot import get_cmap

def plotly_rgba(color, alpha=1):
    c = rgb(color)
    c = (np.array(c) * 255).astype(int)
    c = "rgba" + str(tuple(c) + (alpha,))
    return c

conf = [
    {
        "name": "trltimeavg",
        "title": "\n".join(
            (
                "all PL units (1 Hz, 5 correct trials)",
                "highest average firing rate (across time and trials)",
                "context (0, 600) ms vs instruction (0, 300)",
            )
        ),
        "subgroup": None,
        "metric": "average",
        "metric_kws": None,
        "compare": {
            "event": ["ccue_aligned", "icue_aligned"],
            "time": [(0, 600), (0, 300)],
            "cnd": (("ctc", ("wn", "lpn", "hpn")), ("ins", ("left", "right"))),
            "layer_labels": {
                "layer1": ["lpn", "wn", "hpn"],
                "layer2": ["left", "right"],
            },
            "color_dict": {
                "layer1": {"lpn": "tab:blue", "wn": "tab:grey", "hpn": "tab:orange"},
                "layer2": {"left": "tab:blue", "right": "tab:orange"},
            },
            "nodecolor": (
                plotly_rgba("tab:grey"),
                plotly_rgba("tab:blue"),
                plotly_rgba("tab:orange"),
                plotly_rgba("tab:blue"),
                plotly_rgba("tab:orange"),
            ),
            "linkcolor": (
                plotly_rgba("tab:grey", 0.3),
                plotly_rgba("tab:grey", 0.3),
                plotly_rgba("tab:blue", 0.3),
                plotly_rgba("tab:blue", 0.3),
                plotly_rgba("tab:orange", 0.3),
                plotly_rgba("tab:orange", 0.3),
            ),
        },
    },
    {
        "name": "trltimeavg_sigunion",
        "title": "\n".join(
            (
                "PL units (1 Hz, 5 correct trials, sign. for ctc OR ins)",
                "highest average firing rate (across time and trials)",
                "context (0, 600) ms vs instruction (0, 300)",
            )
        ),
        "subgroup": np.unique(ctc_sig + insprep_sig + insdefr_sig),
        "metric": "average",
        "metric_kws": None,
        "compare": {
            "event": ["ccue_aligned", "icue_aligned"],
            "time": [(0, 600), (0, 300)],
            "cnd": (("ctc", ("wn", "lpn", "hpn")), ("ins", ("left", "right"))),
            "layer_labels": {
                "layer1": ["lpn", "wn", "hpn"],
                "layer2": ["left", "right"],
            },
            "color_dict": {
                "layer1": {"lpn": "tab:blue", "wn": "tab:grey", "hpn": "tab:orange"},
                "layer2": {"left": "tab:blue", "right": "tab:orange"},
            },
            "nodecolor": (
                plotly_rgba("tab:grey"),
                plotly_rgba("tab:blue"),
                plotly_rgba("tab:orange"),
                plotly_rgba("tab:blue"),
                plotly_rgba("tab:orange"),
            ),
            "linkcolor": (
                plotly_rgba("tab:grey", 0.3),
                plotly_rgba("tab:grey", 0.3),
                plotly_rgba("tab:blue", 0.3),
                plotly_rgba("tab:blue", 0.3),
                plotly_rgba("tab:orange", 0.3),
                plotly_rgba("tab:orange", 0.3),
            ),
        },
    },
    {
        "name": "trltimeavg_sigintersect",
        "title": "\n".join(
            (
                "PL units (1 Hz, 5 correct trials, sign. for ctc AND ins)",
                "highest average firing rate (across time and trials)",
                "context (0, 600) ms vs instruction (0, 300)",
            )
        ),
        "subgroup": np.intersect1d(ctc_sig, (insprep_sig + insdefr_sig)),
        "metric": "average",
        "metric_kws": None,
        "compare": {
            "event": ["ccue_aligned", "icue_aligned"],
            "time": [(0, 600), (0, 300)],
            "cnd": (("ctc", ("wn", "lpn", "hpn")), ("ins", ("left", "right"))),
            "layer_labels": {
                "layer1": ["lpn", "wn", "hpn"],
                "layer2": ["left", "right"],
            },
            "color_dict": {
                "layer1": {"lpn": "tab:blue", "wn": "tab:grey", "hpn": "tab:orange"},
                "layer2": {"left": "tab:blue", "right": "tab:orange"},
            },
            "nodecolor": (
                plotly_rgba("tab:grey"),
                plotly_rgba("tab:blue"),
                plotly_rgba("tab:orange"),
                plotly_rgba("tab:blue"),
                plotly_rgba("tab:orange"),
            ),
            "linkcolor": (
                plotly_rgba("tab:grey", 0.3),
                plotly_rgba("tab:grey", 0.3),
                plotly_rgba("tab:blue", 0.3),
                plotly_rgba("tab:blue", 0.3),
                plotly_rgba("tab:orange", 0.3),
                plotly_rgba("tab:orange", 0.3),
            ),
        },
    },
    {
        "name": "trltimeavg_sigctc",
        "title": "\n".join(
            (
                "PL units (1 Hz, 5 correct trials, sign. for ctc)",
                "highest average firing rate (across time and trials)",
                "context (0, 600) ms vs instruction (0, 300)",
            )
        ),
        "subgroup": ctc_sig,
        "metric": "average",
        "metric_kws": None,
        "compare": {
            "event": ["ccue_aligned", "icue_aligned"],
            "time": [(0, 600), (0, 300)],
            "cnd": (("ctc", ("wn", "lpn", "hpn")), ("ins", ("left", "right"))),
            "layer_labels": {
                "layer1": ["lpn", "wn", "hpn"],
                "layer2": ["left", "right"],
            },
            "color_dict": {
                "layer1": {"lpn": "tab:blue", "wn": "tab:grey", "hpn": "tab:orange"},
                "layer2": {"left": "tab:blue", "right": "tab:orange"},
            },
            "nodecolor": (
                plotly_rgba("tab:grey"),
                plotly_rgba("tab:blue"),
                plotly_rgba("tab:orange"),
                plotly_rgba("tab:blue"),
                plotly_rgba("tab:orange"),
            ),
            "linkcolor": (
                plotly_rgba("tab:grey", 0.3),
                plotly_rgba("tab:grey", 0.3),
                plotly_rgba("tab:blue", 0.3),
                plotly_rgba("tab:blue", 0.3),
                plotly_rgba("tab:orange", 0.3),
                plotly_rgba("tab:orange", 0.3),
            ),
        },
    },
    {
        "name": "trltimeavg_sigins",
        "title": "\n".join(
            (
                "PL units (1 Hz, 5 correct trials, sign. for ins)",
                "highest average firing rate (across time and trials)",
                "context (0, 600) ms vs instruction (0, 300)",
            )
        ),
        "subgroup": insprep_sig + insdefr_sig,
        "metric": "average",
        "metric_kws": None,
        "compare": {
            "event": ["ccue_aligned", "icue_aligned"],
            "time": [(0, 600), (0, 300)],
            "cnd": (("ctc", ("wn", "lpn", "hpn")), ("ins", ("left", "right"))),
            "layer_labels": {
                "layer1": ["lpn", "wn", "hpn"],
                "layer2": ["left", "right"],
            },
            "color_dict": {
                "layer1": {"lpn": "tab:blue", "wn": "tab:grey", "hpn": "tab:orange"},
                "layer2": {"left": "tab:blue", "right": "tab:orange"},
            },
            "nodecolor": (
                plotly_rgba("tab:grey"),
                plotly_rgba("tab:blue"),
                plotly_rgba("tab:orange"),
                plotly_rgba("tab:blue"),
                plotly_rgba("tab:orange"),
            ),
            "linkcolor": (
                plotly_rgba("tab:grey", 0.3),
                plotly_rgba("tab:grey", 0.3),
                plotly_rgba("tab:blue", 0.3),
                plotly_rgba("tab:blue", 0.3),
                plotly_rgba("tab:orange", 0.3),
                plotly_rgba("tab:orange", 0.3),
            ),
        },
    },
    {
        "name": "trlavgsmomax",
        "title": "\n".join(
            (
                "all PL units (1 Hz, 5 correct trials)",
                "highest peak for trial-averaged smoothed firing rate",
                "context (0, 600) ms vs instruction (0, 300)",
            )
        ),
        "subgroup": None,
        "metric": "maxsmoothed",
        "metric_kws": {
            "win": gaussian(25 * 9, 25) / gaussian(25 * 9, 25).sum(),
        },
        "compare": {
            "event": ["ccue_aligned", "icue_aligned"],
            "time": [(0, 600), (0, 300)],
            "cnd": (("ctc", ("wn", "lpn", "hpn")), ("ins", ("left", "right"))),
            "layer_labels": {
                "layer1": ["lpn", "wn", "hpn"],
                "layer2": ["left", "right"],
            },
            "color_dict": {
                "layer1": {"lpn": "tab:blue", "wn": "tab:grey", "hpn": "tab:orange"},
                "layer2": {"left": "tab:blue", "right": "tab:orange"},
            },
            "nodecolor": (
                plotly_rgba("tab:grey"),
                plotly_rgba("tab:blue"),
                plotly_rgba("tab:orange"),
                plotly_rgba("tab:blue"),
                plotly_rgba("tab:orange"),
            ),
            "linkcolor": (
                plotly_rgba("tab:grey", 0.3),
                plotly_rgba("tab:grey", 0.3),
                plotly_rgba("tab:blue", 0.3),
                plotly_rgba("tab:blue", 0.3),
                plotly_rgba("tab:orange", 0.3),
                plotly_rgba("tab:orange", 0.3),
            ),
        },
    },
    {
        "name": "trlavgsmomax_lpldrprd",
        "title": "\n".join(
            (
                "all PL units (1 Hz, 5 correct trials)",
                "highest peak for trial-averaged smoothed firing rate",
                "context (0, 600) ms vs instruction (0, 300)",
            )
        ),
        "subgroup": None,
        "metric": "maxsmoothed",
        "metric_kws": {
            "win": gaussian(25 * 9, 25) / gaussian(25 * 9, 25).sum(),
        },
        "compare": {
            "event": ["ccue_aligned", "icue_aligned"],
            "time": [(0, 600), (0, 300)],
            "cnd": (("ctc", ("wn", "lpn", "hpn")), ("cnd", ("lp", "ld", "rp", "rd"))),
            "layer_labels": {
                "layer1": ["lpn", "wn", "hpn"],
                "layer2": ["lp", "ld", "rp", "rd"],
            },
            "color_dict": {
                "layer1": {"lpn": "tab:blue", "wn": "tab:grey", "hpn": "tab:orange"},
                "layer2": {
                    k: v
                    for k, v in zip(
                        ["lp", "ld", "rp", "rd"], get_cmap("tab20")([0, 1, 2, 3])
                    )
                },
            },
            "nodecolor": (
                plotly_rgba("tab:grey"),
                plotly_rgba("tab:blue"),
                plotly_rgba("tab:orange"),
                plotly_rgba("tab:blue"),
                plotly_rgba("tab:orange"),
            ),
            "linkcolor": (
                plotly_rgba("tab:grey", 0.3),
                plotly_rgba("tab:grey", 0.3),
                plotly_rgba("tab:blue", 0.3),
                plotly_rgba("tab:blue", 0.3),
                plotly_rgba("tab:orange", 0.3),
                plotly_rgba("tab:orange", 0.3),
            ),
        },
    },
    {
        "name": "trlavgsmomax_sigunion",
        "title": "\n".join(
            (
                "PL units (1 Hz, 5 correct trials, sign. for ctc OR ins)",
                "highest peak for trial-averaged smoothed firing rate",
                "context (0, 600) ms vs instruction (0, 300)",
            )
        ),
        "subgroup": np.unique(ctc_sig + insprep_sig + insdefr_sig),
        "metric": "maxsmoothed",
        "metric_kws": {
            "win": gaussian(25 * 9, 25) / gaussian(25 * 9, 25).sum(),
        },
        "compare": {
            "event": ["ccue_aligned", "icue_aligned"],
            "time": [(0, 600), (0, 300)],
            "cnd": (("ctc", ("wn", "lpn", "hpn")), ("ins", ("left", "right"))),
            "layer_labels": {
                "layer1": ["lpn", "wn", "hpn"],
                "layer2": ["left", "right"],
            },
            "color_dict": {
                "layer1": {"lpn": "tab:blue", "wn": "tab:grey", "hpn": "tab:orange"},
                "layer2": {"left": "tab:blue", "right": "tab:orange"},
            },
            "nodecolor": (
                plotly_rgba("tab:grey"),
                plotly_rgba("tab:blue"),
                plotly_rgba("tab:orange"),
                plotly_rgba("tab:blue"),
                plotly_rgba("tab:orange"),
            ),
            "linkcolor": (
                plotly_rgba("tab:grey", 0.3),
                plotly_rgba("tab:grey", 0.3),
                plotly_rgba("tab:blue", 0.3),
                plotly_rgba("tab:blue", 0.3),
                plotly_rgba("tab:orange", 0.3),
                plotly_rgba("tab:orange", 0.3),
            ),
        },
    },
    {
        "name": "trlavgsmomax_sigintersect",
        "title": "\n".join(
            (
                "PL units (1 Hz, 5 correct trials, sign. for ctc AND ins)",
                "highest peak for trial-averaged smoothed firing rate",
                "context (0, 600) ms vs instruction (0, 300)",
            )
        ),
        "subgroup": np.intersect1d(ctc_sig, (insprep_sig + insdefr_sig)),
        "metric": "maxsmoothed",
        "metric_kws": {
            "win": gaussian(25 * 9, 25) / gaussian(25 * 9, 25).sum(),
        },
        "compare": {
            "event": ["ccue_aligned", "icue_aligned"],
            "time": [(0, 600), (0, 300)],
            "cnd": (("ctc", ("wn", "lpn", "hpn")), ("ins", ("left", "right"))),
            "layer_labels": {
                "layer1": ["lpn", "wn", "hpn"],
                "layer2": ["left", "right"],
            },
            "color_dict": {
                "layer1": {"lpn": "tab:blue", "wn": "tab:grey", "hpn": "tab:orange"},
                "layer2": {"left": "tab:blue", "right": "tab:orange"},
            },
            "nodecolor": (
                plotly_rgba("tab:grey"),
                plotly_rgba("tab:blue"),
                plotly_rgba("tab:orange"),
                plotly_rgba("tab:blue"),
                plotly_rgba("tab:orange"),
            ),
            "linkcolor": (
                plotly_rgba("tab:grey", 0.3),
                plotly_rgba("tab:grey", 0.3),
                plotly_rgba("tab:blue", 0.3),
                plotly_rgba("tab:blue", 0.3),
                plotly_rgba("tab:orange", 0.3),
                plotly_rgba("tab:orange", 0.3),
            ),
        },
    },
    {
        "name": "trlavgsmomax_sigctc",
        "title": "\n".join(
            (
                "PL units (1 Hz, 5 correct trials, sign. for ctc)",
                "highest peak for trial-averaged smoothed firing rate",
                "context (0, 600) ms vs instruction (0, 300)",
            )
        ),
        "subgroup": ctc_sig,
        "metric": "maxsmoothed",
        "metric_kws": {
            "win": gaussian(25 * 9, 25) / gaussian(25 * 9, 25).sum(),
        },
        "compare": {
            "event": ["ccue_aligned", "icue_aligned"],
            "time": [(0, 600), (0, 300)],
            "cnd": (("ctc", ("wn", "lpn", "hpn")), ("ins", ("left", "right"))),
            "layer_labels": {
                "layer1": ["lpn", "wn", "hpn"],
                "layer2": ["left", "right"],
            },
            "color_dict": {
                "layer1": {"lpn": "tab:blue", "wn": "tab:grey", "hpn": "tab:orange"},
                "layer2": {"left": "tab:blue", "right": "tab:orange"},
            },
            "nodecolor": (
                plotly_rgba("tab:grey"),
                plotly_rgba("tab:blue"),
                plotly_rgba("tab:orange"),
                plotly_rgba("tab:blue"),
                plotly_rgba("tab:orange"),
            ),
            "linkcolor": (
                plotly_rgba("tab:grey", 0.3),
                plotly_rgba("tab:grey", 0.3),
                plotly_rgba("tab:blue", 0.3),
                plotly_rgba("tab:blue", 0.3),
                plotly_rgba("tab:orange", 0.3),
                plotly_rgba("tab:orange", 0.3),
            ),
        },
    },
    {
        "name": "trlavgsmomax_sigins",
        "title": "\n".join(
            (
                "PL units (1 Hz, 5 correct trials, sign. for ins)",
                "highest peak for trial-averaged smoothed firing rate",
                "context (0, 600) ms vs instruction (0, 300)",
            )
        ),
        "subgroup": insprep_sig + insdefr_sig,
        "metric": "maxsmoothed",
        "metric_kws": {
            "win": gaussian(25 * 9, 25) / gaussian(25 * 9, 25).sum(),
        },
        "compare": {
            "event": ["ccue_aligned", "icue_aligned"],
            "time": [(0, 600), (0, 300)],
            "cnd": (("ctc", ("wn", "lpn", "hpn")), ("ins", ("left", "right"))),
            "layer_labels": {
                "layer1": ["lpn", "wn", "hpn"],
                "layer2": ["left", "right"],
            },
            "color_dict": {
                "layer1": {"lpn": "tab:blue", "wn": "tab:grey", "hpn": "tab:orange"},
                "layer2": {"left": "tab:blue", "right": "tab:orange"},
            },
            "nodecolor": (
                plotly_rgba("tab:grey"),
                plotly_rgba("tab:blue"),
                plotly_rgba("tab:orange"),
                plotly_rgba("tab:blue"),
                plotly_rgba("tab:orange"),
            ),
            "linkcolor": (
                plotly_rgba("tab:grey", 0.3),
                plotly_rgba("tab:grey", 0.3),
                plotly_rgba("tab:blue", 0.3),
                plotly_rgba("tab:blue", 0.3),
                plotly_rgba("tab:orange", 0.3),
                plotly_rgba("tab:orange", 0.3),
            ),
        },
    },
]

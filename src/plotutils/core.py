import matplotlib.pyplot as plt
import numpy as np
import pickle

plt.style.use("seaborn-v0_8-darkgrid")
plt.rcParams.update(
    {
        "lines.linewidth": 1.5,
        "legend.frameon": False,
        # Always save as 'tight'
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0,#.05,
        # Use serif fonts
        "font.family": "serif",
        "mathtext.fontset": "dejavuserif",
        # Use LaTeX for math formatting
        "text.usetex": True,
        "text.latex.preamble": " ".join(
            (r"\usepackage{amsmath}", r"\usepackage{amssymb}", r"\usepackage{siunitx}", r"\usepackage{stix}")
        ),
        # font sizes
        "font.size": 12,
        "legend.fontsize": "x-small",
        "xtick.labelsize": "small",
        "ytick.labelsize": "small",
    }
)


def set_size(width="book", fraction=1, subplots=(1, 1)):
    """Set figure dimensions to avoid scaling in LaTeX.

    Parameters
    ----------
    width: float or string
            Document width in points, or string of predined document type
    fraction: float, optional
            Fraction of the width which you wish the figure to occupy
    subplots: array-like, optional
            The number of rows and columns of subplots.
    Returns
    -------
    fig_dim: tuple
            Dimensions of figure in inches
    """
    if width == "book":
        width_pt = 418.25368
    else:
        width_pt = width

    # Width of figure (in pts)
    fig_width_pt = width_pt * fraction
    # Convert from pt to inches
    # (https://en.wikipedia.org/wiki/Point_(typography), TeX pt)
    inches_per_pt = 1 / 72.27

    # Golden ratio to set aesthetic figure height
    # https://disq.us/p/2940ij3
    golden_ratio = (5 ** 0.5 - 1) / 2

    # Figure width in inches
    fig_width_in = fig_width_pt * inches_per_pt
    # Figure height in inches
    fig_height_in = fig_width_in * golden_ratio * (subplots[0] / subplots[1])

    return (fig_width_in, fig_height_in)


def rle(inarray):
        """ run length encoding. Partial credit to R rle function. 
            Multi datatype arrays catered for including non Numpy
            returns: tuple (runlengths, startpositions, values) """
        ia = np.asarray(inarray)                # force numpy
        n = len(ia)
        if n == 0: 
            return (None, None, None)
        else:
            y = ia[1:] != ia[:-1]               # pairwise unequal (string safe)
            i = np.append(np.where(y), n - 1)   # must include last element posi
            z = np.diff(np.append(-1, i))       # run lengths
            p = np.cumsum(np.append(0, z))[:-1] # positions
            return(z, p, ia[i])


def savefig(fig, path, extension=".pdf", save_pickle=True, **kwargs):
    path.parent.mkdir(exist_ok=True, parents=True)
    fig.savefig(path.with_suffix(extension), **kwargs)
    if save_pickle:
        path.parent.joinpath("pkl").mkdir(exist_ok=True)
        with open(path.parent.joinpath("pkl", path.stem).with_suffix(".pkl"), "wb") as f:
            pickle.dump(fig, f)

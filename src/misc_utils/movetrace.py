import numpy as np


def mask_of_interest(ticks, intervals_of_interest):
    """
    Boolean mask for velocity snippets.

    ticks: time axis from velocity
    intervals_of_interest: (ntrl, 2)
    """
    oi = np.zeros((intervals_of_interest.shape[0], len(ticks)), dtype=bool)
    for i, (s, e) in enumerate(intervals_of_interest):
        oi[i] = (ticks >= s) & (ticks <= e)
    return oi.T


def get_vsnips(v, mask):
    """

    v: velocity
    mask: boolean mask (len(v), ntrl)
    """
    ntrl = mask.shape[1]
    vsnips = []
    for i in range(ntrl):
        vsnips.append(v[mask[:, i]])
    return vsnips


def auc_side_index(v, mask):
    """
    Calculate side index from area under velocity curve

    v: velocity
    mask: boolean mask (len(v), ntrl)
    """
    ntrl = mask.shape[1]
    si = np.zeros(ntrl)
    for i in range(ntrl):
        vsnip = v[mask[:, i]]
        vl = vsnip[vsnip > 0].sum()
        vr = vsnip[vsnip < 0].sum()
        si[i] = (vl - np.abs(vr)) / np.abs(vsnip).sum()
    return si


def path_length(v, mask):
    """
    Calculate path length of velocity curve

    v: velocity
    mask: boolean mask (len(v), ntrl)
    """
    ntrl = mask.shape[1]
    pl = np.zeros(ntrl)
    for i in range(ntrl):
        pl[i] = np.abs(v[mask[:, i]]).sum()
    return pl


def path_tortuosity(v, mask):
    """
    Calculate path tortuoisity of velocity curve.

    This is defined path length C divided by straight path length L.

    v: velocity
    mask: boolean mask (len(v), ntrl)
    """
    ntrl = mask.shape[1]
    t = np.zeros(ntrl)
    for i in range(ntrl):
        vsnip = v[mask[:, i]]
        c = np.abs(vsnip).sum()
        l = np.linalg.norm([len(vsnip), vsnip.sum()])
        t[i] = c / l
    return t

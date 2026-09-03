import numpy as np
import pickle
from misc.omega2_helpers import omega2_sigruns


def find_runs_true(a):
    """
    Finds runs of consecutive True in flat numpy array

    Returns
    -------
    indices of first and last+1 element of a consecutive sequence of True elements
    """
    abs_diff = np.abs(np.diff(a, prepend=False, append=False))
    return np.flatnonzero(abs_diff).reshape(-1, 2)


def unit_lifetime(
    ts_spk, taskvars, min_fr=0.5, max_run=5, fs=1000, return_fr_trl=False
):
    # spike counts between trial start and end
    bins = np.column_stack((taskvars["trl_start"], taskvars["trl_end"]))
    counts_trl = np.histogram(ts_spk, bins=bins.flatten())[0][::2]  # skip ITI
    fr_trl = counts_trl / np.diff(bins, axis=1).squeeze() * fs
    # find where a run of trials below min_fr is more than max_run long
    below = find_runs_true(fr_trl < min_fr)
    runs_exceed = np.asarray([np.diff(below, axis=1).squeeze() > max_run]).flatten()
    if np.sum(runs_exceed) > 0:
        below = below[runs_exceed]
    if len(below) == 0:
        # unit always sufficiently active
        start = 0
        end = len(fr_trl)
    if len(below) > 0:
        # some stretches of below-min_fr longer than max_run
        if below[0, 0] == 0:
            # unit drifts in (i.e. not present in the beginning)
            start = below[0, 1]
            below = below[1:]
            if len(below) > 0:
                # unit drifts out
                end = below[0, 0]
            else:
                # unit stays
                end = len(fr_trl)
        else:
            # unit present in beginning, drifts out later
            start = 0
            end = below[0, 0]
    out = np.arange(start, end)
    if return_fr_trl:
        out = (out, fr_trl[out].mean())
    return out


def lifetime_sufficient(lifetime, taskvars, correct_only=True, n_trl_per_cnd=5):
    cnd = taskvars["cnd"]
    if not np.all(np.in1d(range(1, 5), np.unique(taskvars["cnd"]))):
        raise ValueError("Session doesn't contain all 4 conditions")
    correct = taskvars["te"] == 0

    unit_cnd = cnd[lifetime]
    unit_correct = correct[lifetime]
    uq_cnd, counts = np.unique(unit_cnd[unit_correct], return_counts=True)
    out = np.all(np.in1d(range(1, 5), uq_cnd)) and np.all(counts > 5)
    return out


def get_significant_units(filename, time, minrun, alpha, factor):
    with open(filename, "rb") as f:
        omega2 = pickle.load(f)
    sig = omega2_sigruns(
        omega2.sel(dict(time=time, factor=factor)).squeeze(), minrun=minrun, alpha=alpha
    )
    sig = sig["unit"][(~np.isnan(sig)).any(dim="time")]
    sig = [x[3] for x in sig.unit.data]
    return sig

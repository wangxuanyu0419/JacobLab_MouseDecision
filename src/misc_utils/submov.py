import numpy as np
import warnings


def suppress_warn_mean_slice(func):
    """
    Suppresses warnings associated with means of empty slices.
    """

    def inner(*args, **kwargs):
        with warnings.catch_warnings():
            warnings.filterwarnings(
                action="ignore", message="Mean of empty slice", category=RuntimeWarning
            )
            warnings.filterwarnings(
                action="ignore",
                message="invalid value encountered",
                category=RuntimeWarning,
            )
            return func(*args, **kwargs)

    return inner


def side_index_count(x, toi_loc, ignore_first=False):
    """
    Per-trial side index count computed from submovements

    Parameters
    ----------
    x : pandas.DataFrame (n_submovments,)
        Submovement fits in long form. Contains columns "t0" and "a" for onset time and
        amplitude.
    toi_loc : numpy.ndarray (ntrl, 2)
        Incides into `v` for times of interest
    ignore_first : bool
        Whether to ignore first submovement. This is necessary because the context
        epoch started with a default reset.
    dt : float
        Sampling period

    Returns
    -------
    si : numpy.ndarray (`toi_loc.shape[0]`,)
        Side indices for times of interest specified in `toi_loc`
    """
    si = np.full(toi_loc.shape[0], np.nan)
    for i, (s, e) in enumerate(toi_loc):
        a = x["a"].loc[(x["t0"] >= s) & (x["t0"] <= e)].values
        if ignore_first and len(a) >= 1:
            a = a[1:]
        if len(a) == 0:
            continue
        si[i] = (np.sum(a > 0) - np.sum(a < 0)) / len(a)
    return si


def count(x, toi_loc, ignore_first=False):
    """
    Per-trial submovement count

    Parameters
    ----------
    x : pandas.DataFrame (n_submovments,)
        Submovement fits in long form. Contains columns "t0" and "a" for onset time and
        amplitude.
    toi_loc : numpy.ndarray (ntrl, 2)
        Incides into `v` for times of interest
    ignore_first : bool
        Whether to ignore first submovement. This is necessary because the context
        epoch started with a default reset.
    dt : float
        Sampling period

    Returns
    -------
    left, right : numpy.ndarray (`toi_loc.shape[0]`,)
    """
    left = np.full(toi_loc.shape[0], np.nan)
    right = np.full(toi_loc.shape[0], np.nan)
    for i, (s, e) in enumerate(toi_loc):
        a = x["a"].loc[(x["t0"] >= s) & (x["t0"] <= e)].values
        if ignore_first and len(a) >= 1:
            a = a[1:]
        if len(a) == 0:
            continue
        left[i] = (a > 0).sum()
        right[i] = (a < 0).sum()
    return left, right


@suppress_warn_mean_slice
def pathlength(x, toi_loc, ignore_first=False):
    """
    Per-trial mean submovement pathlength

    Parameters
    ----------
    x : pandas.DataFrame (n_submovments,)
        Submovement fits in long form. Contains columns "t0" and "a" for onset time and
        amplitude.
    toi_loc : numpy.ndarray (ntrl, 2)
        Incides into `v` for times of interest
    ignore_first : bool
        Whether to ignore first submovement. This is necessary because the context
        epoch started with a default reset.
    dt : float
        Sampling period

    Returns
    -------
    left, right : numpy.ndarray (`toi_loc.shape[0]`,)
    """
    left = np.full(toi_loc.shape[0], np.nan)
    right = np.full(toi_loc.shape[0], np.nan)
    for i, (s, e) in enumerate(toi_loc):
        loc = (x["t0"] >= s) & (x["t0"] <= e)
        a = x["a"].loc[loc].values
        if ignore_first and len(a) >= 1:
            a = a[1:]
        if len(a) == 0:
            continue
        left[i] = a[a > 0].mean()
        right[i] = a[a < 0].mean()
    return left, np.abs(right)


@suppress_warn_mean_slice
def duration(x, toi_loc, ignore_first=False):
    """
    Per-trial mean submovement duration

    Parameters
    ----------
    x : pandas.DataFrame (n_submovments,)
        Submovement fits in long form. Contains columns "t0" and "a" for onset time and
        amplitude.
    toi_loc : numpy.ndarray (ntrl, 2)
        Incides into `v` for times of interest
    ignore_first : bool
        Whether to ignore first submovement. This is necessary because the context
        epoch started with a default reset.
    dt : float
        Sampling period

    Returns
    -------
    left, right : numpy.ndarray (`toi_loc.shape[0]`,)
    """
    left = np.full(toi_loc.shape[0], np.nan)
    right = np.full(toi_loc.shape[0], np.nan)
    for i, (s, e) in enumerate(toi_loc):
        loc = (x["t0"] >= s) & (x["t0"] <= e)
        a = x["a"].loc[loc].values
        d = x["d"].loc[loc].values
        if ignore_first and len(a) >= 1:
            a = a[1:]
            d = d[1:]
        if len(a) == 0:
            continue
        left[i] = d[a > 0].mean()
        right[i] = d[a < 0].mean()
    return left, right


@suppress_warn_mean_slice
def vpeak(x, toi_loc, ignore_first=False):
    """
    Per-trial mean submovement velocity peak

    Parameters
    ----------
    x : pandas.DataFrame (n_submovments,)
        Submovement fits in long form. Contains columns "t0" and "a" for onset time and
        amplitude.
    toi_loc : numpy.ndarray (ntrl, 2)
        Incides into `v` for times of interest
    ignore_first : bool
        Whether to ignore first submovement. This is necessary because the context
        epoch started with a default reset.
    dt : float
        Sampling period

    Returns
    -------
    left, right : numpy.ndarray (`toi_loc.shape[0]`,)
    """
    left = np.full(toi_loc.shape[0], np.nan)
    right = np.full(toi_loc.shape[0], np.nan)
    for i, (s, e) in enumerate(toi_loc):
        loc = (x["t0"] >= s) & (x["t0"] <= e)
        a = x["a"].loc[loc].values
        v = x["v"].loc[loc].values
        if ignore_first and len(a) >= 1:
            a = a[1:]
            v = v[1:]
        if len(a) == 0:
            continue
        left[i] = v[a > 0].mean()
        right[i] = v[a < 0].mean()
    return left, np.abs(right)

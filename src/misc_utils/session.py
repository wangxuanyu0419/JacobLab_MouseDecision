import numpy as np
import pandas as pd
import nixio
from pathlib import Path
from encoding_model.taskvariables import load_task_variables
from .movetrace import mask_of_interest, auc_side_index, path_length
from mouse_wheel.python.minjerk.collapsed import side_index_submov
from .submov import side_index_count, count, pathlength, duration, vpeak


def session_usable(
    fnix,
    pl_usable=True,
    md_usable=False,
    min_performance=0.0,
    min_performance_nomiss=0.7,
    min_cnd_performance_nomiss=0.5,
    min_cnd_ncorrect=5,
):
    """
    Determines if session is usable according to defined criteria.

    Parameters
    ----------
    fnix : nixio.file.File
        Pointer to open nixfile.
    pl_usable, md_usable : bool
        Should the histology check on this session have suggested that PL or MD are
        usable.
    min_performance : float
        Fraction of trials (including missings) that need to be correct.
    min_performance_nomiss : float
        Fraction of trials (excluding missings) that need to be correct.
    min_cnd_performance_nomiss : float
        Fraction of trials (excluding missings) per condition that need to be correct.
    min_cnd_ncorrect : int
        Number of minimum correct trials per condition.

    Returns
    -------
    usable : bool
        True if session is usable, False otherwise.
    """
    if not isinstance(fnix, nixio.file.File) and (
        isinstance(fnix, Path) or isinstance(fnix, str)
    ):
        with nixio.File.open(str(fnix), "r") as f:
            return session_usable(
                fnix=f,
                pl_usable=pl_usable,
                md_usable=md_usable,
                min_performance=min_performance,
                min_performance_nomiss=min_performance_nomiss,
                min_cnd_performance_nomiss=min_cnd_performance_nomiss,
                min_cnd_ncorrect=min_cnd_ncorrect,
            )
    # histology
    if pl_usable and not fnix.sections["histology_overview"]["PL_usable"]:
        return False
    if md_usable and not fnix.sections["histology_overview"]["MD_usable"]:
        return False

    # trial outcomes
    te = fnix.blocks[0].data_arrays["trial error"][:]
    correct = te == 0
    nonmiss = te != 1

    performance = correct.mean()
    if performance < min_performance:
        return False

    performance_nomiss = correct[nonmiss].mean()
    if performance_nomiss < min_performance_nomiss:
        return False

    # trial outcomes per condtion
    conditions = fnix.blocks[0].data_arrays["condition"][:]
    for c in np.unique(conditions):
        cnd_corr = correct[nonmiss & (conditions == c)]
        if cnd_corr.mean() < min_cnd_performance_nomiss:
            return False
        if cnd_corr.sum() < min_cnd_ncorrect:
            return False

    return True


def get_trial_info(b, fs=1000):
    """
    Get diverse trial info from a session.

    b : nixio.Block
        Session block
    fs : numeric
        Sampling rate in Hz


    Returns
    -------
    trial_info : pd.MultiIndex
        Trial info with diverse metrics as a multi index
    comments : dict
        Longer description of variables in `trial_info`
    """
    session = b.metadata.name
    taskvars = load_task_variables(b)
    rt = taskvars["reaction_time"]
    te = taskvars["te"]
    cnd = taskvars["cnd"]
    ntrl = len(te)
    grey_start = taskvars["trl_start"] #taskvars["grey_start"]
    ccue_start = taskvars["ccue_start"]
    icue_start = taskvars["icue_start"]
    # impute dummy values for missing trials
    thrx = np.full(ntrl, np.iinfo(np.int64).min, dtype=np.int64)
    thrx[te != 1] = taskvars["threshold_cross"]

    # general trial information
    ctc = pd.Categorical.from_codes(
        np.where(cnd < 3, 0, cnd - 2),
        dtype=pd.CategoricalDtype(["wn", "lpn", "hpn"], ordered=True),
    )
    ctx = pd.Categorical.from_codes(
        np.where(cnd < 3, 0, 1),
        dtype=pd.CategoricalDtype(["defer", "prepare"], ordered=True),
    )
    ins = pd.Categorical.from_codes(
        np.where(np.in1d(cnd, [1, 3]), 0, 1),
        dtype=pd.CategoricalDtype(["left", "right"], ordered=True),
    )
    te = pd.Categorical.from_codes(
        np.where(taskvars["te"] == 6, 2, taskvars["te"]),
        dtype=pd.CategoricalDtype(["correct", "missing", "wrong"], ordered=True),
    )
    cnd = pd.Categorical.from_codes(
        cnd - 1,
        dtype=pd.CategoricalDtype(["ld", "rd", "lp", "rp"], ordered=True),
    )
    moved = np.empty(ntrl, dtype=object)
    moved[np.logical_and(te == "correct", ins == "left")] = "left"
    moved[np.logical_and(te == "correct", ins == "right")] = "right"
    moved[np.logical_and(te == "wrong", ins == "left")] = "right"
    moved[np.logical_and(te == "wrong", ins == "right")] = "left"
    moved[te == "missing"] = "none"
    # submovement- and velocity-derived measures
    submov = pd.DataFrame(
        {
            "t0": b.data_frames["submovements"]["t0"],
            "a": b.data_frames["submovements"]["a"],
            "d": b.data_frames["submovements"]["d"],
        }
    )
    submov["v"] = 1.875 * submov["a"] / submov["d"]  # peak velocity (m / s)
    v = b.data_arrays["velocity reconstructed"]
    vt = np.array(v.dimensions[0].ticks)
    v = v[:]

    toi = np.column_stack((grey_start, grey_start + 500)) / fs
    moi = mask_of_interest(vt, toi)
    cntsmgry500left, cntsmgry500right = count(submov, toi, ignore_first=False)
    dursmgry500left, dursmgry500right = duration(submov, toi, ignore_first=False)
    plensmgry500left, plensmgry500right = pathlength(submov, toi, ignore_first=False)
    vpeaksmgry500left, vpeaksmgry500right = vpeak(submov, toi, ignore_first=False)
    sismgry500 = side_index_submov(submov, toi, ignore_first=False)
    siaucgry500 = auc_side_index(v, moi)
    plgry500 = path_length(v, moi)

    toi = np.column_stack((ccue_start, ccue_start + 600)) / fs
    moi = mask_of_interest(vt, toi)
    cntsmctx600left, cntsmctx600right = count(submov, toi, ignore_first=True)
    dursmctx600left, dursmctx600right = duration(submov, toi, ignore_first=True)
    plensmctx600left, plensmctx600right = pathlength(submov, toi, ignore_first=True)
    vpeaksmctx600left, vpeaksmctx600right = vpeak(submov, toi, ignore_first=True)
    sismctx600 = side_index_submov(submov, toi, ignore_first=True)
    siaucctx600 = auc_side_index(v, moi)
    plctx600 = path_length(v, moi)

    toi = np.column_stack((ccue_start, icue_start)) / fs
    moi = mask_of_interest(vt, toi)
    sismctxins = side_index_submov(submov, toi, ignore_first=True)
    siaucctxins = auc_side_index(v, moi)
    plctxins = path_length(v, moi)

    toi = np.column_stack((icue_start, icue_start + 200)) / fs
    moi = mask_of_interest(vt, toi)
    sismins200 = side_index_submov(submov, toi, ignore_first=True)
    siaucins200 = auc_side_index(v, moi)
    plins200 = path_length(v, moi)

    toi = np.column_stack((icue_start[thrx > 0], thrx[thrx > 0])) / fs
    moi = mask_of_interest(vt, toi)
    cntsminsthxleft = np.full(thrx.shape, np.nan)
    cntsminsthxright = np.full(thrx.shape, np.nan)
    cntsminsthxleft[thrx > 0], cntsminsthxright[thrx > 0] = count(
        submov, toi, ignore_first=False
    )
    dursminsthxleft = np.full(thrx.shape, np.nan)
    dursminsthxright = np.full(thrx.shape, np.nan)
    dursminsthxleft[thrx > 0], dursminsthxright[thrx > 0] = duration(
        submov, toi, ignore_first=False
    )
    plensminsthxleft = np.full(thrx.shape, np.nan)
    plensminsthxright = np.full(thrx.shape, np.nan)
    plensminsthxleft[thrx > 0], plensminsthxright[thrx > 0] = pathlength(
        submov, toi, ignore_first=False
    )
    vpeaksminsthxleft = np.full(thrx.shape, np.nan)
    vpeaksminsthxright = np.full(thrx.shape, np.nan)
    vpeaksminsthxleft[thrx > 0], vpeaksminsthxright[thrx > 0] = vpeak(
        submov, toi, ignore_first=False
    )
    sisminsthx = np.full(thrx.shape, np.nan)
    sisminsthx[thrx > 0] = side_index_submov(submov, toi, ignore_first=False)
    siaucinsthx = np.full(thrx.shape, np.nan)
    siaucinsthx[thrx > 0] = auc_side_index(v, moi)
    plinsthx = np.full(thrx.shape, np.nan)
    plinsthx[thrx > 0] = path_length(v, moi)

    trial_info = {
        "trialnum": np.arange(ntrl),
        "ctc": ctc,
        "ctx": ctx,
        "ins": ins,
        "te": te,
        "rt": rt,
        "cnd": cnd,
        "grey_start": grey_start,
        "ccue_start": ccue_start,
        "icue_start": icue_start,
        "thrx": thrx,
        "moved": moved,
        "cntsmgry500left": cntsmgry500left,
        "cntsmgry500right": cntsmgry500right,
        "cntsmctx600left": cntsmctx600left,
        "cntsmctx600right": cntsmctx600right,
        "cntsminsthxleft": cntsminsthxleft,
        "cntsminsthxright": cntsminsthxright,
        "dursmgry500left": dursmgry500left,
        "dursmgry500right": dursmgry500right,
        "dursmctx600left": dursmctx600left,
        "dursmctx600right": dursmctx600right,
        "dursminsthxleft": dursminsthxleft,
        "dursminsthxright": dursminsthxright,
        "plensmgry500left": plensmgry500left,
        "plensmgry500right": plensmgry500right,
        "plensmctx600left": plensmctx600left,
        "plensmctx600right": plensmctx600right,
        "plensminsthxleft": plensminsthxleft,
        "plensminsthxright": plensminsthxright,
        "vpeaksmgry500left": vpeaksmgry500left,
        "vpeaksmgry500right": vpeaksmgry500right,
        "vpeaksmctx600left": vpeaksmctx600left,
        "vpeaksmctx600right": vpeaksmctx600right,
        "vpeaksminsthxleft": vpeaksminsthxleft,
        "vpeaksminsthxright": vpeaksminsthxright,
        "sismgry500": sismgry500,
        "siaucgry500": siaucgry500,
        "plgry500": plgry500,
        "sismctx600": sismctx600,
        "siaucctx600": siaucctx600,
        "plctx600": plctx600,
        "sismctxins": sismctxins,
        "siaucctxins": siaucctxins,
        "plctxins": plctxins,
        "sismins200": sismins200,
        "siaucins200": siaucins200,
        "plins200": plins200,
        "sisminsthx": sisminsthx,
        "siaucinsthx": siaucinsthx,
        "plinsthx": plinsthx,
    }
    comments = {
        "trialnum": "trial number",
        "ctc": "context cue",
        "ctx": "context",
        "ins": "instruction",
        "te": "trial error",
        "rt": "response time",
        "cnd": "condition",
        "grey_start": "onset of grey screen presentation",
        "ccue_start": "onset of context cue presentation",
        "icue_start": "onset of instruction cue presentation",
        "thrx": "threshold crossing (-1 for missing trials)",
        "moved": "actual movement",
        "cntsmgry500left": "",
        "cntsmgry500right": "",
        "cntsmctx600left": "",
        "cntsmctx600right": "",
        "cntsminsthxleft": "",
        "cntsminsthxright": "",
        "dursmgry500left": "",
        "dursmgry500right": "",
        "dursmctx600left": "",
        "dursmctx600right": "",
        "dursminsthxleft": "",
        "dursminsthxright": "",
        "plensmgry500left": "",
        "plensmgry500right": "",
        "plensmctx600left": "",
        "plensmctx600right": "",
        "plensminsthxleft": "",
        "plensminsthxright": "",
        "vpeaksmgry500left": "",
        "vpeaksmgry500right": "",
        "vpeaksmctx600left": "",
        "vpeaksmctx600right": "",
        "vpeaksminsthxleft": "",
        "vpeaksminsthxright": "",
        "sismctx600": "submovement-derived side index context cue to 600 post",
        "siaucctx600": "area under velo curve side index context cue to 600 post",
        "plctx600": "path length context cue to 600 post",
        "sismctxins": "submovement-derived side index context cue to instruct",
        "siaucctxins": "area under velo curve side index context cue to instruct",
        "plctxins": "path length context cue to instruct",
        "sismins200": "submovement-derived side index instruct to 200 post",
        "siaucins200": "area under velo curve side index instruct to 200 post",
        "plctxins200": "path length instruct to 200 post",
        "sisminsthx": "submovement-derived side index instruct to threshX",
        "siaucinsthx": "area under velo curve side index instruct to threshX",
        "plctxinsthx": "path length instruct to threshX",
    }
    trial_idx = pd.MultiIndex.from_tuples(
        [x for x in zip(*trial_info.values())], names=trial_info.keys()
    )
    trial_idx.name = session
    trial_idx.pl_usable = b.file.sections["histology_overview"]["PL_usable"]
    trial_idx.md_usable = b.file.sections["histology_overview"]["MD_usable"]
    return trial_idx, comments

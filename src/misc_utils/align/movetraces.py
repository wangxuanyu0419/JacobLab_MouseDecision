import numpy as np
import xarray as xr
import nixio
from ..movetrace import get_vsnips
from encoding_model.taskvariables import load_task_variables
from ..session import get_trial_info


def mask_of_interest_indexbased(ticks, alignment, pre, post):
    closest = np.argmin(np.abs(ticks[None, :] - alignment[:, None]), axis=1)
    moi = np.zeros((len(ticks), len(alignment)), dtype=bool)
    for i in range(len(alignment)):
        c = closest[i]
        moi[int(c + pre) : int(c + post), i] = True
    return moi


def align_movetraces(
    filename,
    align_start=-700,
    align_end=700,
    fs=1000,
):
    peri_alignment_time = np.arange(align_start, align_end)
    session = filename.name.split(".")[0]
    animal, date = session.split("_")
    with nixio.File.open(str(filename), "r") as f:
        b = f.blocks[0]
        taskvars = load_task_variables(b)
        te = taskvars["te"]
        ntrl = len(te)
        perf_exmiss = (te[te != 1] == 0).mean()
        pl_usable = f.sections["histology_overview"]["PL_usable"]
        md_usable = f.sections["histology_overview"]["MD_usable"]
        ccue_start = b.data_arrays["positions context cue on"][:]
        icue_start = b.data_arrays["positions instruction cue on"][:]

        trial_idx, comments = get_trial_info(b, fs=fs)
        v = b.data_arrays["velocity reconstructed"]
        vt = np.array(v.dimensions[0].ticks)
        v = v[:]

        moi = mask_of_interest_indexbased(vt, ccue_start, align_start, align_end)
        aligned_ccue = get_vsnips(v, moi)

        moi = mask_of_interest_indexbased(vt, icue_start, align_start, align_end)
        aligned_icue = get_vsnips(v, moi)

        ds = xr.Dataset(
            {
                "ccue_aligned": (["trial", "time"], np.stack(aligned_ccue)),
                "icue_aligned": (["trial", "time"], np.stack(aligned_icue)),
            },
            coords={"trial": trial_idx, "time": peri_alignment_time},
        )
        ds = ds.assign_coords(trial=ds.trial.assign_attrs(comments))
        ds = ds.assign_attrs(
            {
                "pl_usable": pl_usable,
                "md_usable": md_usable,
                "perf_exmiss": perf_exmiss,
                "session": session,
                "animal": animal,
                "date": date,
            }
        )
        return ds

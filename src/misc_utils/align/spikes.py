import numpy as np
import pandas as pd
import xarray as xr
import nixio
from ..session import get_trial_info, session_usable
from ..unit import unit_lifetime, lifetime_sufficient
from encoding_model.taskvariables import load_task_variables
import pickle
from pathlib import Path
from tqdm import tqdm


def align_spikes(
    filename,
    unit_criteria,
    align_start=-700,
    align_end=700,
    fs=1000,
    pool_per_channel=False,
):
    # minimum average firing rate across trials (gray screen to iti start)
    if "min_fr" not in unit_criteria.keys():
        min_fr = 0.5
    else:
        min_fr = unit_criteria["min_fr"]
    # maximum number of consecutive trials with firing rate below `min_fr`
    if "max_run" not in unit_criteria.keys():
        max_run = 5
    else:
        max_run = unit_criteria["max_run"]
    # minimum number of trials per condition lp, ld, rp, rd
    if "n_trl_per_cnd" not in unit_criteria.keys():
        n_trl_per_cnd = 5
    else:
        n_trl_per_cnd = unit_criteria["n_trl_per_cnd"]
    peri_alignment_time = np.arange(align_start, align_end)
    bins_alignment = np.arange(align_start - 0.5, align_end + 0.5)
    session = filename.name.split(".")[0]
    animal, date = session.split("_")
    with nixio.File.open(str(filename), "r") as f:
        b = f.blocks[0]
        taskvars = load_task_variables(b)
        cnd = taskvars["cnd"]
        te = taskvars["te"]
        ntrl = len(te)
        perf = (te == 0).mean()
        exmiss = te != 1
        perf_exmiss = (te[exmiss] == 0).mean()
        perf_exmiss_ld = (te[((cnd == 1) & exmiss)] == 0).mean()
        perf_exmiss_rd = (te[((cnd == 2) & exmiss)] == 0).mean()
        perf_exmiss_lp = (te[((cnd == 3) & exmiss)] == 0).mean()
        perf_exmiss_rp = (te[((cnd == 4) & exmiss)] == 0).mean()
        ncorr_ld = ((te == 0) & (cnd == 1)).sum()
        ncorr_rd = ((te == 0) & (cnd == 2)).sum()
        ncorr_lp = ((te == 0) & (cnd == 3)).sum()
        ncorr_rp = ((te == 0) & (cnd == 4)).sum()
        pl_usable = f.sections["histology_overview"]["PL_usable"]
        md_usable = f.sections["histology_overview"]["MD_usable"]
        aligned_count = np.zeros((ntrl, len(peri_alignment_time)), dtype=np.uint16)
        grey_start = taskvars["grey_start"]
        ccue_start = taskvars["ccue_start"]
        icue_start = taskvars["icue_start"]
        # impute dummy values for missing trials
        thrx = np.full(ntrl, np.iinfo(np.int64).min, dtype=np.int64)
        thrx[te != 1] = taskvars["threshold_cross"]

        unit_idx = []
        aligned_grey = []
        aligned_ccue = []
        aligned_icue = []
        aligned_resp = []
        unit_lifetimes = []
        data_arrays = []
        for da in b.data_arrays:
            if "ks_" not in da.name:
                continue
            if da.metadata["quality"] not in unit_criteria["quality"]:
                continue
            if da.sources[0].metadata["region"] not in unit_criteria["region"]:
                continue
            data_arrays += [da]
        if pool_per_channel:
            n_da = len(data_arrays)
            ts = np.array([None] * n_da, dtype=object)
            channels = np.zeros(n_da, dtype=np.int8)
            regions = [None] * n_da
            for ida, da in enumerate(data_arrays):
                channels[ida] = int(da.sources[0].name)
                regions[ida] = da.sources[0].metadata["region"]
                ts[ida] = np.round(da[:] * fs).astype(np.int64)
            data_arrays = []
            for ich in np.unique(channels):
                this_channel = np.flatnonzero(channels == ich)
                region = regions[this_channel[0]]
                data_arrays += [
                    (
                        np.sort(np.concatenate(ts[this_channel])),
                        ich,
                        region,
                    )
                ]

        for da in data_arrays:
            if pool_per_channel:
                ts, channel, region = da
                unit_name = f"{session}_{channel:02}_pooled"
                quality = "_".join(unit_criteria["quality"])
            else:
                ts = np.round(da[:] * fs).astype(np.int64)
                channel = int(da.sources[0].name)
                region = da.sources[0].metadata["region"]
                unit_name = f"{session}_{da.name}"
                quality = da.metadata["quality"]
            # unit usable?
            lifetime, fr_trl = unit_lifetime(
                ts, taskvars, min_fr=min_fr, max_run=max_run, fs=fs, return_fr_trl=True
            )
            sufficient = lifetime_sufficient(
                lifetime, taskvars, correct_only=True, n_trl_per_cnd=n_trl_per_cnd
            )
            if not sufficient:
                continue
            this_unit_idx = (
                session,
                animal,
                date,
                unit_name,
                region,
                channel,
                quality,
                perf,
                perf_exmiss,
                perf_exmiss_ld,
                perf_exmiss_rd,
                perf_exmiss_lp,
                perf_exmiss_rp,
                ncorr_ld,
                ncorr_rd,
                ncorr_lp,
                ncorr_rp,
                pl_usable,
                md_usable,
                fr_trl,
            )
            aligned_ts = {
                "gry": grey_start,
                "ctc": ccue_start,
                "ins": icue_start,
                "rsp": thrx,
            }
            aligned_count = {
                "gry": aligned_count.copy(),
                "ctc": aligned_count.copy(),
                "ins": aligned_count.copy(),
                "rsp": aligned_count.copy(),
            }
            for to, to_ts in aligned_ts.items():
                aligned_count[to] = np.apply_along_axis(
                    lambda x: np.histogram(x, bins=bins_alignment)[0],
                    1,
                    ts[None, :] - to_ts[:, None],
                )
            aligned_grey.append(aligned_count["gry"])
            aligned_ccue.append(aligned_count["ctc"])
            aligned_icue.append(aligned_count["ins"])
            aligned_resp.append(aligned_count["rsp"])
            unit_idx.append(this_unit_idx)
            unit_lifetimes.append(lifetime)
        if len(unit_idx) == 0:
            return
        unit_idx = pd.MultiIndex.from_tuples(
            unit_idx,
            names=(
                "session",
                "animal",
                "date",
                "name",
                "region",
                "channel",
                "quality",
                "sess_perf",
                "sess_perf_exmiss",
                "perf_exmiss_ld",
                "perf_exmiss_rd",
                "perf_exmiss_lp",
                "perf_exmiss_rp",
                "ncorr_ld",
                "ncorr_rd",
                "ncorr_lp",
                "ncorr_rp",
                "PL_usable",
                "MD_usable",
                "fr_trl",
            ),
        )

        trial_idx, comments = get_trial_info(b, fs=fs)
        # workaround for xarray: get rid of the name in trial_idx, otherwise it thinks
        # the session name is the dimensionality
        if trial_idx.name is not None:
            trial_idx.name = None

        ds = xr.Dataset(
            {
                "grey_aligned": (["unit", "trial", "time"], np.stack(aligned_grey)),
                "ccue_aligned": (["unit", "trial", "time"], np.stack(aligned_ccue)),
                "icue_aligned": (["unit", "trial", "time"], np.stack(aligned_icue)),
                "resp_aligned": (["unit", "trial", "time"], np.stack(aligned_resp)),
                "alive": (
                    ["unit", "trial"],
                    np.row_stack([np.in1d(np.arange(ntrl), x) for x in unit_lifetimes]),
                ),
            },
            coords={"unit": unit_idx, "trial": trial_idx, "time": peri_alignment_time},
        )
        ds = ds.assign_coords(trial=ds.trial.assign_attrs(comments))
        return ds


def read_spikes(filename, unit_criteria, align_start=-700, align_end=700, fs=1000):
    session = filename.name.split(".")[0]
    animal, date = session.split("_")
    with nixio.File.open(str(filename), "r") as f:
        b = f.blocks[0]
        taskvars = load_task_variables(b)
        rt = taskvars["reaction_time"]
        te = taskvars["te"]
        ntrl = len(te)
        perf = (te == 0).mean()
        perf_exmiss = (te[te != 1] == 0).mean()
        pl_usable = f.sections["histology_overview"]["PL_usable"]
        md_usable = f.sections["histology_overview"]["MD_usable"]
        grey_start = taskvars["grey_start"]
        icue_start = taskvars["icue_start"]
        trl_start = taskvars["trl_start"]
        trl_end = taskvars["trl_end"]
        # impute dummy values for missing trials
        thrx = np.full(ntrl, np.iinfo(np.int64).min, dtype=np.int64)
        thrx[te != 1] = taskvars["threshold_cross"]
        ctc = pd.Categorical.from_codes(
            np.where(taskvars["cnd"] < 3, 0, taskvars["cnd"] - 2),
            dtype=pd.CategoricalDtype(["wn", "lpn", "hpn"], ordered=True),
        )
        ctx = pd.Categorical.from_codes(
            np.where(taskvars["cnd"] < 3, 0, 1),
            dtype=pd.CategoricalDtype(["defer", "prepare"], ordered=True),
        )
        ins = pd.Categorical.from_codes(
            np.where(np.in1d(taskvars["cnd"], [1, 3]), 0, 1),
            dtype=pd.CategoricalDtype(["left", "right"], ordered=True),
        )
        te = pd.Categorical.from_codes(
            np.where(taskvars["te"] == 6, 2, taskvars["te"]),
            dtype=pd.CategoricalDtype(["correct", "missing", "wrong"], ordered=True),
        )

        df_trials = pd.DataFrame(
            {
                "trial": np.arange(ntrl),
                "response_time": rt,
                "trial_error": te,
                "ctc": ctc,
                "ctx": ctx,
                "ins": ins,
                "ctc_on": ccue_start - trl_start,
                "ins_on": icue_start - trl_start,
                "thrx": (thrx - trl_start).astype(np.int64),
            }
        )
        unit_dfs = []
        for da in b.data_arrays:
            if "ks_" not in da.name:
                continue
            if da.metadata["quality"] not in unit_criteria["quality"]:
                continue
            if da.sources[0].metadata["region"] not in unit_criteria["region"]:
                continue
            # unit usable?
            ts = np.round(da[:] * fs).astype(np.int64)
            lifetime = unit_lifetime(ts, taskvars, min_fr=0.5, max_run=5, fs=fs)
            sufficient = lifetime_sufficient(
                lifetime, taskvars, correct_only=True, n_trl_per_cnd=5
            )
            if not sufficient:
                continue
            ts_trials = [None] * ntrl
            for i, (s, e) in enumerate(zip(trl_start, trl_end)):
                ts_trials[i] = ts[np.logical_and(ts >= s, ts < e)] - s
            df_unit = df_trials.copy()
            df_unit = df_unit.assign(
                session=session,
                animal=animal,
                date=date,
                name=f"{session}_{da.name}",
                region=da.sources[0].metadata["region"],
                channel=int(da.sources[0].name),
                sess_perf=perf,
                sess_perf_exmiss=perf_exmiss,
                PL_usable=pl_usable,
                MD_usable=md_usable,
                ts=ts_trials,
            )
            df_unit = df_unit.iloc[lifetime]
            unit_dfs += [df_unit]
        if len(unit_dfs) == 0:
            return
        else:
            return pd.concat(unit_dfs)


def load_datasets_spikes(
    region=["PL"],
    path_dump="/home/daniel/units_ball/svm",
    min_fr=1,
    align_end=1200,
    mintrl=5,
    session_criteria={},
):
    pl_usable = False
    md_usable = False
    if "PL" in region:
        pl_usable = True
    if "MD" in region:
        md_usable = True
    # need to rename PL to PFC, since that's the nomenclature in the nix file
    region = [x.replace("PL", "PFC") for x in region]
    filename_pkl = f"good_{'_'.join(region)}_{min_fr}_{align_end}.pkl"
    filename_pkl = Path(path_dump).joinpath(filename_pkl)

    if filename_pkl.exists():
        with open(filename_pkl, "rb") as f:
            datasets = pickle.load(f)
    else:
        unit_criteria = {
            "quality": ["good"],
            "region": region,
            "min_fr": 1,
            "max_run": 5,
            "n_trl_per_cnd": mintrl,
        }
        filenames = list(
            Path.home()
            .joinpath("nas", "neon", "homes", "daniel", "recs")
            .glob("*/*.nix")
        )
        datasets = []
        for filename in tqdm(filenames):
            # Set `pl_usable` and `md_usable` to `False` to get all units.
            # Filtering will be done below.
            if not session_usable(
                filename, pl_usable=False, md_usable=False, **session_criteria
            ):
                continue
            ds = align_spikes(
                filename, unit_criteria, pool_per_channel=False, align_end=align_end
            )
            if ds is None:
                continue

            # include units only from sessions with histological evidence
            ds_sel = []
            ds_pl_usable = ds.PL_usable.data[0]
            ds_md_usable = ds.MD_usable.data[0]
            if pl_usable and ds_pl_usable:
                ds_sel.append(ds.sel(region="PFC"))
            if md_usable and ds_md_usable:
                ds_sel.append(ds.sel(region="MD"))
            if len(ds_sel) == 0:
                continue

            ds_sel = xr.concat(ds_sel, dim="unit")
            datasets += [ds_sel]
        with open(filename_pkl, "wb") as f:
            pickle.dump(datasets, f)
    return datasets

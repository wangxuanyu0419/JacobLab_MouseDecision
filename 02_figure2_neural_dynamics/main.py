import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import pickle
from scipy.signal import find_peaks
import xarray as xr
import functools
from pathlib import Path
from scipy.signal import windows, oaconvolve
from zetapy import getZeta
from tqdm.contrib.concurrent import process_map

def get_preferences_single(*args):
    ngroups = len(args)
    argmaxs = [x.idxmax(axis=1) for x in args]
    df = pd.concat(argmaxs, axis=1)
    mapper = {k: f"layer{k + 1}" for k in range(ngroups)}
    df = df.rename(mapper, axis=1)
    return df

def smoothed_firing_rate_shf(datasets, event, factor, condition, units, sd, te="correct"):
    # similar to the smooth firing rate function, here we randomly split half for each unit
    units_datasets = [[],[]]
    # smooth them
    win = windows.gaussian(sd * 9, sd)
    win /= win.sum()
    for ds in datasets:
        # get trial with valid `te`
        ds = ds.sel(te=te)
        if units is not None:
            # select units
            ds = ds.sel(unit=np.in1d(ds["name"], units))
        nunit = ds.dims["unit"]
        ntrl = ds.dims["trial"]
        trli = np.arange(ntrl)
        np.random.shuffle(trli)
        splt = len(trli)//2
        trlshf0 = trli[:splt]
        trlshf1 = trli[splt:]
        if nunit == 0:
            continue
        for isplt in np.arange(2):
            if isplt==0:
                dsplt = ds.isel(trial=trlshf0)
            else:
                dsplt = ds.isel(trial=trlshf1)
            units_ds = [None] * nunit
            for iunit in range(nunit):
                unit = dsplt.isel(unit=iunit)
                # trial in which unit was alive
                unit = unit.sel(trial=unit["alive"])
                if factor is not None and condition is not None:
                    if ~np.any(unit[factor]==condition):
                        # if no valid trial exist, use non-split ds
                        unit = ds.isel(unit=iunit)
                        unit = unit.sel(trial=unit["alive"])
                    # get the trials with the condition
                    unit = unit.sel({factor: condition})
                # get the event aligned data
                unit = unit[event]
                # mean across trials
                unit = unit.mean("trial")
                units_ds[iunit] = unit
            units_ds = xr.concat(units_ds, dim="unit")
            units_ds = units_ds.assign_coords(unit=ds.unit)
            units_datasets[isplt].append(units_ds)
    for isplt in np.arange(2):
        units_datasets[isplt] = xr.concat(units_datasets[isplt], dim="unit")
        units_datasets[isplt].data = oaconvolve(
            units_datasets[isplt].data, win[None, :], axes=1, mode="same"
        )
    return units_datasets
    
def smoothed_firing_rate(datasets, event, factor, condition, units, sd, te="correct"):
    units_datasets = []
    for ds in datasets:
        # get trial with valid `te`
        ds = ds.sel(te=te)
        if units is not None:
            # select units
            ds = ds.sel(unit=np.in1d(ds["name"], units))
        nunit = ds.dims["unit"]
        if nunit == 0:
            continue
        units_ds = [None] * nunit
        for iunit in range(nunit):
            unit = ds.isel(unit=iunit)
            # trial in which unit was alive
            unit = unit.sel(trial=unit["alive"])
            # get the event aligned data
            unit = unit[event]
            if factor is not None and condition is not None:
                # get the trials with the condition
                unit = unit.sel({factor: condition})
            # mean across trials
            unit = unit.mean("trial")
            units_ds[iunit] = unit
        units_ds = xr.concat(units_ds, dim="unit")
        units_ds = units_ds.assign_coords(unit=ds.unit)
        units_datasets.append(units_ds)
    units_datasets = xr.concat(units_datasets, dim="unit")
    # smooth them
    win = windows.gaussian(sd * 9, sd)
    win /= win.sum()
    units_datasets.data = oaconvolve(
        units_datasets.data, win[None, :], axes=1, mode="same"
    )
    return units_datasets

def findpeak_cnd(x, toi):
    xoi = x.sel(time_frz=toi)
    ipos, ppos = find_peaks(xoi, height=0)
    if len(ipos) == 0:
        return np.nan
    return toi[ipos[np.argmax(ppos["peak_heights"])]]

def binary_to_timestamps(x):
    nunit = len(x["unit"])
    units = [None] * nunit
    for iunit in range(nunit):
        units[iunit] = bin_to_ts_unit(x.isel(unit=iunit))
    # out = xr.concat(units, dim="unit")
    # out = out.assign_coords(unit=x["unit"])
    return units


def bin_to_ts_unit(x):
    das = []
    for da in x:
        if da == "alive":
            continue
        das.append(bin_to_ts_da(x[da]))
    # das.append(x["alive"])
    return das


def bin_to_ts_da(x):
    ntrl = len(x["trial"])
    ts = [None] * ntrl
    for itrl in range(ntrl):
        ts[itrl] = bin_to_ts_trial(x.isel(trial=itrl))
    ts = xr.DataArray(
        np.array(ts, dtype=object),
        dims=["trial"],
        coords={"trial": x["trial"]},
        name=x.name,
    )
    return ts


def bin_to_ts_trial(x):
    ts = []
    for i in range(1000):
        spikes = x > i
        if spikes.any():
            ts.append(x.time[spikes])
        else:
            if len(ts) == 0:
                return np.array(ts)
            out = np.concatenate(ts)
            if i > 1:  # multiple spikes per ms, need to sort
                out = np.sort(out)
            return out

def zeta_session(x, varname=None, factor=None, stim_time=(None, None), offset=1400):
    nunit = x.shape[0]
    das = []
    for iunit in range(nunit):
        z = zeta_unit(
            x[iunit,:,:],
            varname=varname,
            factor=factor,
            stim_time=stim_time,
            offset=offset,
        )
        das.append(z)
    out = xr.concat(das, dim="unit")
    out = out.assign_coords(unit=x["unit"])
    return out
    
def zeta_unit(x, varname=None, factor=None, stim_time=(None, None), offset=1400):
    factors = ['grey_aligned','ccue_aligned','icue_aligned','resp_aligned']
    da = x[np.where(factors==factor),]
    lvls = np.unique(da[factor])
    z = {}
    for l in lvls:
        sel = (da["te"] == "correct") & (da[factor] == l) & x["alive"]
        z[l] = ts_to_zeta(da.sel(trial=sel), stim_time=stim_time, offset=offset)
    out = pd.DataFrame.from_dict(z, orient="index")
    rate = out.pop("rate")
    time = out.pop("t")

    out.index.set_names(factor, inplace=True)
    out = xr.Dataset.from_dataframe(out)

    rate = rate.apply(pd.Series)
    rate.index.rename(factor, inplace=True)
    rate.columns.rename("time_ifr", inplace=True)
    rate = xr.DataArray(rate)
    assert np.allclose(rate["time_ifr"].data, time.iloc[0])

    out = out.assign({"rate_ifr": rate})

    return out

def ts_to_zeta(x, stim_time=(None, None), offset=1400, fs=1000):
    """
    Provide timestamps as milliseconds, it's converted to seconds.
    Zetapy actually makes a difference in the caluclation of the instantaneous
    FR's variability, dependent on the sampling rate...
    """
    ntrl = len(x)
    offsets = np.arange(ntrl) * offset
    # add offsets and concatenate
    ts_spk = np.concatenate(x + offsets)
    # stimulus defined as time of interest, even though the stimulus might've been
    # longer or shorter
    ts_stim = offsets[:, None] + np.array(stim_time)[None, :]

    ts_spk = ts_spk / fs
    ts_stim = ts_stim / fs
    stim_time = (stim_time[0] / fs, stim_time[1] / fs)
    dblUseMaxDur = stim_time[1] - stim_time[0]

    pvalue, latencies, zeta, rate = getZeta(
        ts_spk,
        ts_stim,
        intResampNum=100,
        intLatencyPeaks=4,
        tplRestrictRange=stim_time,
        boolReturnZETA=True,
        boolReturnRate=True,
        dblUseMaxDur=dblUseMaxDur,
    )

    if pvalue != 1 and not any(np.isnan(latencies)):
        # If pvalue is below 1 but latencies is nan, then the algorithm found a peak
        #   outside `tplRestrictRange`. While there might be significant modulation
        #   outside the time window of interest, we discard it here.

        # post-process latencies
        latencies *= fs
        latencies = np.round(latencies)
        # post-process times for spike rate
        t = zeta["vecSpikeT"] * fs
        ifr = rate["vecRate"]
        teval = np.arange(t.min(), t.max(), 1)
        ifr = np.interp(teval, t, ifr)

        out = {
            "zeta_pvalue": pvalue,
            "zeta_score": zeta["dblZeta"],
            "latency_zeta": latencies[0],
            "latency_negzeta": latencies[1],
            "latency_peak": latencies[2],
            "latency_fwhm": latencies[3],
            "zeta_tempdev": zeta["dblD"],
            "zeta_peakidx": zeta["intPeakIdx"],
            "zeta_cohen_d": zeta["dblMeanD"],
            "zeta_meanp": zeta["dblMeanP"],
            "rate": ifr,
            "t": teval,
        }
    else:
        out = {
            "zeta_pvalue": 1,
            "zeta_score": np.nan,
            "latency_zeta": np.nan,
            "latency_negzeta": np.nan,
            "latency_peak": np.nan,
            "latency_fwhm": np.nan,
            "zeta_tempdev": np.nan,
            "zeta_peakidx": np.nan,
            "zeta_cohen_d": np.nan,
            "zeta_meanp": np.nan,
            "rate": np.full((int(dblUseMaxDur * fs)), np.nan),
            "t": np.arange(stim_time[0] * fs, stim_time[1] * fs),
        }

    return out
    
def main():
    datapath = Path("/home/xuanyu/Documents/units_ball/")
    filename = datapath.joinpath("good_plmd_alivemeanfrtrl1hz_aliventrl5.pkl")
    with open(filename, "rb") as f:
        datasets = pickle.load(f)
    # convert binary spike trains to timestamps
    ts = process_map(
        binary_to_timestamps,
        [ds[["ccue_aligned", "icue_aligned", "alive"]] for ds in datasets],
        desc="converting spike trains to timestamps",
    )
    # compute ZETA
    params = zeta_params()
    for name, (p) in params.items():
        fun = functools.partial(zeta_session, **p)
        z = process_map(fun, ts, desc=f"calculate zeta for {name}")
        z = xr.concat(z, dim="unit")
        z = xr.merge((z, frz))
        z = z.assign_attrs(
            parameters=", ".join(tuple(f"{k}={v}" for k, v in p.items()))
        )
        with open(datapath.joinpath("zeta", name).with_suffix(".pkl"), "wb") as f:
            pickle.dump(z, f)

if __name__ == "__main__":
    main()

import numpy as np
import pandas as pd
from submo.submo.minjerk.core import vmj
import matplotlib.pyplot as plt
from scipy.stats import sem

def vel_by_ctx(dt,ctx,t,fs=1000):
    # calculates the L/R SM traces by each session, select correct trials and context, sort by session
    # ctx: 'defer', 'prepleft', or 'prepright'
    
    sessions = dt["sess"].unique()
    corr = dt["te"].values==0
    vel = pd.DataFrame(columns=["sess","v","vl","vr"])
    for i,sess in enumerate(sessions):
        sessel = dt["sess"]==sess
        v = np.zeros(t.size)
        vl = np.zeros(t.size)
        vr = np.zeros(t.size)
        if ctx=="defer":
            idx_ctx = dt["context"].values=="defer"
        else:
            idx_ctx = (dt["context"].values=="prepare") & (dt["required"].values==ctx[4:])
        x = dt.loc[sessel & corr & idx_ctx]
        t0_ctx = (x["t0"].values - x["ccue"].values)/fs
        for t0,d,a in zip(t0_ctx,x["d"].values, x["a"].values):
            v = v + vmj(t0, d, a, t)
            if a>=0:
                vl = vl + vmj(t0, d, a, t)
            else:
                vr = vr + vmj(t0, d, a, t)
        vel.loc[i] = [sess,v,vl,vr];
    return vel

def vel_by_instrc(dt,instrc,t,fs=1000):
    # calculates the L/R SM traces by each session, select correct trials and context, sort by session
    # instrc: 'leftprep', 'leftdefer', 'rightprep', 'rightdefer'
    
    sessions = dt["sess"].unique()
    corr = dt["te"].values==0
    vel = pd.DataFrame(columns=["sess","v","vl","vr"])
    for i,sess in enumerate(sessions):
        sessel = dt["sess"]==sess
        v = np.zeros(t.size)
        vl = np.zeros(t.size)
        vr = np.zeros(t.size)
        if instrc=="leftprep":
            idx_sel = (dt["context"].values=="prepare") & (dt["required"].values=="left")
        elif instrc=="leftdefer":
            idx_sel = (dt["context"].values=="defer") & (dt["required"].values=="left")
        elif instrc=="rightprep":
            idx_sel = (dt["context"].values=="prepare") & (dt["required"].values=="right")
        elif instrc=="rightdefer":
            idx_sel = (dt["context"].values=="defer") & (dt["required"].values=="right")
        x = dt.loc[sessel & corr & idx_sel]
        t0_ctx = (x["t0"].values - x["icue"].values)/fs
        is_first = True
        for t0,d,a in zip(t0_ctx,x["d"].values, x["a"].values):
            if is_first:
                is_first = False
                continue
            v = v + vmj(t0, d, a, t)
            if a>=0:
                vl = vl + vmj(t0, d, a, t)
            else:
                vr = vr + vmj(t0, d, a, t)
        vel.loc[i] = [sess,v,vl,vr];
    return vel

def plot_vel_LR(vel,t):
    # get average
    vl_all = np.vstack(vel["vl"].values)
    vl_m = vl_all.mean(axis=0)
    vl_ste = sem(vl_all,axis=0)
    vr_all = np.vstack(vel["vr"].values)
    vr_m = vr_all.mean(axis=0)
    vr_ste = sem(vr_all,axis=0)
    # Plot results
    fig, ax = plt.subplots()
    plt.style.use('default')
    ax.plot(t,vl_m, color="#1f77b4", label="left SM")
    ax.fill_between(t, vl_m - vl_ste, vl_m + vl_ste, color="#1f77b4", alpha=0.5)
    ax.plot(t,vr_m, color="#ff7f0e", label="right SM")
    ax.fill_between(t, vr_m - vr_ste, vr_m + vr_ste, color="#ff7f0e", alpha=0.5)
    ax.plot(t,abs(vr_m), color="#ff7f0e", linestyle="--", label="right SM abs")
    ax.fill_between(t, abs(vr_m) - vr_ste, abs(vr_m) + vr_ste, color="#ff7f0e", alpha=0.5)
    ax.legend(loc="upper right")
    ax.axvline(x=0, color='k', linestyle='--')  # Add a vertical line at x=0
    ax.axhline(y=0, color='k', linestyle='--')  # Add a vertical line at x=10
    ax.set_xlabel("Time from context cue (s)")
    ax.set_ylabel("Velocity (?/s)")
    ax.set_title("Submovement by side across all sessions")
    ax.grid(False)
    return fig,ax

def plot_absvel_LR(vel,t):
    # get average
    vl_all = np.vstack(vel["vl"].values)
    vl_m = vl_all.mean(axis=0)
    vl_ste = sem(vl_all,axis=0)
    vr_all = np.vstack(vel["vr"].values)
    vr_m = vr_all.mean(axis=0)
    vr_ste = sem(vr_all,axis=0)
    # Plot results
    fig, ax = plt.subplots()
    plt.style.use('default')
    ax.plot(t,vl_m, color="#1f77b4", label="Left SM")
    ax.fill_between(t, vl_m - vl_ste, vl_m + vl_ste, color="#1f77b4", alpha=0.5)
    ax.plot(t,abs(vr_m), color="#ff7f0e", label="Right SM")
    ax.fill_between(t, abs(vr_m) - vr_ste, abs(vr_m) + vr_ste, color="#ff7f0e", alpha=0.5)
    ax.legend(loc="upper right")
    ax.axvline(x=0, color='k', linestyle='--')  # Add a vertical line at x=0
    ax.axhline(y=0, color='k')  # Add a vertical line at x=10
    ax.set_xlabel("Time from context cue (s)")
    ax.set_ylabel("Velocity (?/s)")
    ax.set_title("Submovement by side across all sessions")
    ax.grid(False)
    return fig,ax


"""Write the source-data tables of Fig. S1 (submovement velocity traces, side indices and
LSM/RSM metrics per session).

The velocity traces of panels b and f are read from the pickled matplotlib figures of
submov_LR_bytime.ipynb (analysis_bhv/240725_submov_LR/pkl/); the canvas/figure-manager restore step
of the newer pickle format is bypassed and the plotted Line2D (mean) and PolyCollection (SEM band)
data are read from the Axes.
"""
import os, numpy as np, pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.backend_bases as bb
bb.__getattr__ = lambda name: (lambda *a, **kw: None)
import matplotlib.figure as mf
def _safe_setstate(self, state):
    self.__dict__.update(state)
mf.Figure.__setstate__ = _safe_setstate
import matplotlib.lines as mlines
import matplotlib.collections as mcoll

PKLDIR = os.path.expanduser(
    "~/nas/neon/mousedecision/analysis_bhv/240725_submov_LR/pkl"
)
OUTDIR = "source_data"
os.makedirs(OUTDIR, exist_ok=True)

ctx_files = {"d": "sm_by_side_defer", "Lp": "sm_by_side_prepleft", "Rp": "sm_by_side_prepright"}
ins_files = {
    "Lp": "sm_by_side_instrc_leftprep",
    "Ld": "sm_by_side_instrc_leftdefer",
    "Rp": "sm_by_side_instrc_rightprep",
    "Rd": "sm_by_side_instrc_rightdefer",
}


def extract_mean_sem(fig):
    """Pull the (x, mean, sem) for the two Line2D + PolyCollection pairs
    ('Left SM' / 'Right SM') off the figure's single Axes, in plotted order."""
    axs_dict = fig.__dict__["_axstack"].__dict__["_axes"]
    ax = list(axs_dict.keys())[0]
    children = ax.__dict__["_children"]
    lines = [
        c for c in children
        if isinstance(c, mlines.Line2D) and c.__dict__.get("_label") in ("Left SM", "Right SM")
    ]
    polys = [c for c in children if isinstance(c, mcoll.PolyCollection)]
    out = {}
    for ln, poly in zip(lines, polys):
        label = ln.__dict__["_label"]
        x = np.asarray(ln.__dict__.get("_xorig", ln.__dict__.get("_x")))
        y = np.asarray(ln.__dict__.get("_yorig", ln.__dict__.get("_y")))
        v = poly.__dict__["_paths"][0].vertices[:-1]  # drop final CLOSEPOLY duplicate
        xr = np.round(v[:, 0], 6)
        band = pd.DataFrame({"x": xr, "y": v[:, 1]}).groupby("x")["y"].agg(["min", "max"])
        band = band.reindex(np.round(x, 6))
        lower, upper = band["min"].values, band["max"].values
        mean_from_band = (upper + lower) / 2.0
        assert np.allclose(mean_from_band, y, atol=1e-8), f"band/mean mismatch for {label}"
        sem = (upper - lower) / 2.0
        side = "LSM" if "Left" in label else "RSM"
        out[side] = (x, y, sem)
    return out


def build_table(files, fctr_name):
    rows = []
    for cnd, fname in files.items():
        fig = pd.read_pickle(os.path.join(PKLDIR, fname + ".pkl"))
        data = extract_mean_sem(fig)
        for side, (x, y, sem) in data.items():
            for xi, yi, semi in zip(x, y, sem):
                rows.append(
                    {
                        fctr_name: cnd,
                        "side": side,
                        "time_s": round(float(xi), 4),
                        "velocity_mean_cm_s": round(float(yi), 6),
                        "velocity_sem_cm_s": round(float(semi), 6),
                    }
                )
    return pd.DataFrame(rows)


df_ctx = build_table(ctx_files, "context")
df_ctx.to_csv(os.path.join(OUTDIR, "FigS1b_submovement_velocity_context.csv"), index=False)
print("context:", df_ctx.shape, sorted(df_ctx["context"].unique()))

df_ins = build_table(ins_files, "instruction")
df_ins.to_csv(os.path.join(OUTDIR, "FigS1f_submovement_velocity_instruction.csv"), index=False)
print("instruction:", df_ins.shape, sorted(df_ins["instruction"].unique()))

"""Extract the per-session raincloud scatter points plotted in Fig. S1
panels c, d, e (context-epoch side-index violins), h, i (instruction-epoch
side-index violins) and j, k, l (context-epoch raw LSM/RSM count, peak
velocity and duration violins).

submov_context_xuanyu.ipynb (final behaviour notebook) stores only the
rendered matplotlib Figure for each metric, pickled via plotutils.core.savefig
(save_pickle=True). Those figures were pickled with an older matplotlib
against an environment now running a different version, so loading requires
the same canvas/figure-manager bypass used for the Fig. S1 b/f panels, plus a
stand-in for the now-missing matplotlib.layout_engine module. Once loaded we
read the exact per-session values straight off each raincloud PathCollection
(scatter) -- one collection per condition, left-to-right in plotted order.
Some figures (vpeak/duration SI panels) also carry a small 3- or 4-point
PathCollection marking the per-condition median (ax.scatter(xticks,
data.median())); we drop it by its low point count / wide x-spread relative
to the per-session clouds before taking the per-condition scatters.
"""
import os, sys, types
import numpy as np, pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.backend_bases as bb
bb.__getattr__ = lambda name: (lambda *a, **kw: None)
import matplotlib.figure as mf
def _safe_setstate(self, state):
    self.__dict__.update(state)
mf.Figure.__setstate__ = _safe_setstate

class _Dummy:
    def __init__(self, *a, **kw):
        pass
    def __setstate__(self, state):
        try:
            self.__dict__.update(state)
        except Exception:
            pass

_fake_layout = types.ModuleType("matplotlib.layout_engine")
_fake_layout.__getattr__ = lambda name: _Dummy
sys.modules["matplotlib.layout_engine"] = _fake_layout

import matplotlib.collections as mcoll

PKLDIR = os.path.expanduser(
    "~/nas/neon/mousedecision/analysis_bhv/240619_submov_danielfit2_polished/pkl"
)
OUTDIR = "source_data"
os.makedirs(OUTDIR, exist_ok=True)

CTX_CONDS = ["Lp", "d", "Rp"]
INS_CONDS = ["Lp", "Ld", "Rp", "Rd"]


def extract_session_points(fname, conds):
    """Load the pickled raincloud Figure and return a tidy frame of
    (condition, session_idx, value) -- one row per plotted scatter point,
    in the figure's own left-to-right condition order."""
    fig = pd.read_pickle(os.path.join(PKLDIR, fname + ".pkl"))
    axs_dict = fig.__dict__["_axstack"].__dict__["_axes"]
    ax = list(axs_dict.keys())[0]
    children = ax.__dict__["_children"]
    all_scatters = [c for c in children if isinstance(c, mcoll.PathCollection)]
    # keep only the tight per-condition session clouds: each jittered around
    # a single x position, so x-std is small; drop any wide-spanning
    # median-marker collection (one point per condition, x at the tick
    # positions 0..len(conds)-1).
    scatters = []
    for s in all_scatters:
        off = np.asarray(s.__dict__["_offsets"])
        if off[:, 0].std() < 0.3:
            scatters.append(s)
    assert len(scatters) == len(conds), f"{fname}: expected {len(conds)} session-cloud scatters, got {len(scatters)} (of {len(all_scatters)} total)"
    order = np.argsort([np.asarray(s.__dict__["_offsets"])[:, 0].mean() for s in scatters])
    rows = []
    for rank, idx in enumerate(order):
        y = np.asarray(scatters[idx].__dict__["_offsets"])[:, 1]
        for session_idx, val in enumerate(y):
            rows.append({"condition": conds[rank], "session_idx": session_idx, "value": round(float(val), 6)})
    return pd.DataFrame(rows)


# --- panels c, d, e: context-epoch side-index (SI) violins ---
panel_cde = {
    "FigS1c_submovement_SI_count_context.csv": ("ctx(0,600)_SIcount_correct_all_rec", CTX_CONDS),
    "FigS1d_submovement_SI_peakvelocity_context.csv": ("ctx(0,600)_SI_vpeak_correct_all_rec", CTX_CONDS),
    "FigS1e_submovement_SI_duration_context.csv": ("ctx(0,600)_SI_duration_correct_all_rec", CTX_CONDS),
}
for outname, (fname, conds) in panel_cde.items():
    df = extract_session_points(fname, conds)
    df.to_csv(os.path.join(OUTDIR, outname), index=False)
    print(outname, df.shape, df.groupby("condition")["session_idx"].count().to_dict())

# --- panels h, i: instruction-epoch side-index (SI) violins ---
panel_hi = {
    "FigS1h_submovement_SI_peakvelocity_instruction.csv": ("instothrx_SI_vpeak_correct_all_rec", INS_CONDS),
    "FigS1i_submovement_SI_duration_instruction.csv": ("instothrx_SI_duration_correct_all_rec", INS_CONDS),
}
for outname, (fname, conds) in panel_hi.items():
    df = extract_session_points(fname, conds)
    df.to_csv(os.path.join(OUTDIR, outname), index=False)
    print(outname, df.shape, df.groupby("condition")["session_idx"].count().to_dict())

# --- panels j, k, l: context-epoch raw LSM/RSM count, peak velocity, duration ---
panel_jkl = {
    "FigS1j_submovement_count_context.csv": {
        "LSM": "ctx(0,600)_countleft_correct_all_rec",
        "RSM": "ctx(0,600)_countright_correct_all_rec",
    },
    "FigS1k_submovement_peakvelocity_context.csv": {
        "LSM": "ctx(0,600)_vpeakleft_correct_all_rec",
        "RSM": "ctx(0,600)_vpeakright_correct_all_rec",
    },
    "FigS1l_submovement_duration_context.csv": {
        "LSM": "ctx(0,600)_durationleft_correct_all_rec",
        "RSM": "ctx(0,600)_durationright_correct_all_rec",
    },
}
for outname, sides in panel_jkl.items():
    parts = []
    for side, fname in sides.items():
        d = extract_session_points(fname, CTX_CONDS)
        d["side"] = side
        parts.append(d)
    df = pd.concat(parts, ignore_index=True)[["side", "condition", "session_idx", "value"]]
    df.to_csv(os.path.join(OUTDIR, outname), index=False)
    print(outname, df.shape, df.groupby(["side", "condition"])["session_idx"].count().to_dict())

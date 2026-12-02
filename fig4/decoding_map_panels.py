"""Fig. 4 panels e/i/m/q/u/y (within-epoch cross-temporal decoding accuracy)
and f/j/n/r/v/z (cross-epoch decoding, cropped to -100..200 ms).

Reads the stored mean accuracy maps (`maps_top25_{region}_{SC}.npz`, produced
by `decoding_maps_top25.py` -- a linear-SVM, left-vs-right decoder trained and
tested on binned spike counts of the 25 dominant units of each SC, 100
pseudo-trial resamples; not re-run here). Each stored `mean_map` is a 72 x 72
train-time x test-time accuracy matrix (3 alignments x 24 time bins each:
context cue, instruction, threshold-crossing; -575 to 575 ms in 50-ms steps).

- e/i/m/q/u/y: within-epoch blocks, i.e. `mean_map[i*24:(i+1)*24, i*24:(i+1)*24]`
  for i = 0 (context, trained and tested within the context-cue alignment) and
  i = 1 (instruction, trained and tested within the instruction alignment).
- f/j/n/r/v/z: the cross-epoch block (trained at context cue, tested at
  instruction, `mean_map[0:24, 24:48]`), cropped to the 6 x 6 sub-block
  spanning -100 to 200 ms on both axes (bins 10:16).
"""
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

NT = 24  # time bins per alignment


def within_epoch_blocks(npz):
    """-> {"context": (time_coords, 24x24 matrix), "instruction": (time_coords, 24x24 matrix)}"""
    time_coords = npz["time_coords"]
    mean_map = npz["mean_map"]
    return {
        "context": (time_coords, mean_map[0:NT, 0:NT]),
        "instruction": (time_coords, mean_map[NT:2 * NT, NT:2 * NT]),
    }


def cross_epoch_crop(npz):
    """Cross-epoch block (trained at context cue x tested at instruction),
    cropped to the original -100..200 ms window (bins 10:16 of the 24-bin
    alignment = time_coords[10:16])."""
    time_coords = npz["time_coords"]
    mean_map = npz["mean_map"]
    block = mean_map[0:NT, NT:2 * NT]
    crop = block[10:16, 10:16]
    return time_coords[10:16], crop


def map_panel(ax, time_coords, matrix, epoch_label):
    """Panels e/i/m/q/u/y: one within-epoch cross-temporal accuracy map."""
    im = ax.pcolormesh(time_coords, time_coords, matrix, shading="auto", vmin=0.5, vmax=0.8, rasterized=True, cmap="viridis")
    ax.axvline(0, ls="--", color="white", alpha=0.6)
    ax.axhline(0, ls="--", color="white", alpha=0.6)
    ax.axline((0, 0), slope=1, color="white", alpha=0.5, ls=":")
    ax.set_xlim([-500, 500]); ax.set_ylim([-500, 500])
    ax.set_xticks([-400, 0, 400]); ax.set_yticks(np.arange(-400, 500, 200))
    ax.set_xlabel(f"tested at {epoch_label}"); ax.set_ylabel(f"trained at {epoch_label}")
    ax.tick_params(axis="both", direction="out", length=4, width=1, colors="k")
    sns.despine(ax=ax)
    return im


def crossepoch_crop_panel(ax, time_coords, crop, region, sc):
    """Panels f/j/n/r/v/z: cross-epoch accuracy, cropped to -100..200 ms."""
    edges = np.arange(-100, 201, 50.0)
    im = ax.pcolormesh(edges, edges, crop, vmin=0.5, vmax=0.8, rasterized=True, cmap="viridis")
    ax.axvline(0, ls="--", color="white", alpha=0.6)
    ax.axhline(0, ls="--", color="white", alpha=0.6)
    ax.axline((0, 0), slope=1, color="white", alpha=0.5, ls=":")
    ax.set_xlim(-100, 200); ax.set_ylim(-100, 200)
    ax.set_xticks([-100, 0, 100, 200]); ax.set_yticks([-100, 0, 100, 200])
    ax.set_aspect("equal")
    ax.set_xlabel("tested at instrc (ms)"); ax.set_ylabel("trained at ctxcue (ms)")
    ax.set_title(f"{region} {sc}", fontsize=11)
    ax.tick_params(axis="both", direction="out", length=4, width=1, colors="k")
    sns.despine(ax=ax)
    return im

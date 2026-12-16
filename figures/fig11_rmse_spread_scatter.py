"""Figure 11: RMSE of the DEnKF analysis against the ensemble spread.

RMSE in bins of spread, per wave variable.

Each point is the mean RMSE of one spread bin; error bars are the standard
deviation of the RMSE within the bin. The dashed line is RMSE = spread.
"""

import colorcet as cc
import matplotlib.pyplot as plt
import numpy as np
import xarray as xr

from denkf_paper2.paths import OUTPUT_DIR, RMSE_SPREAD_DIR
from denkf_paper2.plotting.style import use_journal_style

# Variable: (panel title, units, initial bin width in the variable's units)
VARIABLES = {
    "Hsig": ("$H_{m0}$", "m", 0.1),
    "Tm_10": ("$T_{m-1,0}$", "s", 0.1),
    "Tm02": ("$T_{m02}$", "s", 0.1),
    "Hswell": ("$H_{swell}$", "m", 0.1),
    "Dir": (r"$\theta_{0}$", "°", 5.0),
    "TPsmoo": ("$T_p$", "s", 0.4),
}
MIN_SAMPLES_PER_BIN = 30
MAX_TICKS = 4


def adaptive_bins(spread, rmse, bin_width, min_samples):
    """Average the RMSE in bins of spread that hold enough values.

    Each bin is widened in steps of `bin_width` until it holds at least
    `min_samples` values; the last bin may hold fewer.

    Parameters
    ----------
    spread, rmse : numpy.ndarray
        Ensemble spread and RMSE at the same times and stations.
    bin_width : float
        Step of the bin edges, in the unit of the spread.
    min_samples : int
        Fewest values per bin.

    Returns
    -------
    means, stds, centres : numpy.ndarray
        Mean and standard deviation of the RMSE and mean spread per bin.
    """
    order = np.argsort(spread)
    spread, rmse = spread[order], rmse[order]
    means, stds, centres = [], [], []
    i = 0
    while i < len(spread):
        start = i
        edge = np.ceil(spread[i] / bin_width) * bin_width
        while i < len(spread) and i + 1 - start < min_samples:
            i += 1
            if i < len(spread) and spread[i] > edge + bin_width:
                edge += bin_width
        while i < len(spread) and spread[i] <= edge:
            i += 1
        means.append(np.mean(rmse[start:i]))
        stds.append(np.std(rmse[start:i]))
        centres.append(np.mean(spread[start:i]))
    return np.array(means), np.array(stds), np.array(centres)


use_journal_style(font_pt=8, draw_width_in=8)
fig, axes = plt.subplots(2, 3, figsize=(8, 5))
colour = cc.cm.glasbey_dark.colors[44]

for ax, label, (variable, (title, units, bin_width)) in zip(
    axes.flat, "abcdef", VARIABLES.items(), strict=True
):
    ds = xr.load_dataset(RMSE_SPREAD_DIR / f"{variable}.nc")
    spread = ds["spread"].sel(time_spread=ds["time_rmse"].values, method="nearest")
    valid = np.isfinite(ds["rmse"].values) & np.isfinite(spread.values)
    means, stds, centres = adaptive_bins(
        spread.values[valid], ds["rmse"].values[valid], bin_width, MIN_SAMPLES_PER_BIN
    )

    # Axis margins of 10 degrees for the mean direction, 0.2 (m or s) otherwise
    margin = 10 if variable == "Dir" else 0.2
    limit = (means + stds).max() + margin
    ax.text(-0.2, 1.05, f"({label})", transform=ax.transAxes, va="bottom", ha="right")
    ax.plot(
        [0, max(centres.max() + margin, limit)],
        [0, max(centres.max() + margin, limit)],
        "k--",
        alpha=0.5,
        linewidth=1,
        zorder=0,
    )
    ax.errorbar(
        centres,
        means,
        yerr=stds,
        fmt="o",
        color=colour,
        ecolor=colour,
        capsize=2,
        capthick=2,
        markersize=4,
        alpha=1,
        linewidth=0.5,
    )
    ax.set_xlim(0, limit)
    ax.set_ylim(0, limit)
    ax.xaxis.set_major_locator(
        plt.MaxNLocator(nbins=MAX_TICKS, integer=variable == "Dir")
    )
    ax.yaxis.set_major_locator(
        plt.MaxNLocator(nbins=MAX_TICKS, integer=variable == "Dir")
    )
    ax.set_xlabel(f"Ensemble $\\sigma$ [{units}]")
    ax.set_ylabel(f"RMSE [{units}]")
    ax.set_title(title)
    ax.grid(True, alpha=0.3, linewidth=0.5)
    ax.text(
        0.05,
        0.95,
        f"# stations = {ds.attrs['station_count']}",
        transform=ax.transAxes,
        verticalalignment="top",
    )

plt.tight_layout()
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
fig.savefig(OUTPUT_DIR / "fig11_rmse_spread_scatter.pdf", dpi=300, bbox_inches="tight")

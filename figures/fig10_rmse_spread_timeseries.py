"""Figure 10: RMSE of the DEnKF analysis and ensemble spread over time.

RMSE of the analysis over the 16 stations of `STATIONS` and ensemble spread
over all output points, per output time, for Hm0 and Hswell.

Notes
-----
The spread is averaged over all output points, the altimeter-track points
included (``preprocessing/ensemble_statistics.py``), not only over the
stations of the RMSE.
"""

import colorcet as cc
import matplotlib.dates as mdates
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr

from denkf_paper2.observations import read_buoy_observations
from denkf_paper2.paths import ENSEMBLE_SPREAD_FILE, OUTPUT_DIR
from denkf_paper2.plotting.style import COLORS, use_journal_style
from denkf_paper2.plotting.timeseries import read_runs, rmse, station_index

PANELS = {"Hsig": "$H_{m0}$ [m]", "Hswell": "$H_{swell}$ [m]"}
# Largest time difference between output and observation
TOLERANCE = np.timedelta64(30, "m")
END_TRIM = 24  # output times left out at the end of the experiment
# Window of figures 12 and 13: start, end, y_min, y_max
BOX = (pd.Timestamp("2022-02-15"), pd.Timestamp("2022-02-20"), 0.01, 1.4)
SPREAD_COLOR = cc.cm.glasbey_dark.colors[31]
# Stations of the RMSE, in the order of the sum.
STATIONS = [
    "J61",
    "EurogeulDWE",
    "A122",
    "IJmuidenMunitiestort2",
    "K13a3",
    "IJmuidenMunitiestort",
    "K13a",
    "EurogeulE13",
    "L91",
    "Q11",
    "A121",
    "Europlatform3",
    "F3platform",
    "Europlatform2",
    "Q1",
    "K141",
]


def rmse_over_stations(analysis: xr.Dataset, quantity: str) -> pd.Series:
    """Compute the RMSE of the analysis over `STATIONS` at each output time.

    Parameters
    ----------
    analysis : xarray.Dataset
        Point output of the DEnKF analysis (ens0).
    quantity : {"Hsig", "Hswell"}
        SWAN quantity.

    Returns
    -------
    pandas.Series
        RMSE (m) indexed by output time; times without any observation are
        left out.

    Notes
    -----
    At each station the observation closest in time is used, within
    `TOLERANCE`; at equal distance the earlier one.
    """
    times = analysis.Time.values
    columns = []
    observations = read_buoy_observations(quantity)
    for station in STATIONS:
        observed = observations[station]
        obs_times, obs_values = (
            observed["time"].to_numpy(),
            observed["y_obs"].to_numpy(),
        )
        distance = np.abs(obs_times[None, :] - times[:, None])
        closest = distance.argmin(axis=1)
        value = np.where(
            distance[np.arange(len(times)), closest] <= TOLERANCE,
            obs_values[closest],
            np.nan,
        )
        columns.append(
            (value, analysis[quantity].isel(Station=station_index(station)).values)
        )
    values = {}
    for t in range(len(times)):
        pairs = [
            (obs[t], model[t])
            for obs, model in columns
            if not (np.isnan(obs[t]) or np.isnan(model[t]))
        ]
        if pairs:
            obs, model = np.array(pairs).T
            values[times[t]] = rmse(obs, model, quantity)
    return pd.Series(values)


use_journal_style(font_pt=8, draw_width_in=10, legend_scale=0.75)
analysis = read_runs()["y_enkf"].isel(Time=slice(None, -END_TRIM))
spread = xr.load_dataset(ENSEMBLE_SPREAD_FILE)

fig, axes = plt.subplots(len(PANELS), 1, figsize=(10, 2.5 * len(PANELS)), sharex=True)
for ax, label, (quantity, ylabel) in zip(axes, "ab", PANELS.items(), strict=True):
    station_rmse = rmse_over_stations(analysis, quantity)
    times = xr.DataArray(station_rmse.index.values, dims="Time")
    ax.text(-0.05, 0.9, f"({label})", transform=ax.transAxes, va="bottom", ha="right")
    ax.plot(
        times,
        station_rmse.values,
        color=COLORS["red"],
        linewidth=1.5,
        label="RMSE",
        alpha=0.7,
        zorder=3,
    )
    ax.plot(
        times,
        spread[quantity].sel(Time=times, method="nearest").values,
        color=SPREAD_COLOR,
        linewidth=1.5,
        label="Ensemble $\\sigma$",
        zorder=5,
    )
    start, end, y_min, y_max = BOX
    ax.add_patch(
        mpatches.FancyBboxPatch(
            (mdates.date2num(start), y_min),
            mdates.date2num(end) - mdates.date2num(start),
            y_max - y_min,
            boxstyle="square,pad=0",
            linewidth=1.5,
            edgecolor="black",
            facecolor="none",
            zorder=10,
        )
    )
    ax.set_ylabel(ylabel)
    ax.set_xlim([times.min(), times.max()])
    ax.set_ylim(0, 2)
    ax.grid(True, color="lightgrey", linewidth=0.5)
    ax.legend(loc="upper right")
axes[-1].xaxis.set_major_locator(mdates.DayLocator(interval=7))
axes[-1].xaxis.set_minor_locator(mdates.HourLocator(interval=12))
axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d"))
plt.setp(axes[-1].get_xticklabels(), rotation=45, ha="right")
fig.tight_layout()

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
fig.savefig(
    OUTPUT_DIR / "fig10_rmse_spread_timeseries.pdf", dpi=300, bbox_inches="tight"
)

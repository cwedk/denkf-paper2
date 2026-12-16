"""Swell and wave height at two stations during the storm of 15-20 February 2022.

Figures 12 and 13: the DEnKF members, analysis and background, the coarse
SWAN free run, SWAN-DCSM and the observations, with an enlarged window
around the largest swell errors.
"""

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd
import xarray as xr
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.ticker import MaxNLocator

from denkf_paper2.observations import (
    as_published,
    read_buoy_observations,
    read_swan_dcsm,
)
from denkf_paper2.paths import ASSIMILATED_ALTIMETRY_FILE, OUTPUT_DIR
from denkf_paper2.plotting.style import COLORS, use_journal_style
from denkf_paper2.plotting.timeseries import (
    ENSEMBLE_SIZE,
    read_ensemble,
    read_point_runs,
)

START, END = pd.Timestamp("2022-02-15"), pd.Timestamp("2022-02-20")
PANELS = {"Hswell": "$H_{swell}$ [m]", "Hsig": "$H_{m0}$ [m]"}
LARGEST_ERROR = (
    pd.Timestamp("2022-02-17 06:00"),
    pd.Timestamp("2022-02-17 07:00"),
)  # largest Hswell RMSE
SECOND_ERROR = (pd.Timestamp("2022-02-18 15:00"), pd.Timestamp("2022-02-18 16:00"))
SNAPSHOT = pd.Timestamp("2022-02-17 07:00")  # time of the maps of figure 14
ZOOM = pd.Timedelta(hours=3)  # half width of the enlarged windows
LINES = [
    ("y_enkf", COLORS["blue"], "DEnKF (Analysis)", 10),
    ("y_enkf_fc", COLORS["orange"], "DEnKF (Background)", 8),
    ("y_mod", COLORS["green"], "SWAN coarse", 7),
]


def merge_window(
    station: str, quantity: str, runs: dict, with_dcsm: bool
) -> pd.DataFrame:
    """Merge runs, observations and SWAN-DCSM on their common times.

    Parameters
    ----------
    station : str
        Station name as in ``locations.txt``.
    quantity : {"Hswell", "Hsig"}
        SWAN quantity.
    runs : dict of str to xarray.Dataset
        Runs at the station, from
        `denkf_paper2.plotting.timeseries.read_point_runs`.
    with_dcsm : bool
        Whether to merge SWAN-DCSM, where the station has it.

    Returns
    -------
    pandas.DataFrame
        Columns ``time``, one per run, ``y_obs`` and, with SWAN-DCSM,
        ``y_benchmark``, from `START` to `END`, sorted by time.

    Notes
    -----
    As in the published figures, times without an observation (and, with
    SWAN-DCSM, without SWAN-DCSM) are left out.
    """
    merged = None
    for column, ds in runs.items():
        series = pd.DataFrame(
            {"time": pd.to_datetime(ds.Time.values), column: ds[quantity].values}
        )
        merged = series if merged is None else merged.merge(series, on="time")
    observed = read_buoy_observations(quantity)[station]
    observed = as_published(observed[observed["time"].between(START, END)])
    merged = merged.merge(observed[["time", "y_obs"]], on="time")
    dcsm = read_swan_dcsm(station, quantity) if with_dcsm else None
    if dcsm is not None and not dcsm.empty:
        merged = merged.merge(dcsm.rename(columns={"y_dcsm": "y_benchmark"}), on="time")
    merged = merged.sort_values("time")
    return merged[merged["time"].between(START, END)].copy()


def draw_members(ax, ensemble: xr.Dataset, quantity: str) -> None:
    """Draw one line per member, without the last output time."""
    for member in ensemble["member"].values:  # the last output time is left out
        ax.plot(
            ensemble.Time[:-1],
            ensemble[quantity].sel(member=member).values[:-1],
            color=COLORS["gray"],
            alpha=0.9,
        )


def draw_zoom(
    ax,
    merged: pd.DataFrame,
    ensemble: xr.Dataset,
    quantity: str,
    center,
    position,
    shaded,
) -> None:
    """Draw an enlarged window of the panel.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Panel to enlarge.
    merged : pandas.DataFrame
        Output of `merge_window`.
    ensemble : xarray.Dataset
        Members at the station.
    quantity : str
        SWAN quantity.
    center : pandas.Timestamp
        Centre of the window, which spans +-`ZOOM`.
    position : list of float
        (x, y, width, height) of the window in axes fractions of `ax`.
    shaded : tuple of pandas.Timestamp
        (start, end) of the period shaded in the window.
    """
    x1, x2 = center - ZOOM, center + ZOOM
    inset = ax.inset_axes(position, xlim=(x1, x2), ylim=(0, 7))
    draw_members(inset, ensemble, quantity)
    for column, color, _, zorder in LINES:
        within = merged["time"].between(x1, x2) & merged[column].notna()
        inset.plot(
            merged.loc[within, "time"],
            merged.loc[within, column],
            color=color,
            zorder=zorder,
            linewidth=1,
        )
    within = merged["time"].between(x1, x2) & merged["y_obs"].notna()
    inset.scatter(
        merged.loc[within, "time"],
        merged.loc[within, "y_obs"],
        color="k",
        marker="x",
        zorder=11,
        s=6,
        linewidth=0.5,
    )
    if "y_benchmark" in merged:
        within = merged["time"].between(x1, x2) & merged["y_benchmark"].notna()
        inset.plot(
            merged.loc[within, "time"],
            merged.loc[within, "y_benchmark"],
            color=COLORS["red"],
            linewidth=1,
            linestyle="--",
        )
    inset.axvspan(*shaded, alpha=0.6, color=COLORS["red"])
    inset.tick_params(labelsize=6, labelbottom=False)
    inset.set_xlim(x1, x2)
    inset.yaxis.set_major_locator(MaxNLocator(integer=True, nbins=7))
    ax.indicate_inset_zoom(inset, edgecolor="black", linewidth=1.0)


def storm_figure(
    stations: list[str], second_window: bool, filename: str, without_dcsm: tuple = ()
) -> None:
    """Draw Hswell (left) and Hm0 (right) at two stations (rows) and save the figure.

    Parameters
    ----------
    stations : list of str
        The two stations, top row first.
    second_window : bool
        Whether the Hswell panels get a second enlarged window, around
        `SECOND_ERROR`, besides the one around `LARGEST_ERROR`.
    filename : str
        File name in `denkf_paper2.paths.OUTPUT_DIR`.
    without_dcsm : tuple of str, optional
        Stations where SWAN-DCSM is not drawn.
    """
    use_journal_style(font_pt=8, draw_width_in=10, legend_scale=0.75)
    with xr.open_dataset(ASSIMILATED_ALTIMETRY_FILE) as ds:
        # Note: as Timestamps, which matplotlib converts to its date numbers
        # slightly differently than numpy datetime64 (last bit)
        satellite_times = sorted(pd.to_datetime(ds["time"].values))
    fig, axes = plt.subplots(
        2, 2, figsize=(10, 4), constrained_layout=True, sharex=True
    )
    handles, benchmark = [], None
    for i, station in enumerate(stations):
        runs = read_point_runs(station)
        ensemble = read_ensemble(station)
        for j, (quantity, label) in enumerate(PANELS.items()):
            ax = axes[i, j]
            ax.text(
                -0.05,
                1.05,
                f"({'abcd'[2 * i + j]})",
                transform=ax.transAxes,
                va="bottom",
                ha="right",
            )
            merged = merge_window(
                station, quantity, runs, with_dcsm=station not in without_dcsm
            )
            ax.axvspan(*LARGEST_ERROR, alpha=0.6, color=COLORS["red"])
            if second_window:
                ax.axvspan(*SECOND_ERROR, alpha=0.6, color=COLORS["red"])
            for time in satellite_times:
                if START <= time <= END:
                    ax.axvline(
                        time,
                        color="gray",
                        linestyle="--",
                        linewidth=0.5,
                        alpha=0.7,
                        zorder=1,
                    )
            draw_members(ax, ensemble, quantity)
            for column, color, name, zorder in LINES:
                valid = merged[column].notna()
                (line,) = ax.plot(
                    merged.loc[valid, "time"],
                    merged.loc[valid, column],
                    label=name,
                    color=color,
                    zorder=zorder,
                    linewidth=1,
                )
                if i == j == 0:
                    handles.append(line)
            valid = merged["y_obs"].notna()
            observed = ax.scatter(
                merged.loc[valid, "time"],
                merged.loc[valid, "y_obs"],
                color="k",
                marker="x",
                label="Observed",
                zorder=11,
                s=6,
                linewidth=0.5,
            )
            if i == j == 0:
                handles.append(observed)
            if "y_benchmark" in merged:
                valid = merged["y_benchmark"].notna()
                (line,) = ax.plot(
                    merged.loc[valid, "time"],
                    merged.loc[valid, "y_benchmark"],
                    label="SWAN DCSM",
                    color=COLORS["red"],
                    linewidth=1,
                    linestyle="--",
                )
                benchmark = benchmark or line
            if j == 0:
                draw_zoom(
                    ax,
                    merged,
                    ensemble,
                    quantity,
                    SNAPSHOT,
                    [0.3, 0.42, 0.1, 0.5],
                    LARGEST_ERROR,
                )
                if second_window:
                    draw_zoom(
                        ax,
                        merged,
                        ensemble,
                        quantity,
                        pd.Timestamp("2022-02-18 15:30"),
                        [0.55, 0.42, 0.1, 0.5],
                        SECOND_ERROR,
                    )
            marker = ax.scatter(
                SNAPSHOT,
                0.3,
                marker="^",
                s=40,
                color=COLORS["purple"],
                zorder=12,
                clip_on=False,
            )
            if i == j == 0:
                snapshot = marker
            ax.set_xlim([merged["time"].min(), merged["time"].max()])
            ax.set_ylim(0, 8)
            ax.set_ylabel(label)
            ax.grid(True, color="lightgrey", linewidth=0.5)
            if i == 0:
                ax.set_title(label.split(" [")[0])
            if j == 0:
                ax.text(
                    -0.15,
                    0.5,
                    station,
                    transform=ax.transAxes,
                    rotation=90,
                    va="center",
                    ha="center",
                )

    handles = [
        Line2D(
            [0],
            [0],
            color=COLORS["gray"],
            lw=1,
            label=f"Ensemble size ({ENSEMBLE_SIZE})",
            alpha=0.9,
        )
    ] + handles
    handles += [
        Rectangle(
            (0, 0),
            1,
            1,
            facecolor=COLORS["red"],
            alpha=0.6,
            label="Peak $H_{swell}$ RMSE",
        )
    ]
    if benchmark is not None:
        handles.append(benchmark)
    handles += [
        snapshot,
        Line2D(
            [],
            [],
            color="gray",
            linestyle="--",
            linewidth=0.5,
            label="Satellite Passover",
        ),
    ]
    labels = [h.get_label() for h in handles[:-2]] + [
        "Map Snapshot",
        "Satellite Passover",
    ]
    fig.legend(
        handles=handles,
        labels=labels,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.05),
        ncol=len(handles) // 2,
    )
    for ax in axes[-1]:
        ax.xaxis.set_major_locator(mdates.DayLocator(interval=1))
        ax.xaxis.set_minor_locator(mdates.HourLocator(interval=12))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d"))
        plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT_DIR / filename, dpi=300, bbox_inches="tight")

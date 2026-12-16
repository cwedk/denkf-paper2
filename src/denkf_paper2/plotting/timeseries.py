"""Time series at a station (figures 4 and 5) and the readers of the point output.

The panels show the analysis of the DEnKF members, the DEnKF analysis and
background (ens0), the coarse SWAN free run, SWAN-DCSM and the observations,
with the RMSE of each against the observations.
"""

from functools import cache

import matplotlib.dates as mdates
import numpy as np
import pandas as pd
import xarray as xr
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle

from denkf_paper2.io import add_wind, read_locations
from denkf_paper2.observations import SWAN_DCSM, read_swan_dcsm
from denkf_paper2.paths import DENKF_RUN, ENSEMBLE_STATIONS_FILE, FREE_RUN
from denkf_paper2.plotting.style import COLORS

ENSEMBLE_SIZE = 64
END_TRIM = 48  # rows left out at the end of the merged series (end of the experiment)
DIRECTIONS = ("Dir", "U_dir")


def rmse(observed, modelled, quantity: str) -> float:
    """Compute the root-mean-square difference, ignoring NaN.

    Parameters
    ----------
    observed, modelled : array_like
        Values at the same times.
    quantity : str
        SWAN quantity; for the directions in `DIRECTIONS` the smallest angle
        between the two directions is used.

    Returns
    -------
    float
        RMSE, in the unit of the values.
    """
    difference = np.asarray(observed) - np.asarray(modelled)
    if quantity in DIRECTIONS:
        difference = np.abs(difference)
        difference = np.minimum(difference, 360 - difference)
    return np.sqrt(np.nanmean(difference**2))


@cache
def read_runs() -> dict[str, xr.Dataset]:
    """Read the point output of the free run and of the DEnKF run (ens0).

    Returns
    -------
    dict of str to xarray.Dataset
        ``y_mod`` (free run), ``y_enkf`` (DEnKF analysis) and ``y_enkf_fc``
        (DEnKF background), on their common output times (UTC), without the
        first time step (not a model time), with wind speed and direction
        (see `denkf_paper2.io.add_wind`). Read once and shared between calls;
        do not modify.
    """
    runs = [
        xr.load_dataset(path).isel(
            Time=slice(1, None)
        )  # first time step: not a model time
        for path in (
            FREE_RUN / "ens0" / "northsea2d_points_fg_forecast.nc",
            DENKF_RUN / "ens0" / "northsea2d_points_fg_analysis.nc",
            DENKF_RUN / "ens0" / "northsea2d_points_fg_forecast.nc",
        )
    ]
    runs = [add_wind(ds) for ds in xr.align(*runs, join="inner")]
    return dict(zip(("y_mod", "y_enkf", "y_enkf_fc"), runs, strict=True))


def station_index(station: str) -> int:
    """Return the position of a station in the point output.

    Parameters
    ----------
    station : str
        Station name as in ``locations.txt``.

    Returns
    -------
    int
        Index along the ``Station`` dimension.
    """
    return (
        read_locations(DENKF_RUN / "swanModel" / "locations.txt")["name"]
        .tolist()
        .index(station)
    )


def read_point_runs(station: str) -> dict[str, xr.Dataset]:
    """Read the runs of `read_runs` at a station.

    Parameters
    ----------
    station : str
        Station name as in ``locations.txt``.

    Returns
    -------
    dict of str to xarray.Dataset
        As `read_runs`, at the station only.
    """
    point = station_index(station)
    return {column: ds.isel(Station=point) for column, ds in read_runs().items()}


def read_ensemble(station: str) -> xr.Dataset:
    """Read the analysis of the DEnKF members at a station.

    Parameters
    ----------
    station : str
        Station name as in ``locations.txt``.

    Returns
    -------
    xarray.Dataset
        Members 1-63 along ``member``, without the first time step, with
        wind speed and direction.
    """
    with xr.open_dataset(ENSEMBLE_STATIONS_FILE) as ds:
        ds = ds.isel(Station=ds["name"].values.tolist().index(station)).load()
    return add_wind(ds.isel(Time=slice(1, None)))


def merge_series(
    observed: pd.DataFrame, runs: dict, quantity: str, dcsm: pd.DataFrame | None
) -> pd.DataFrame:
    """Merge observations, runs and SWAN-DCSM on their common times.

    Parameters
    ----------
    observed : pandas.DataFrame
        Observations: columns ``time`` and ``y_obs``.
    runs : dict of str to xarray.Dataset
        Runs at the station, from `read_point_runs`.
    quantity : str
        SWAN quantity.
    dcsm : pandas.DataFrame or None
        SWAN-DCSM at the station, from
        `denkf_paper2.observations.read_swan_dcsm`.

    Returns
    -------
    pandas.DataFrame
        Columns ``time``, ``y_obs``, one per run and, with SWAN-DCSM,
        ``y_benchmark``; sorted by time.

    Notes
    -----
    Only times where SWAN-DCSM also has a value are kept for the
    quantities it provides.
    """
    merged = observed[["time", "y_obs"]]
    for column, ds in runs.items():
        merged = merged.merge(
            pd.DataFrame(
                {"time": pd.to_datetime(ds.Time.values), column: ds[quantity].values}
            ),
            on="time",
        )
    if dcsm is not None and not dcsm.empty:
        merged = merged.merge(dcsm.rename(columns={"y_dcsm": "y_benchmark"}), on="time")
    return merged.sort_values("time")


def rmse_texts(
    merged: pd.DataFrame,
    observed: pd.DataFrame,
    quantity: str,
    dcsm: pd.DataFrame | None,
) -> list[str]:
    """Format the RMSE of the free run, the DEnKF analysis and SWAN-DCSM.

    Parameters
    ----------
    merged : pandas.DataFrame
        Output of `merge_series`; the RMSE of the runs is computed over its
        rows without NaN, leaving out the last `END_TRIM`.
    observed : pandas.DataFrame
        Observations; the RMSE of SWAN-DCSM is computed over all their times
        where SWAN-DCSM has a value.
    quantity : str
        SWAN quantity.
    dcsm : pandas.DataFrame or None
        SWAN-DCSM at the station.

    Returns
    -------
    list of str
        One line per model, two decimals.
    """
    scored = merged.dropna(subset=["y_obs", "y_mod", "y_enkf"])[:-END_TRIM]
    texts = [
        f"RMSE (Model): {rmse(scored['y_obs'], scored['y_mod'], quantity):.2f}",
        "RMSE (DEnKF Analysis): "
        f"{rmse(scored['y_obs'], scored['y_enkf'], quantity):.2f}",
    ]
    if dcsm is not None and not dcsm.empty:
        paired = observed[["time", "y_obs"]].merge(dcsm, on="time").dropna()
        texts.append(
            f"RMSE (SWAN DCSM): {rmse(paired['y_obs'], paired['y_dcsm'], quantity):.2f}"
        )
    return texts


def legend_handles(satellites: bool, benchmark: bool, snapshot: bool) -> list:
    """Return the legend entries of the time series figures.

    Parameters
    ----------
    satellites, benchmark, snapshot : bool
        Whether to include the altimeter passes, SWAN-DCSM and the time of
        the spectra figure.

    Returns
    -------
    list of matplotlib.artist.Artist
        Legend handles.
    """
    handles = [
        Line2D(
            [0],
            [0],
            color=COLORS["gray"],
            lw=1,
            label=f"Ensemble size ({ENSEMBLE_SIZE})",
            alpha=0.9,
        ),
        Line2D([0], [0], color=COLORS["blue"], lw=1, label="Analysis (DEnKF)"),
        Line2D([0], [0], color=COLORS["green"], lw=1, label="SWAN coarse"),
        Line2D([0], [0], color=COLORS["orange"], lw=1, label="Background (DEnKF)"),
    ]
    if satellites:
        handles.append(
            Line2D(
                [],
                [],
                color="gray",
                linestyle="--",
                linewidth=0.5,
                label="Satellite Passover",
            )
        )
    handles.append(
        Line2D(
            [0],
            [0],
            color="black",
            marker="x",
            markersize=6,
            linestyle="None",
            label="Observations",
        )
    )
    if benchmark:
        handles.append(
            Line2D(
                [0], [0], color=COLORS["red"], lw=1, linestyle="--", label="SWAN DCSM"
            )
        )
    if snapshot:
        handles.append(
            Patch(facecolor=COLORS["highlight"], alpha=0.6, label="Snapshot")
        )
    return handles


def draw_station_panel(
    ax,
    quantity: str,
    observed: pd.DataFrame,
    runs: dict,
    ensemble: xr.Dataset,
    linewidth: float,
    marker_size: float,
    marker_width: float,
    satellite_times=None,
    snapshot=None,
) -> list[str]:
    """Draw one quantity at a station.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Axes to draw on.
    quantity : str
        SWAN quantity.
    observed : pandas.DataFrame
        Observations: columns ``time`` and ``y_obs``.
    runs : dict of str to xarray.Dataset
        Runs at the station, from `read_point_runs`.
    ensemble : xarray.Dataset
        Members at the station, from `read_ensemble`.
    linewidth : float
        Line width of the runs (pt).
    marker_size, marker_width : float
        Size (pt^2) and line width (pt) of the observation markers.
    satellite_times : sequence of pandas.Timestamp, optional
        Altimeter measurement times, drawn as dashed lines within the
        plotted period.
    snapshot : tuple, optional
        (start, end) of a period to shade.

    Returns
    -------
    list of str
        The RMSE texts, from `rmse_texts`.
    """
    station = str(ensemble["name"].values)
    dcsm = read_swan_dcsm(station, quantity) if quantity in SWAN_DCSM else None
    merged = merge_series(observed, runs, quantity, dcsm)
    shown = slice(None, -END_TRIM)
    texts = rmse_texts(merged, observed, quantity, dcsm)

    if snapshot is not None:
        ax.axvspan(
            pd.Timestamp(snapshot[0]),
            pd.Timestamp(snapshot[1]),
            color=COLORS["highlight"],
            alpha=0.6,
            zorder=0,
        )
    if satellite_times is not None:
        first, last = merged["time"][shown].min(), merged["time"][shown].max()
        for time in satellite_times:
            if first <= time <= last:
                ax.axvline(
                    time,
                    color="gray",
                    linestyle="--",
                    linewidth=0.5,
                    alpha=0.7,
                    zorder=1,
                )

    member_times = ensemble.Time.values[:-1]  # the last output time is left out
    for member in ensemble["member"].values:
        ax.plot(
            member_times,
            ensemble[quantity].sel(member=member).values[:-1],
            color=COLORS["gray"],
            alpha=0.9,
        )
    for column, color, zorder in [
        ("y_enkf", COLORS["blue"], 10),
        ("y_enkf_fc", COLORS["orange"], 8),
        ("y_mod", COLORS["green"], 7),
    ]:
        valid = merged[column].notna()
        ax.plot(
            merged.loc[valid, "time"][shown],
            merged.loc[valid, column][shown],
            color=color,
            zorder=zorder,
            linewidth=linewidth,
        )
    valid = merged["y_obs"].notna()
    ax.scatter(
        merged.loc[valid, "time"][shown],
        merged.loc[valid, "y_obs"][shown],
        color="k",
        marker="x",
        zorder=11,
        s=marker_size,
        linewidth=marker_width,
    )
    if "y_benchmark" in merged:
        valid = merged["y_benchmark"].notna()
        ax.plot(
            merged.loc[valid, "time"][shown],
            merged.loc[valid, "y_benchmark"][shown],
            color=COLORS["red"],
            linewidth=linewidth,
            linestyle="--",
        )
    ax.set_xlim([merged["time"][shown].min(), merged["time"][shown].max()])
    ax.grid(True, color="lightgrey", linewidth=0.5)
    return texts


def draw_period_box(ax, start, end, y_padding: float = 0.05) -> None:
    """Draw a black box over a period.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Axes with a time axis; its y limits are fixed.
    start, end : datetime-like
        Period of the box.
    y_padding : float, optional
        Vertical inset of the box, as a fraction of the y range.
    """
    ax.autoscale(enable=False)
    y_min, y_max = ax.get_ylim()
    bottom = y_min + y_padding * (y_max - y_min)
    top = y_max - y_padding * (y_max - y_min)
    ax.add_patch(
        Rectangle(
            (mdates.date2num(start), bottom),
            mdates.date2num(end) - mdates.date2num(start),
            top - bottom,
            linewidth=1,
            edgecolor="black",
            facecolor="none",
            zorder=12,
            clip_on=True,
        )
    )


def draw_rmse_texts(ax, texts: list[str], x: float, spacing: float) -> None:
    """Write the RMSE texts below each other, from the top of the axes.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Axes to write in.
    texts : list of str
        Lines, from `rmse_texts`.
    x : float
        Horizontal position (axes fraction); left-aligned below 0.5,
        right-aligned otherwise.
    spacing : float
        Distance between the lines (axes fraction).
    """
    for j, text in enumerate(texts):
        ax.text(
            x,
            0.98 - j * spacing,
            text,
            transform=ax.transAxes,
            va="top",
            ha="left" if x < 0.5 else "right",
            color="k",
        )


def format_time_axis(ax, days: int) -> None:
    """Label the time axis with dates every `days` days, rotated by 45 degrees."""
    ax.xaxis.set_major_locator(mdates.DayLocator(interval=days))
    ax.xaxis.set_minor_locator(mdates.HourLocator(interval=12))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d"))
    for label in ax.get_xticklabels():
        label.set_rotation(45)
        label.set_ha("right")

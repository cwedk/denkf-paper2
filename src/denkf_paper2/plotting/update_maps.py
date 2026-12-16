"""Maps of the background and the analysis update of the DEnKF run (figures 7 and 9).

One row per time. Columns: background 10 m wind speed with barbs;
background Hm0 with the mean wave direction and the altimeter observations
within +-30 min; Hm0 update (analysis minus background) with the
innovations of the assimilated altimeter observations within +-30 min.
"""

import colorcet as cc
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr
from matplotlib.colors import ListedColormap
from matplotlib.gridspec import GridSpec

from denkf_paper2.io import read_locations, read_map, read_table
from denkf_paper2.paths import ASSIMILATED_ALTIMETRY_FILE, DENKF_RUN, INNOVATIONS_FILE
from denkf_paper2.plotting.maps import DATA_CRS, LON_OFFSET, MAP_CRS, draw_north_sea

EXTENT = [-10, 11, 49, 63]
OBS_HALF_WINDOW = pd.Timedelta(hours=0.5)
WIND_CMAP = ListedColormap(cc.cm.CET_C2s.reversed()(np.linspace(0, 0.8, 30)))
HS_CMAP = cc.cm.rainbow4
UPDATE_CMAP = cc.cm.cwr.reversed()
UPDATE_LIMIT = 0.2  # m, colour range of the update and innovations
COLORBAR = dict(shrink=0.75, pad=0.005, aspect=30)
COLUMN_TITLES = [r"Background $U_{10}$", r"Background $H_{m0}$", r"Update $H_{m0}$"]


def update_maps_figure(times: pd.DatetimeIndex, stations: list[str], font_size: float):
    """Draw the maps of the background and the update, one row per time.

    Parameters
    ----------
    times : pandas.DatetimeIndex
        Times of the rows (UTC).
    stations : list of str
        Stations marked on the update maps.
    font_size : float
        Font size of titles, labels and colour bars (pt at drawing size).

    Returns
    -------
    matplotlib.figure.Figure
        The figure.
    """
    locations = read_locations(DENKF_RUN / "swanModel" / "locations.txt").set_index(
        "name"
    )
    altimetry = xr.load_dataset(ASSIMILATED_ALTIMETRY_FILE)
    innovations = read_table(INNOVATIONS_FILE, parse_dates=["time"])

    fig = plt.figure(figsize=(10, 11))
    grid = GridSpec(
        len(times),
        3,
        figure=fig,
        left=0.02,
        right=0.98,
        bottom=0.05,
        top=0.93,
        wspace=0.05,
        hspace=0.12,
    )
    axes = [
        [fig.add_subplot(grid[i, j], projection=MAP_CRS) for j in range(3)]
        for i in range(len(times))
    ]
    for j, title in enumerate(COLUMN_TITLES):
        axes[0][j].set_title(title, fontsize=font_size, pad=8)

    for row, (time, row_axes) in enumerate(zip(times, axes, strict=True)):
        for col, ax in enumerate(row_axes):
            gridliner = draw_north_sea(ax, extent=EXTENT)
            gridliner.xlocator = plt.MultipleLocator(4)
            gridliner.ylocator = plt.MultipleLocator(2)
            ax.text(
                -0.05,
                1.025,
                f"({chr(97 + 3 * row + col)})",
                transform=ax.transAxes,
                va="bottom",
                ha="right",
                fontsize=font_size,
            )
        # Note: the gridlines are created at the first draw; drawing here puts them
        # before the data, and so below the wave-direction arrows of equal zorder.
        fig.canvas.draw()
        update_contours = _draw_row(
            fig, row_axes, time, altimetry, innovations, font_size
        )
        for station in stations:
            _mark_station(row_axes[2], station, locations.loc[station], font_size)
        _colorbar(
            fig,
            row_axes[2],
            update_contours,
            r"$\Delta H_{m0}$ [m]",
            font_size,
            ticks=np.arange(-UPDATE_LIMIT, UPDATE_LIMIT + 0.01, 0.1),
        )
    return fig


def _draw_row(fig, axes, time, altimetry, innovations, font_size):
    """Draw the three panels of one time.

    Parameters
    ----------
    fig : matplotlib.figure.Figure
        The figure, for the colour bars.
    axes : list of cartopy.mpl.geoaxes.GeoAxes
        The three axes of the row.
    time : pandas.Timestamp
        Time of the row (UTC).
    altimetry : xarray.Dataset
        Assimilated altimeter observations.
    innovations : pandas.DataFrame
        Innovations of the assimilated observations.
    font_size : float
        Font size of the colour bars (pt at drawing size).

    Returns
    -------
    matplotlib.contour.QuadContourSet
        Contours of the update, for its colour bar.
    """
    wind = read_map(DENKF_RUN / "ens0" / "northsea2d_wind_map_forecast.nc", time)
    background = read_map(DENKF_RUN / "ens0" / "northsea2d_fg_map_forecast.nc", time)
    analysis = read_map(DENKF_RUN / "ens0" / "northsea2d_fg_map_analysis.nc", time)

    wind_speed = np.sqrt(wind["u"] ** 2 + wind["v"] ** 2)
    contours = axes[0].contourf(
        wind.longitude + LON_OFFSET,
        wind.latitude,
        wind_speed,
        levels=np.arange(0, 30, 1),
        cmap=WIND_CMAP,
        vmin=0,
        vmax=30,
        extend="both",
        zorder=-10,
        transform=DATA_CRS,
    )
    _colorbar(fig, axes[0], contours, r"$U_{10}$ [m/s]", font_size)
    wind_barbs(axes[0], wind, stride=3)

    contours = axes[1].contourf(
        background.longitude + LON_OFFSET,
        background.latitude,
        background.hs,
        levels=np.arange(0, 10.0, 0.2),
        cmap=HS_CMAP,
        vmin=0,
        vmax=10,
        extend="both",
        zorder=-10,
        transform=DATA_CRS,
    )
    wave_direction(axes[1], background, stride=2)
    _colorbar(fig, axes[1], contours, r"$H_{m0}$ [m]", font_size)
    in_window = (
        abs(altimetry["time"] - time.to_datetime64())
        <= OBS_HALF_WINDOW.to_timedelta64()
    )
    observed = altimetry.where(in_window, drop=True)
    axes[1].scatter(
        observed["longitude"].values + LON_OFFSET,
        observed["latitude"].values,
        c=observed["VAVH"].values,
        cmap=HS_CMAP,
        s=15,
        edgecolor="black",
        linewidth=0.2,
        transform=DATA_CRS,
        vmin=0,
        vmax=10,
    )

    update = (analysis.hs - background.hs).clip(-UPDATE_LIMIT, UPDATE_LIMIT)
    update_contours = axes[2].contourf(
        analysis.longitude + LON_OFFSET,
        analysis.latitude,
        update,
        levels=np.arange(-UPDATE_LIMIT, UPDATE_LIMIT, 0.01),
        cmap=UPDATE_CMAP,
        vmin=-UPDATE_LIMIT,
        vmax=UPDATE_LIMIT,
        extend="both",
        zorder=-10,
        transform=DATA_CRS,
    )
    innovation = innovations[(innovations["time"] - time).abs() <= OBS_HALF_WINDOW]
    if not innovation.empty:
        axes[2].scatter(
            innovation["longitude"].values + LON_OFFSET,
            innovation["latitude"].values,
            c=innovation["innovation"].values,
            cmap=UPDATE_CMAP,
            s=15,
            edgecolor="black",
            linewidth=0.2,
            transform=DATA_CRS,
            vmin=-UPDATE_LIMIT,
            vmax=UPDATE_LIMIT,
        )

    # Everything drawn so far except text is rasterized in vector output.
    for ax in axes:
        for artist in ax.get_children():
            if not isinstance(artist, plt.Text):
                artist.set_rasterized(True)
    return update_contours


def _colorbar(fig, ax, contours, label, font_size, ticks=None) -> None:
    """Add a colour bar with label next to a map."""
    colorbar = fig.colorbar(contours, ax=ax, **COLORBAR)
    colorbar.set_label(label, fontsize=font_size)
    if ticks is not None:
        colorbar.set_ticks(ticks)
    colorbar.ax.tick_params(labelsize=font_size)


def wind_barbs(ax, wind, stride: int) -> None:
    """Draw barbs of the wind at every `stride`-th grid point.

    Barb increments: half barb 2.5 m/s, full barb 5 m/s, flag 25 m/s.
    """
    lon, lat = np.meshgrid(
        wind.longitude.values[::stride] + LON_OFFSET, wind.latitude.values[::stride]
    )
    ax.barbs(
        lon,
        lat,
        wind["u"].values[::stride, ::stride],
        wind["v"].values[::stride, ::stride],
        pivot="middle",
        color="black",
        length=3,
        linewidth=0.3,
        sizes=dict(spacing=0.2, height=0.4),
        barb_increments=dict(half=2.5, full=5, flag=25),
        zorder=2,
        transform=DATA_CRS,
    )


def wave_direction(ax, waves, stride: int) -> None:
    """Draw arrows of the mean wave direction at every `stride`-th grid point.

    Notes
    -----
    ``theta0`` is the nautical direction the waves come from (degrees
    clockwise from north); the arrows point where the waves travel to,
    (-sin, -cos).
    """
    lon, lat = np.meshgrid(
        waves.longitude.values[::stride] + LON_OFFSET, waves.latitude.values[::stride]
    )
    theta = np.radians(waves["theta0"].values[::stride, ::stride])
    ax.quiver(
        lon,
        lat,
        -np.sin(theta),
        -np.cos(theta),
        pivot="middle",
        color="black",
        zorder=10,
        transform=DATA_CRS,
        scale=20,
    )


def _mark_station(ax, name, location, font_size) -> None:
    """Mark a station with a dot and its name."""
    lon = location["lon"] + LON_OFFSET
    ax.scatter(
        lon,
        location["lat"],
        s=7,
        color="red",
        edgecolor="black",
        transform=DATA_CRS,
        zorder=15,
    )
    ax.text(
        lon + 0.5,
        location["lat"],
        name,
        transform=DATA_CRS,
        fontsize=font_size * 0.5,
        ha="left",
        va="center",
        zorder=15,
        bbox=dict(
            boxstyle="square,pad=0.1",
            facecolor="white",
            alpha=1.0,
            edgecolor="black",
            linewidth=0.3,
        ),
    )

"""Figure 14: background and update of the DEnKF run, 17 February 2022 07:00 UTC.

Background wind and wave height and the update of the swell and wave
height, with the altimeter observations and their innovations within
+-30 min and the updates at the stations of figures 12 and 13.
"""

import colorcet as cc
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr
from matplotlib.colors import BoundaryNorm

from denkf_paper2.io import read_locations, read_map, read_table
from denkf_paper2.paths import (
    ASSIMILATED_ALTIMETRY_FILE,
    DENKF_RUN,
    INNOVATIONS_FILE,
    OUTPUT_DIR,
)
from denkf_paper2.plotting.maps import DATA_CRS, LON_OFFSET, MAP_CRS, draw_north_sea
from denkf_paper2.plotting.style import use_journal_style
from denkf_paper2.plotting.update_maps import WIND_CMAP, wave_direction, wind_barbs

TIME = pd.Timestamp("2022-02-17 07:00")
STATIONS = ["K141", "IJmuidenMunitiestort", "A122", "J61"]
OBS_HALF_WINDOW = pd.Timedelta(hours=0.5)
TITLE_SIZE = 8 * 10 / 6.75  # 8 pt printed
HS_CMAP = cc.cm.rainbow4
UPDATE_LEVELS = np.arange(-1.6, 1.7, 0.1)
UPDATE_LIMITS = (-1.6, 1.6)


def mark_stations(
    ax, locations: pd.DataFrame, font_size: float, update: xr.DataArray | None = None
) -> None:
    """Mark the stations of `STATIONS` with a dot and their name.

    Parameters
    ----------
    ax : cartopy.mpl.geoaxes.GeoAxes
        Map to draw on.
    locations : pandas.DataFrame
        Output locations indexed by name, from
        `denkf_paper2.io.read_locations`.
    font_size : float
        Font size of the figure (pt at drawing size); names are drawn at
        0.7 times it.
    update : xarray.DataArray, optional
        Update field (m); its value at the nearest grid point is written
        below each name.
    """
    for i, station in enumerate(STATIONS):
        lon, lat = locations.loc[station, "lon"], locations.loc[station, "lat"]
        ax.plot(
            lon + LON_OFFSET,
            lat,
            "ro",
            markersize=3,
            markeredgecolor="black",
            markeredgewidth=0.8,
            transform=DATA_CRS,
            zorder=15,
        )
        right = station == "A122" or i % 2 == 1  # name to the left of the marker
        x = lon + LON_OFFSET + (-0.5 if right else 0.5)
        ha = "right" if right else "left"
        ax.text(
            x,
            lat,
            station,
            transform=DATA_CRS,
            fontsize=font_size * 0.7,
            ha=ha,
            va="bottom",
            zorder=15,
            bbox=dict(
                boxstyle="square,pad=0.1",
                facecolor="white",
                alpha=1.0,
                edgecolor="black",
                linewidth=0.5,
            ),
        )
        if update is not None:
            value = update.sel(
                longitude=lon, latitude=lat, method="nearest"
            ).values.item()
            ax.text(
                x,
                lat - 0.3,
                f"{value:+.2f}",
                transform=DATA_CRS,
                fontsize=font_size * 0.7,
                ha=ha,
                va="top",
                zorder=15,
                weight="bold",
            )


font_size = use_journal_style(font_pt=6, draw_width_in=10)
plt.rcParams["axes.titlesize"] = TITLE_SIZE
locations = read_locations(DENKF_RUN / "swanModel" / "locations.txt").set_index("name")
wind = read_map(DENKF_RUN / "ens0" / "northsea2d_wind_map_forecast.nc", TIME)
background = read_map(DENKF_RUN / "ens0" / "northsea2d_fg_map_forecast.nc", TIME)
analysis = read_map(DENKF_RUN / "ens0" / "northsea2d_fg_map_analysis.nc", TIME)
with xr.open_dataset(ASSIMILATED_ALTIMETRY_FILE) as ds:
    altimetry = ds.load()
innovations = read_table(INNOVATIONS_FILE, parse_dates=["time"])

fig = plt.figure(figsize=(10, 2.5))
axes = [fig.add_subplot(1, 4, i + 1, projection=MAP_CRS) for i in range(4)]
for ax in axes:
    gridliner = draw_north_sea(ax)
    gridliner.xlocator = plt.MultipleLocator(4)
    gridliner.ylocator = plt.MultipleLocator(2)
    # The gridlines are created at the first draw; drawing here puts them
    # before the data.
    fig.canvas.draw()
for ax, label, title in zip(
    axes,
    "abcd",
    [
        "Background $U_{10}$",
        "Background  $H_{m0}$",
        " Update $H_{swell}$",
        "Update $H_{m0}$",
    ],
    strict=True,
):
    ax.set_title(title, pad=8)
    ax.text(
        -0.05,
        1.05,
        f"({label})",
        transform=ax.transAxes,
        va="bottom",
        ha="right",
        fontsize=TITLE_SIZE,
    )

# (a) wind speed (m/s) with barbs: half barb 2.5, full barb 5, flag 25 m/s
levels = np.arange(0, 32, 2)
contours = [
    axes[0].contourf(
        wind.longitude + LON_OFFSET,
        wind.latitude,
        np.sqrt(wind["u"] ** 2 + wind["v"] ** 2),
        levels=levels,
        cmap=WIND_CMAP,
        norm=BoundaryNorm(levels, WIND_CMAP.N),
        extend="both",
        transform=DATA_CRS,
    )
]
wind_barbs(axes[0], wind, stride=3)
mark_stations(axes[0], locations, font_size)

# (b) Hm0 with the mean wave direction and the altimeter observations.
# Note: theta0 is the nautical direction the waves come from; the arrows
# point where they travel to, (-sin, -cos).
contours.append(
    axes[1].contourf(
        background.longitude + LON_OFFSET,
        background.latitude,
        background.hs,
        levels=np.arange(0, 10.2, 0.2),
        cmap=HS_CMAP,
        vmin=0,
        vmax=10,
        extend="both",
        transform=DATA_CRS,
    )
)
wave_direction(axes[1], background, stride=2)
observed = altimetry.where(
    (altimetry.time >= TIME - OBS_HALF_WINDOW)
    & (altimetry.time <= TIME + OBS_HALF_WINDOW),
    drop=True,
)
axes[1].scatter(
    observed.longitude.values + LON_OFFSET,
    observed.latitude.values,
    c=observed.VAVH.values,
    cmap=HS_CMAP,
    s=15,
    edgecolor="black",
    linewidth=0.2,
    transform=DATA_CRS,
    vmin=0,
    vmax=10,
)
mark_stations(axes[1], locations, font_size)

# (c, d) update (analysis minus background) of Hswell and Hm0; innovations in (d)
innovation = innovations[
    (innovations["time"] >= TIME - OBS_HALF_WINDOW)
    & (innovations["time"] <= TIME + OBS_HALF_WINDOW)
]
for ax, quantity, cmap, show_innovations in [
    (axes[2], "hswe", cc.cm.CET_D3.reversed(), False),
    (axes[3], "hs", cc.cm.cwr.reversed(), True),
]:
    update = analysis[quantity] - background[quantity]
    contours.append(
        ax.contourf(
            update.longitude + LON_OFFSET,
            update.latitude,
            update,
            levels=UPDATE_LEVELS,
            cmap=cmap,
            vmin=UPDATE_LIMITS[0],
            vmax=UPDATE_LIMITS[1],
            extend="both",
            transform=DATA_CRS,
        )
    )
    if show_innovations:
        ax.scatter(
            innovation["longitude"].values + LON_OFFSET,
            innovation["latitude"].values,
            c=innovation["innovation"].values,
            cmap=cmap,
            s=15,
            edgecolor="black",
            linewidth=0.2,
            transform=DATA_CRS,
            vmin=UPDATE_LIMITS[0],
            vmax=UPDATE_LIMITS[1],
        )
    mark_stations(ax, locations, font_size, update)

for ax, contour, label in zip(
    axes,
    contours,
    [
        "$U_{10}$ [m/s]",
        "$H_{m0}$ [m]",
        "$\\Delta H_{swell}$ [m]",
        "$\\Delta H_{m0}$ [m]",
    ],
    strict=True,
):
    colorbar = fig.colorbar(contour, ax=ax, shrink=0.7, pad=0.01)
    colorbar.set_label(label, fontsize=font_size)
    colorbar.ax.tick_params(labelsize=font_size)
plt.subplots_adjust(left=0.02, right=0.98, bottom=0.15, top=0.85, wspace=0.08)
for ax in axes:  # everything but text is rasterized in vector output
    for artist in ax.get_children():
        if not isinstance(artist, plt.Text):
            artist.set_rasterized(True)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
fig.savefig(
    OUTPUT_DIR / "fig14_storm_maps.pdf", bbox_inches="tight", dpi=300, pad_inches=0.05
)

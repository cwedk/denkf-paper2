"""Figure 1: altimeter tracks and the observed significant wave height.

All tracks of 1 Dec 2021 - 1 Mar 2022 in grey; the significant wave height
along the tracks of 31 Jan 2022 in colour.
"""

import colorcet as cc
import matplotlib.pyplot as plt
import numpy as np
import xarray as xr

from denkf_paper2.paths import ALTIMETRY_FILE, OUTPUT_DIR
from denkf_paper2.plotting.maps import DATA_CRS, LON_OFFSET, MAP_CRS, draw_north_sea
from denkf_paper2.plotting.style import use_journal_style

HIGHLIGHT_DATE = np.datetime64("2022-01-31")
# Colour bar labels: 5 pt printed on a 3.5433 x 2 in drawing scaled to 0.8 x 5.51 in
COLORBAR_FONT_SIZE = 5 * 3.5433 * 2 / (5.51 * 0.8)

tracks = xr.load_dataset(ALTIMETRY_FILE)
valid = (
    tracks["VAVH"].notnull()
    & tracks["longitude"].notnull()
    & tracks["latitude"].notnull()
)
tracks = tracks.isel(record=valid.values)
day = tracks.isel(
    record=(tracks["time"].values.astype("datetime64[D]") == HIGHLIGHT_DATE)
)

use_journal_style(font_pt=6, draw_width_in=3.5433 * 1.5, print_width_in=3.5433 * 1.5)
fig = plt.figure(figsize=(3.5433 * 2, 2.6 * 2))
ax = fig.add_subplot(1, 1, 1, projection=MAP_CRS)
draw_north_sea(ax)

background = ax.scatter(
    tracks["longitude"] + LON_OFFSET,
    tracks["latitude"],
    c="gray",
    s=1,
    transform=DATA_CRS,
    alpha=0.5,
    zorder=5,
    edgecolors="none",
)
background.set_rasterized(True)
highlight = ax.scatter(
    day["longitude"].values + LON_OFFSET,
    day["latitude"].values,
    c=day["VAVH"].values,
    transform=DATA_CRS,
    s=1,
    alpha=1,
    cmap=cc.cm.rainbow4,
    vmin=2,
    vmax=10,
    zorder=10,
    edgecolors="none",
)

colorbar_ax = fig.add_axes([0.82, 0.15, 0.03, 0.7])
colorbar = plt.colorbar(highlight, cax=colorbar_ax, label=r"$H_s$ [m]")
colorbar.ax.tick_params(labelsize=COLORBAR_FONT_SIZE)
colorbar.set_label(r"$H_s$ [m]", fontsize=COLORBAR_FONT_SIZE)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
fig.savefig(OUTPUT_DIR / "fig01_altimeter_tracks.pdf", dpi=300, bbox_inches="tight")

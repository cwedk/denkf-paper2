"""Figure 2: validation buoys and platforms on the model bathymetry.

The bathymetry is that of the coarse SWAN model (0.25 degree).
"""

import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, LinearSegmentedColormap

from denkf_paper2.io import read_bathymetry, read_locations
from denkf_paper2.paths import DENKF_RUN, OUTPUT_DIR
from denkf_paper2.plotting.maps import DATA_CRS, LON_OFFSET, MAP_CRS, draw_north_sea
from denkf_paper2.plotting.style import use_journal_style

# Grid of depth_0.25deg.GRD (INPGRID BOTTOM in the SWAN input)
BATHYMETRY_LON0, BATHYMETRY_LAT0, BATHYMETRY_STEP = -7.0, 51.5, 0.25
DEPTH_LEVELS = [0, 10, 20, 30, 40, 60, 80, 100, 150, 200, 250, 300, 1350]

STATIONS = [
    "6300112",
    "6300110",
    "6200130",
    "6200146",
    "A122",
    "A121",
    "F3platform",
    "J61",
    "K13a",
    "K13a3",
    "K141",
    "6200149",
    "6200127",
    "6200144",
    "6200145",
    "Q11",
    "Q1",
    "L91",
    "IJmuidenMunitiestort",
    "IJmuidenMunitiestort2",
    "EurogeulE13",
    "EurogeulDWE",
    "Europlatform2",
    "Europlatform3",
]
# Labelled stations, with the label to the right or left of the marker
LABELS_RIGHT = [
    "6300112",
    "6300110",
    "A122",
    "F3platform",
    "L91",
    "J61",
    "Q11",
    "Q1",
    "K141",
    "IJmuidenMunitiestort",
    "EurogeulE13",
    "Europlatform2",
]
LABELS_LEFT = [
    "6200130",
    "6200146",
    "K13a",
    "6200149",
    "6200127",
    "6200144",
    "6200145",
    "EurogeulDWE",
]
LABEL_SHIFT_LAT = {"K13a": 0.2, "EurogeulE13": -0.28, "Europlatform2": 0.15}
# Station labels and colour bar: 5 pt printed on a 3.5433 x 2 in drawing scaled
# to 0.8 x 5.51 in
FONT_SIZE = 5 * 3.5433 * 2 / (5.51 * 0.8)

lon, lat, depth = read_bathymetry(
    DENKF_RUN / "swanModel" / "depth_0.25deg.GRD",
    BATHYMETRY_LON0,
    BATHYMETRY_LAT0,
    BATHYMETRY_STEP,
)
locations = read_locations(DENKF_RUN / "swanModel" / "locations.txt")
stations = locations[~locations["satellite"] & locations["name"].isin(STATIONS)]

use_journal_style(font_pt=8, draw_width_in=3.5433 * 1.5, print_width_in=3.5433 * 1.5)
fig = plt.figure(figsize=(3.5433 * 2, 2.6 * 2))
ax = fig.add_subplot(1, 1, 1, projection=MAP_CRS)
draw_north_sea(ax)

n_classes = len(DEPTH_LEVELS) - 1
depth_cmap = LinearSegmentedColormap.from_list(
    "depth", ["w", "CornflowerBlue", "DarkBlue"], N=n_classes
)
depth_cmap.set_over("0.7")
filled = ax.contourf(
    lon,
    lat,
    depth,
    levels=DEPTH_LEVELS,
    cmap=depth_cmap,
    norm=BoundaryNorm(DEPTH_LEVELS, ncolors=n_classes, clip=False),
    transform=DATA_CRS,
    vmin=5,
    vmax=1350,
    extend="both",
    alpha=0.6,
    zorder=1,
)
ax.contour(
    lon,
    lat,
    depth,
    levels=DEPTH_LEVELS[::2],
    colors="gray",
    linewidths=0.3,
    transform=DATA_CRS,
    zorder=2,
)
colorbar = plt.colorbar(
    filled,
    ax=ax,
    label="depth [m]",
    ticks=DEPTH_LEVELS,
    spacing="uniform",
    cax=fig.add_axes([0.82, 0.15, 0.03, 0.7]),
)
colorbar.set_label("depth [m]", fontsize=FONT_SIZE)

for station in stations.itertuples():
    ax.scatter(
        station.lon + LON_OFFSET,
        station.lat,
        transform=DATA_CRS,
        color="red",
        edgecolor="black",
        s=25,
        zorder=10,
        marker="o",
        linewidth=0.4,
    )
for station in stations.itertuples():
    if station.name in LABELS_RIGHT:
        x, ha = station.lon + LON_OFFSET + 0.4, "left"
    elif station.name in LABELS_LEFT:
        x, ha = station.lon + LON_OFFSET - 0.4, "right"
    else:
        continue
    ax.text(
        x,
        station.lat + LABEL_SHIFT_LAT.get(station.name, 0),
        station.name,
        transform=DATA_CRS,
        fontsize=FONT_SIZE * 0.7,
        ha=ha,
        va="center",
        zorder=15,
        bbox=dict(
            boxstyle="square,pad=0.25",
            facecolor="white",
            alpha=1.0,
            edgecolor="grey",
            linewidth=0.5,
        ),
    )

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
fig.savefig(OUTPUT_DIR / "fig02_stations_bathymetry.pdf", dpi=300, bbox_inches="tight")

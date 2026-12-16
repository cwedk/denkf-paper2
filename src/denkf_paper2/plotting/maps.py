"""North Sea map base of the paper figures.

Orthographic projection centred on 4 E, 56 N, with land and borders of
Natural Earth (10 m), degree labels and a boundary along 5 W - 13 E,
50 - 62 N.

Notes
-----
The data coordinate system is PlateCarree with central longitude 4 E, so
data longitudes are plotted as ``lon + LON_OFFSET``.
"""

import cartopy.crs as ccrs
import cartopy.feature
import colorcet as cc
import matplotlib.path as mpath
import matplotlib.ticker as mticker
import numpy as np

DATA_CRS = ccrs.PlateCarree(central_longitude=4)
MAP_CRS = ccrs.Orthographic(central_longitude=4, central_latitude=56)
MAP_CRS._threshold = MAP_CRS._threshold / 40.0  # finer interpolation of projected lines
LON_OFFSET = -4

GRID_LONS = np.arange(-4, 14, 2)
GRID_LATS = np.arange(50, 64, 2)
BOUNDARY_LONS = (-5.0, 13.0)
BOUNDARY_LATS = (50.0, 62.0)
LAND_COLOUR = cc.cm.glasbey_bw.colors[60]
# Degree labels: 5 pt printed on a 3.5433 x 2 in drawing scaled to 0.8 x 5.51 in
LABEL_FONT_SIZE = 5 * 3.5433 * 2 / (5.51 * 0.8)


def draw_north_sea(ax, label_font_size: float = LABEL_FONT_SIZE, extent=None):
    """Draw land, borders, coastline, a 2-degree grid with labels and the boundary.

    Parameters
    ----------
    ax : cartopy.mpl.geoaxes.GeoAxes
        Axes in `MAP_CRS`.
    label_font_size : float, optional
        Font size of the degree labels (pt at drawing size).
    extent : sequence of float, optional
        (lon0, lon1, lat0, lat1) in `DATA_CRS`, set before the boundary is
        drawn.

    Returns
    -------
    cartopy.mpl.gridliner.Gridliner
        The grid lines.
    """
    land = cartopy.feature.NaturalEarthFeature(
        "physical", "land", scale="10m", zorder=0, edgecolor=LAND_COLOUR
    )
    borders = cartopy.feature.NaturalEarthFeature(
        "cultural",
        "admin_0_boundary_lines_land",
        "10m",
        edgecolor="grey",
        facecolor="none",
    )
    grid = ax.gridlines(draw_labels=False, linewidth=0.3, zorder=10)
    ax.add_feature(land, zorder=3, color=LAND_COLOUR, edgecolor=LAND_COLOUR)
    ax.add_feature(borders, zorder=4, lw=0.3)
    grid.xlocator = mticker.FixedLocator(GRID_LONS)
    grid.ylocator = mticker.FixedLocator(GRID_LATS)

    for lon in GRID_LONS:
        label = rf"{lon}$^\circ$" if lon >= 0 else rf"-{abs(lon)}$^\circ$"
        ax.text(
            lon + LON_OFFSET,
            49.5,
            label,
            va="top",
            ha="center",
            transform=DATA_CRS,
            fontsize=label_font_size,
        )
    for lat in GRID_LATS:
        ax.text(
            -10,
            lat,
            rf"{lat}$^\circ$",
            va="center",
            ha="right",
            transform=DATA_CRS,
            fontsize=label_font_size,
        )
    ax.coastlines(resolution="10m", linewidth=0.3, zorder=5, facecolor="none")
    if extent is not None:
        ax.set_extent(extent, crs=DATA_CRS)
    _draw_boundary(ax)
    return grid


def _draw_boundary(ax) -> None:
    """Draw the rectangular longitude-latitude boundary and clip the map to it."""
    lon0, lon1 = (lon + LON_OFFSET for lon in BOUNDARY_LONS)
    lat0, lat1 = BOUNDARY_LATS
    corners_lon = np.array([lon0, lon1, lon1, lon0])
    corners_lat = np.array([lat0, lat0, lat1, lat1])
    # 100 points along the corners, so that the edges follow the projection
    t = np.linspace(0, 1, 100)
    lons = np.interp(t, np.linspace(0, 1, 4), corners_lon)
    lats = np.interp(t, np.linspace(0, 1, 4), corners_lat)
    [line] = ax.plot(
        np.append(lons, lons[0]),
        np.append(lats, lats[0]),
        color="black",
        linewidth=0.5,
        transform=DATA_CRS,
    )
    vertices, _ = line._get_transformed_path().get_transformed_path_and_affine()
    ax.set_boundary(mpath.Path(vertices.vertices, closed=True))

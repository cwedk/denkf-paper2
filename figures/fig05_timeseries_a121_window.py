"""Figure 5: waves and wind at A121 from 15 January to 6 February 2022.

Significant and swell wave height, mean period, wind speed and wind
direction, with the altimeter passes and the time of figure 6.
"""

import matplotlib.pyplot as plt
import pandas as pd
import xarray as xr

from denkf_paper2.observations import (
    as_published,
    read_buoy_observations,
    read_wind_observations,
)
from denkf_paper2.paths import ASSIMILATED_ALTIMETRY_FILE, OUTPUT_DIR
from denkf_paper2.plotting.style import use_journal_style
from denkf_paper2.plotting.timeseries import (
    draw_rmse_texts,
    draw_station_panel,
    format_time_axis,
    legend_handles,
    read_ensemble,
    read_point_runs,
)

STATION = "A121"
START, END = "2022-01-15 00:00", "2022-02-06 00:00"
SNAPSHOT = ("2022-01-20 07:00", "2022-01-20 10:00")
PANELS = {
    "Hsig": "$H_{m0}$ [m]",
    "Hswell": "$H_{swell}$ [m]",
    "Tm02": "$T_{m02}$ [s]",
    "U": " $U_{10}$ [m/s]",
    "U_dir": "$\\theta_{u10}$ [°]",
}
GOLDEN_RATIO = (1 + 5**0.5) / 2

font_size = use_journal_style(font_pt=8, draw_width_in=10, text_scale=0.75)
fig, axes = plt.subplots(
    len(PANELS),
    1,
    figsize=(10, 10 / GOLDEN_RATIO * len(PANELS) * 0.4),
    constrained_layout=True,
    sharex=True,
)
runs = read_point_runs(STATION)
ensemble = read_ensemble(STATION)
with xr.open_dataset(ASSIMILATED_ALTIMETRY_FILE) as ds:
    # one line per measurement; Note: as Timestamps, which matplotlib converts
    # to its date numbers slightly differently than numpy datetime64 (last bit)
    satellite_times = sorted(pd.to_datetime(ds["time"].values))

for i, (ax, (quantity, label)) in enumerate(zip(axes, PANELS.items(), strict=True)):
    ax.text(
        -0.05,
        0.9,
        f"({'abcde'[i]})",
        transform=ax.transAxes,
        va="bottom",
        ha="right",
        fontsize=font_size,
    )
    if quantity in ("U", "U_dir"):
        observed = read_wind_observations(quantity, START, END)[STATION]
    else:
        observed = read_buoy_observations(quantity)[STATION]
        observed = as_published(observed[observed["time"].between(START, END)])
    texts = draw_station_panel(
        ax,
        quantity,
        observed,
        runs,
        ensemble,
        linewidth=1.5,
        marker_size=10,
        marker_width=1,
        satellite_times=satellite_times,
        snapshot=SNAPSHOT,
    )
    ax.set_ylabel(label)
    x = 0.02
    if i == 0:
        legend = ax.legend(
            handles=legend_handles(satellites=True, benchmark=True, snapshot=True)
        )
        x = (
            0.02
            if legend.get_window_extent().transformed(ax.transAxes.inverted()).xmin
            > 0.5
            else 0.98
        )
    draw_rmse_texts(ax, texts, x=x, spacing=0.05)
format_time_axis(axes[-1], days=1)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
fig.savefig(
    OUTPUT_DIR / "fig05_timeseries_a121_window.pdf", dpi=300, bbox_inches="tight"
)

"""Figure 4: significant wave height at A121 over the experiment.

The window of figure 5 is outlined.
"""

import matplotlib.pyplot as plt
import pandas as pd

from denkf_paper2.observations import as_published, read_buoy_observations
from denkf_paper2.paths import OUTPUT_DIR
from denkf_paper2.plotting.style import use_journal_style
from denkf_paper2.plotting.timeseries import (
    draw_period_box,
    draw_rmse_texts,
    draw_station_panel,
    format_time_axis,
    legend_handles,
    read_ensemble,
    read_point_runs,
)

STATION = "A121"
WINDOW = (pd.Timestamp("2022-01-15"), pd.Timestamp("2022-02-06"))

use_journal_style(font_pt=8, draw_width_in=10, text_scale=0.75)
fig, ax = plt.subplots(figsize=(10, 3), constrained_layout=True)
observed = as_published(read_buoy_observations("Hsig")[STATION])
texts = draw_station_panel(
    ax,
    "Hsig",
    observed,
    read_point_runs(STATION),
    read_ensemble(STATION),
    linewidth=0.5,
    marker_size=2,
    marker_width=0.5,
)
ax.set_ylabel("$H_{m0}$ [m]")
draw_period_box(ax, *WINDOW)
legend = ax.legend(
    handles=legend_handles(satellites=False, benchmark=False, snapshot=False)
)
legend_left = legend.get_window_extent().transformed(ax.transAxes.inverted()).xmin
draw_rmse_texts(ax, texts, x=0.02 if legend_left > 0.5 else 0.98, spacing=0.08)
format_time_axis(ax, days=7)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
fig.savefig(OUTPUT_DIR / "fig04_timeseries_a121.pdf", dpi=300, bbox_inches="tight")

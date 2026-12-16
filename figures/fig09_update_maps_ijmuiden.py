"""Figure 9: background and Hm0 update of the DEnKF run, event at IJmuiden.

Background wind and wave height and the Hm0 update, hourly from 18:00 UTC
on 2022-01-04 (event at IJmuiden Munitiestort).
"""

import pandas as pd

from denkf_paper2.paths import OUTPUT_DIR
from denkf_paper2.plotting.style import use_journal_style
from denkf_paper2.plotting.update_maps import update_maps_figure

TIMES = pd.date_range("2022-01-04 18:00", periods=4, freq="h")

font_size = use_journal_style(font_pt=8, draw_width_in=10)
fig = update_maps_figure(TIMES, stations=["IJmuidenMunitiestort"], font_size=font_size)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
fig.savefig(
    OUTPUT_DIR / "fig09_update_maps_ijmuiden.png",
    bbox_inches="tight",
    dpi=300,
    pad_inches=0.1,
)

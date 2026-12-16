"""Figure 8: 1-D energy spectra at IJmuiden Munitiestort on 2022-01-04.

Hourly from 18:00 UTC.
"""

import pandas as pd

from denkf_paper2.paths import OUTPUT_DIR
from denkf_paper2.plotting.spectra import spectra_figure
from denkf_paper2.plotting.style import use_journal_style

TIMES = pd.date_range("2022-01-04 18:00", periods=4, freq="h")

use_journal_style(font_pt=8, draw_width_in=6.75)
fig = spectra_figure("IJmuidenMunitiestort", "IJMM1", TIMES, y_max=7)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
fig.savefig(OUTPUT_DIR / "fig08_spectra_ijmuiden.pdf", dpi=300, bbox_inches="tight")

"""Figure 6: 1-D energy spectra at A121 on 2022-01-20, hourly from 07:00 UTC."""

import pandas as pd

from denkf_paper2.paths import OUTPUT_DIR
from denkf_paper2.plotting.spectra import spectra_figure
from denkf_paper2.plotting.style import use_journal_style

TIMES = pd.date_range("2022-01-20 07:00", periods=4, freq="h")

use_journal_style(font_pt=8, draw_width_in=6.75)
fig = spectra_figure("A121", "A121", TIMES)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
fig.savefig(OUTPUT_DIR / "fig06_spectra_a121.pdf", dpi=300, bbox_inches="tight")

"""Figure 3: RMSE of the models at the buoy stations, per variable.

RMSE of the DEnKF analysis, the coarse SWAN free run and SWAN-DCSM for the
wave and wind variables. Cell colour: RMSE difference of the DEnKF analysis
relative to the free run (%). The bottom row is the mean over the stations.
"""

import colorcet as cc
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from denkf_paper2.io import read_table
from denkf_paper2.paths import OUTPUT_DIR, SCORECARD_FILE
from denkf_paper2.plotting.style import use_journal_style

VARIABLES = ["Hsig", "Hswell", "Tm02", "TPsmoo", "Tm_10", "Dir", "U", "U_dir"]
TITLES = {
    "Hsig": r"$H_{m0}$",
    "Hswell": r"$H_{\mathrm{swell}}$",
    "Tm02": r"$T_{m0,2}$",
    "TPsmoo": r"$T_p$",
    "Tm_10": r"$T_{m-1,0}$",
    "Dir": r"$\theta_{0}$",
    "U": r"$U_{10}$",
    "U_dir": r"$\theta_{u10}$",
}
MODELS = ["denkf", "swan_coarse", "swan_dcsm"]
STATION_ORDER = [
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
CELL_WIDTH = 0.85
CELL_SPACING = 0.05
# "as_published" or "once" (see denkf_paper2.observations.as_published)
COUNTING = "as_published"

scores = read_table(SCORECARD_FILE)
scores = scores[scores["counting"] == COUNTING]
stations = [s for s in STATION_ORDER if s in set(scores["station"])]
rmse = scores.pivot_table(
    index="station", columns=["variable", "model"], values="rmse"
).reindex(index=stations, columns=pd.MultiIndex.from_product([VARIABLES, MODELS]))
rmse.loc["mean"] = rmse.mean(axis=0, skipna=True)

# Colour limits: symmetric, covering the 5-95 % range of the relative
# differences over all variables (mean row included), at least +-20 %.
denkf = rmse.xs("denkf", axis=1, level=1)
free_run = rmse.xs("swan_coarse", axis=1, level=1)
difference_pct = (denkf - free_run) / free_run * 100
valid = difference_pct.where(free_run != 0).values.ravel()
p_low, p_high = np.percentile(valid[~np.isnan(valid)], [5, 95])
limit = max(abs(min(p_low, -20)), abs(max(p_high, 20)))
norm = plt.Normalize(vmin=-limit, vmax=limit)

n_rows = len(rmse)
fig_width = max(14, len(VARIABLES) * 2.5 * 0.8)
font_size = use_journal_style(font_pt=6, draw_width_in=fig_width)
cell_font = font_size * 0.6
fig, axes = plt.subplots(1, len(VARIABLES), figsize=(fig_width, max(10, n_rows * 0.4)))

for i, (ax, variable) in enumerate(zip(axes, VARIABLES, strict=True)):
    table = rmse[variable]
    for row, (value, reference) in enumerate(
        zip(table["denkf"], table["swan_coarse"], strict=True)
    ):
        if np.isnan(value) or np.isnan(reference) or reference == 0:
            colour = [1, 1, 1, 1]
        else:
            colour = cc.cm.CET_D3(
                np.clip(norm((value - reference) / reference * 100), 0, 1)
            )
        ax.add_patch(
            plt.Rectangle(
                (0, row),
                CELL_WIDTH,
                1,
                facecolor=colour,
                edgecolor="white",
                linewidth=1.0,
            )
        )
        if not np.isnan(value):
            ax.text(
                CELL_WIDTH / 2,
                row + 0.5,
                f"{value:.2f}",
                ha="center",
                va="center",
                color="black",
                fontsize=cell_font,
            )
    for column, model in enumerate(["swan_coarse", "swan_dcsm"], start=1):
        x = column * (CELL_WIDTH + CELL_SPACING)
        for row, value in enumerate(table[model]):
            if np.isnan(value):
                continue
            ax.add_patch(
                plt.Rectangle(
                    (x, row),
                    CELL_WIDTH,
                    1,
                    facecolor="white",
                    edgecolor="white",
                    linewidth=1.0,
                )
            )
            ax.text(
                x + CELL_WIDTH / 2,
                row + 0.5,
                f"{value:.2f}",
                ha="center",
                va="center",
                color="black",
                fontsize=cell_font,
            )

    ax.set_xlim(0, 3 * CELL_WIDTH + 2 * CELL_SPACING)
    ax.set_ylim(0, n_rows)
    ax.invert_yaxis()
    ax.set_xticks([k * (CELL_WIDTH + CELL_SPACING) + CELL_WIDTH / 2 for k in range(3)])
    ax.set_xticklabels(MODELS, rotation=45, ha="right")
    ax.set_title(TITLES[variable], pad=10)
    ax.tick_params(left=False, bottom=False)
    for spine in ax.spines.values():
        spine.set_visible(False)
    if i == 0:
        ax.set_yticks([row + 0.5 for row in range(n_rows)])
        ax.set_yticklabels(list(rmse.index))
        ax.get_yticklabels()[-1].set_weight("bold")
    else:
        ax.set_ylabel("")
        ax.set_yticklabels([])
    for text in ax.texts:
        if abs(text.get_position()[1] - (n_rows - 0.5)) < 0.1:
            text.set_weight("bold")

plt.tight_layout()
fig.subplots_adjust(bottom=0.2)
colorbar_ax = fig.add_axes([0.25, 0.05, 0.5, 0.015])
mappable = plt.cm.ScalarMappable(cmap=cc.cm.CET_D3, norm=norm)
colorbar = fig.colorbar(mappable, cax=colorbar_ax, orientation="horizontal")
colorbar.set_label("RMSE difference (%)", fontsize=font_size * 0.8)
colorbar.ax.tick_params(labelsize=font_size * 0.8)
colorbar.outline.set_linewidth(1.0)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
fig.savefig(OUTPUT_DIR / "fig03_scorecard.pdf", dpi=300, bbox_inches="tight")

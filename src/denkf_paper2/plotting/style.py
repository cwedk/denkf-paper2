"""Figure style of the journal version (Ocean Dynamics, 6.75 in text width).

Figures are drawn at a larger size and scaled to the printed width, so font
sizes are set such that they print at `font_pt` after scaling.
"""

import colorcet as cc
import matplotlib.pyplot as plt
from matplotlib import font_manager

from denkf_paper2.paths import FONT_FILE

PRINT_WIDTH_IN = 6.75
AXIS_LINEWIDTH = 0.4

_glasbey = cc.cm.glasbey_dark.colors
COLORS = {
    "blue": _glasbey[10],
    "green": _glasbey[2],
    "gray": _glasbey[99],
    "orange": _glasbey[77],
    "purple": _glasbey[1],
    "red": _glasbey[0],
    "highlight": _glasbey[83],
    "black": _glasbey[34],
}


def use_journal_style(
    font_pt: float,
    draw_width_in: float,
    print_width_in: float = PRINT_WIDTH_IN,
    text_scale: float = 1.0,
    legend_scale: float | None = None,
) -> float:
    """Set the matplotlib defaults for a figure scaled down for print.

    Parameters
    ----------
    font_pt : float
        Font size in the printed figure (pt).
    draw_width_in : float
        Width at which the figure is drawn (inch).
    print_width_in : float, optional
        Printed width (inch); default the text width of the journal.
    text_scale : float, optional
        Size of text other than axis and tick labels, relative to them.
    legend_scale : float, optional
        Size of the legend text, relative to the axis labels; default
        `text_scale`.

    Returns
    -------
    float
        Font size of the axis and tick labels at drawing size (pt).
    """
    font_size = font_pt * draw_width_in / print_width_in
    params = {
        "text.usetex": False,
        "figure.dpi": 300,
        "font.size": text_scale * font_size,
        "axes.labelsize": font_size,
        "axes.titlesize": font_size,
        "legend.fontsize": (text_scale if legend_scale is None else legend_scale)
        * font_size,
        "xtick.labelsize": font_size,
        "ytick.labelsize": font_size,
        "axes.linewidth": AXIS_LINEWIDTH,
        "legend.frameon": False,
    }
    if FONT_FILE:
        font_manager.fontManager.addfont(FONT_FILE)
        name = font_manager.FontProperties(fname=FONT_FILE).get_name()
        params.update({"font.family": name, "font.sans-serif": [name]})
    plt.rcParams.update(params)
    return font_size

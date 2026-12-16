"""1-D energy spectra at a buoy at consecutive times (figures 6 and 8)."""

import matplotlib.lines as mlines
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.ticker import MultipleLocator

from denkf_paper2.io import read_locations, read_observed_spectra, read_point_spectra
from denkf_paper2.paths import DENKF_RUN, FREE_RUN, RWS_SPECTRA_DIR
from denkf_paper2.plotting.style import COLORS as STYLE_COLORS

N_MEMBERS = 63
# Members drawn, for readability.
MEMBERS_SHOWN = range(2, 51)
OBS_HALF_WINDOW = pd.Timedelta(minutes=30)
# The observed spectra are drawn at MET time (UTC+1).
OBS_TIME_SHIFT = pd.Timedelta(hours=1)
MM = 1 / 25.4

COLORS = {
    "ensemble": STYLE_COLORS["gray"],
    "analysis": STYLE_COLORS["blue"],
    "forecast": STYLE_COLORS["orange"],
    "observations": STYLE_COLORS["black"],
    "firstguess": STYLE_COLORS["green"],
}


def spectra_figure(
    station: str,
    observed_station: str,
    times: pd.DatetimeIndex,
    y_max: float | None = None,
):
    """Draw the 1-D spectra at a station, one panel per time.

    Each panel shows the analysis of the members `MEMBERS_SHOWN`, the DEnKF
    analysis and background (ens0), the coarse SWAN free run and the
    observed spectrum averaged over +-30 min.

    Parameters
    ----------
    station : str
        Station name in the model output.
    observed_station : str
        Name of the station's file of observed spectra.
    times : pandas.DatetimeIndex
        Times of the panels (UTC).
    y_max : float, optional
        Upper limit of the energy axis (m2/Hz); default scaled to the data.

    Returns
    -------
    matplotlib.figure.Figure
        The figure.
    """
    names = read_locations(DENKF_RUN / "ens0" / "locations_stations.txt")["name"]
    point = names.tolist().index(station)
    spectra_file = "northsea2d_points_fg_s1d_{}.nc"
    members = {
        i: read_point_spectra(
            DENKF_RUN / f"ens{i}" / spectra_file.format("analysis"), point, times
        )
        for i in MEMBERS_SHOWN
    }
    analysis = read_point_spectra(
        DENKF_RUN / "ens0" / spectra_file.format("analysis"), point, times
    )
    forecast = read_point_spectra(
        DENKF_RUN / "ens0" / spectra_file.format("forecast"), point, times
    )
    free_run = read_point_spectra(
        FREE_RUN / "ens0" / "northsea2d_points_fg_s1d.nc", point, times
    )
    observed = read_observed_spectra(RWS_SPECTRA_DIR / f"{observed_station}.nc")
    observed = observed.assign_coords(time=observed["time"] + OBS_TIME_SHIFT)

    fig, axes = plt.subplots(1, len(times), figsize=(85 * 2 * MM, 50 * MM))
    for k, (ax, time) in enumerate(zip(axes, times, strict=True)):
        ax.text(
            -0.25,
            1.05,
            f"({chr(97 + k)})",
            transform=ax.transAxes,
            va="bottom",
            ha="right",
        )
        for member in members.values():
            ax.plot(
                member.frequency,
                member.sel(time=time).values,
                color=COLORS["ensemble"],
                alpha=0.7,
                linewidth=1.0,
            )
        for spectrum, colour, zorder, label in [
            (analysis, "analysis", 10, "DEnKF (Analysis)"),
            (forecast, "forecast", 6, "DEnKF (Background)"),
            (free_run, "firstguess", 6, "SWAN Coarse"),
        ]:
            ax.plot(
                spectrum.frequency.values,
                spectrum.sel(time=time),
                color=COLORS[colour],
                zorder=zorder,
                linewidth=1.0,
                label=label,
            )
        window = observed.sel(
            time=slice(time - OBS_HALF_WINDOW, time + OBS_HALF_WINDOW)
        ).mean(dim="time")
        ax.plot(
            window.frequency.values,
            window.values,
            color=COLORS["observations"],
            zorder=8,
            linewidth=1.0,
            label="Observed (±30 min mean)",
        )
        ax.set_xlim([0, 0.4])
        if y_max is not None:
            ax.set_ylim([0, y_max])
        ax.xaxis.set_major_locator(MultipleLocator(0.1))
        ax.set_xlabel(r"$f$ [Hz]")
        ax.set_ylabel(r"$E(f)$ [$m^2$/Hz]")
        ax.set_title(str(time)[:16])
        ax.grid(True, alpha=0.3)

    handles = [
        mlines.Line2D(
            [],
            [],
            color=COLORS["ensemble"],
            label=f"Ensemble ({N_MEMBERS + 1})",
            alpha=0.7,
            linewidth=1.0,
        )
    ]
    handles += [
        mlines.Line2D([], [], color=COLORS[key], label=label, linewidth=1.0)
        for key, label in [
            ("analysis", "DEnKF (Analysis)"),
            ("forecast", "DEnKF (Background)"),
            ("firstguess", "SWAN Coarse"),
            ("observations", "Observed"),
        ]
    ]
    fig.legend(
        handles,
        [h.get_label() for h in handles],
        loc="upper center",
        bbox_to_anchor=(0.5, 0.0),
        ncol=5,
    )
    plt.tight_layout()
    plt.subplots_adjust(bottom=0.2, top=0.92)
    return fig

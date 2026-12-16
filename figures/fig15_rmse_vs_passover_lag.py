"""Figure 15: RMSE of the DEnKF analysis against hours since the last altimeter pass.

RMSE of Hm0 against the time since the last altimeter observation in the
domain, normalized per station by its RMSE in the first hour, for central
North Sea and coastal stations, with the mean over the stations and its
95 % bootstrap interval.
"""

import colorcet as cc
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr

from denkf_paper2.observations import as_published, read_buoy_observations
from denkf_paper2.paths import ALTIMETRY_FILE, OUTPUT_DIR
from denkf_paper2.plotting.style import use_journal_style
from denkf_paper2.plotting.timeseries import merge_series, read_runs, station_index

GROUPS = {
    "Central North Sea": [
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
        "6200145",
    ],
    "Coastal": [
        "6200149",
        "6200127",
        "6200144",
        "Q11",
        "Q1",
        "L91",
        "IJmuidenMunitiestort",
        "IJmuidenMunitiestort2",
        "EurogeulE13",
        "EurogeulDWE",
        "Europlatform2",
        "Europlatform3",
    ],
}
PERIOD = (pd.Timestamp("2021-12-01"), pd.Timestamp("2022-03-01"))
LAGS = np.arange(12)  # whole hours since the last altimeter observation
END_TRIM = 48  # matched observations left out at the end of the experiment
MIN_PER_LAG = 5  # fewest matched observations for an RMSE at a lag
MIN_LAGS = 8  # fewest lags with an RMSE for a station to be shown
N_BOOTSTRAP = 1000
SEED = 42
TAIL = (1 - 0.95) / 2  # each tail outside the 95 % interval


def lag_hours(times: np.ndarray, passes: np.ndarray) -> np.ndarray:
    """Compute the time since the last altimeter observation.

    Parameters
    ----------
    times : numpy.ndarray of datetime64
        Times (UTC).
    passes : numpy.ndarray of datetime64
        Sorted times of the altimeter observations (UTC).

    Returns
    -------
    numpy.ndarray of float
        Whole hours (rounded down) since the last observation at or before
        each time; NaN before the first one.
    """
    last = np.searchsorted(passes, times, side="right") - 1
    lags = ((times - passes[np.maximum(last, 0)]) // np.timedelta64(1, "h")).astype(
        float
    )
    lags[last < 0] = np.nan
    return lags


def rmse_per_lag(
    station: str, observations: pd.DataFrame, runs: dict, passes: np.ndarray
) -> np.ndarray:
    """Compute the RMSE of the analysis at a station for each lag in `LAGS`.

    Parameters
    ----------
    station : str
        Station name as in ``locations.txt``.
    observations : pandas.DataFrame
        Hm0 observations of the station: columns ``time`` and ``y_obs``.
    runs : dict of str to xarray.Dataset
        Point output, from `denkf_paper2.plotting.timeseries.read_runs`.
    passes : numpy.ndarray of datetime64
        Sorted times of the altimeter observations.

    Returns
    -------
    numpy.ndarray
        RMSE (m) per lag; NaN where fewer than `MIN_PER_LAG` observations.
    """
    point = station_index(station)
    at_station = {column: ds.isel(Station=point) for column, ds in runs.items()}
    observed = observations[observations["time"].between(*PERIOD)]
    table = merge_series(observed, at_station, "Hsig", None)
    table = table.dropna(subset=["y_obs", "y_enkf"]).iloc[:-END_TRIM]
    lags = lag_hours(table["time"].values, passes)
    rmse = np.full(len(LAGS), np.nan)
    for i, lag in enumerate(LAGS):
        selected = table[lags == lag]
        if len(selected) >= MIN_PER_LAG:
            rmse[i] = np.sqrt(np.mean((selected["y_enkf"] - selected["y_obs"]) ** 2))
    return rmse


def normalized_mean(
    rmse: dict[str, np.ndarray],
) -> tuple[dict, np.ndarray, np.ndarray, np.ndarray]:
    """Normalize the RMSE by lag 0 and average it over the stations.

    Parameters
    ----------
    rmse : dict of str to numpy.ndarray
        RMSE per lag for each station, from `rmse_per_lag`.

    Returns
    -------
    normalized : dict of str to numpy.ndarray
        RMSE divided by its value at lag 0, for the stations with an RMSE at
        `MIN_LAGS` lags or more.
    mean : numpy.ndarray
        Mean of the normalized RMSE over these stations.
    low, high : numpy.ndarray
        Bounds of the 95 % interval of the mean over `N_BOOTSTRAP`
        resamplings of the stations.
    """
    normalized = {
        station: values / values[0]
        for station, values in rmse.items()
        if np.sum(~np.isnan(values)) >= MIN_LAGS and values[0] > 0
    }
    matrix = np.vstack(list(normalized.values()))
    rng = np.random.default_rng(SEED)
    means = np.empty((N_BOOTSTRAP, len(LAGS)))
    for b in range(N_BOOTSTRAP):
        means[b] = np.nanmean(
            matrix[rng.integers(0, len(matrix), size=len(matrix))], axis=0
        )
    return (
        normalized,
        np.nanmean(matrix, axis=0),
        np.nanpercentile(means, 100 * TAIL, axis=0),
        np.nanpercentile(means, 100 * (1 - TAIL), axis=0),
    )


def station_rmse() -> dict[str, dict[str, np.ndarray]]:
    """Compute the RMSE per lag for the stations of each group in `GROUPS`.

    Returns
    -------
    dict of str to dict of str to numpy.ndarray
        Per group and station with Hm0 observations, the RMSE per lag.
    """
    with xr.open_dataset(ALTIMETRY_FILE) as ds:
        passes = np.sort(ds["time"].values)
    runs = read_runs()
    observations = read_buoy_observations("Hsig")
    rmse = {}
    for group, stations in GROUPS.items():
        rmse[group] = {
            station: rmse_per_lag(
                station, as_published(observations[station]), runs, passes
            )
            for station in stations
            if station in observations
        }
    return rmse


if __name__ == "__main__":
    use_journal_style(font_pt=8, draw_width_in=10, legend_scale=0.75)
    fig = plt.figure(figsize=(10, 3.0))
    grid = fig.add_gridspec(1, 5, width_ratios=[3, 1.3, 0.4, 3, 1.3], wspace=0.3)
    axes = [
        (fig.add_subplot(grid[0, column]), fig.add_subplot(grid[0, column + 1]))
        for column in (0, 3)
    ]
    fig.add_subplot(grid[0, 2]).axis("off")
    for (ax, legend_ax), label, (group, rmse) in zip(
        axes, "ab", station_rmse().items(), strict=True
    ):
        legend_ax.axis("off")
        normalized, mean, low, high = normalized_mean(rmse)
        for i, (station, values) in enumerate(normalized.items()):
            ax.plot(
                LAGS,
                values,
                color=cc.glasbey_category10[i % len(cc.glasbey_category10)],
                linewidth=1,
                label=station,
            )
        ax.fill_between(
            LAGS,
            low,
            high,
            color=cc.cm.glasbey_dark.colors[99],
            alpha=0.9,
            linewidth=0,
            label="95% CI",
        )
        ax.plot(LAGS, mean, color="k", linewidth=1.5, label="Mean")
        ax.axhline(1.0, color="k", linewidth=0.5, linestyle="--")
        ax.set_xlabel("Hours since last satellite passover")
        ax.set_ylabel("Normalized RMSE [-]")
        ax.set_xticks(LAGS)
        ax.set_xlim(LAGS[0], LAGS[-1])
        ax.grid(True, color="lightgrey", linewidth=0.5)
        ax.set_title(group)
        ax.text(
            -0.3, 1.02, f"({label})", transform=ax.transAxes, ha="left", va="bottom"
        )
        legend_ax.legend(
            *ax.get_legend_handles_labels(),
            loc="center left",
            frameon=False,
            borderaxespad=0,
        )
    fig.subplots_adjust(top=0.88)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(
        OUTPUT_DIR / "fig15_rmse_vs_passover_lag.pdf", dpi=300, bbox_inches="tight"
    )

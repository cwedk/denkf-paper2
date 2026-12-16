"""Compute the RMSE of the models at the buoy stations (figure 3 and the text).

RMSE of SWAN-coarse, the DEnKF analysis and SWAN-DCSM against the buoy and
platform observations, per variable and station.

Inputs: the DEnKF run and the SWAN-coarse free run of the dataset, the buoy
observations (preprocessing/cmems_buoy_observations.py) and the observed wind
and SWAN-DCSM (preprocessing/matroos_stations.py).

Output: derived/scorecard_rmse.csv with the RMSE and number of hourly
comparisons n per variable, model and station, for the observations as the
published analysis used them (``counting`` = as_published, see
``denkf_paper2.observations.as_published``) and with every observation
counted once (``counting`` = once).

Comparisons are made at the hourly output times where observation,
SWAN-coarse, DEnKF analysis and DEnKF background all exist; the last 48 of
these are left out (end of the experiment). SWAN-DCSM is compared at all
times where it and the observation exist. Directions (Dir, U_dir) use the
smallest angle between the two directions.

A model-station pair is scored with at least `MIN_COMPARISONS` comparisons,
SWAN-DCSM with more than `MIN_COMPARISONS`, as in the published analysis.

Usage: python preprocessing/scorecard.py
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from denkf_paper2.io import add_wind, read_locations
from denkf_paper2.observations import (
    SWAN_DCSM,
    as_published,
    read_buoy_observations,
    read_swan_dcsm,
    read_wind_observations,
)
from denkf_paper2.paths import DENKF_RUN, FREE_RUN, SCORECARD_FILE

PERIOD = ("2021-12-01 00:00", "2022-03-01 00:00")
END_TRIM = 48  # hourly comparisons left out at the end of the experiment
MIN_COMPARISONS = 10
DIRECTIONS = ("Dir", "U_dir")


def rmse(observed, modelled, quantity: str) -> float:
    """Compute the root-mean-square difference, ignoring NaN.

    Parameters
    ----------
    observed, modelled : array_like
        Values at the same times.
    quantity : str
        SWAN quantity; for the directions in `DIRECTIONS` the smallest angle
        between the two directions is used.

    Returns
    -------
    float
        RMSE, in the unit of the values.
    """
    difference = np.asarray(modelled) - np.asarray(observed)
    if quantity in DIRECTIONS:
        difference = np.minimum(np.abs(difference), 360 - np.abs(difference))
    return float(np.sqrt(np.nanmean(difference**2)))


def read_points(path: Path) -> xr.Dataset:
    """Read SWAN point output without the first time step (not a model time)."""
    return xr.load_dataset(path).isel(Time=slice(1, None))


def station_scores(
    observed: pd.DataFrame,
    models: dict,
    point: int,
    quantity: str,
    dcsm: pd.DataFrame | None,
) -> list[tuple[str, float, int]]:
    """Compute the RMSE of each model at one station.

    Parameters
    ----------
    observed : pandas.DataFrame
        Observations: columns ``time`` and ``y_obs``.
    models : dict of str to xarray.Dataset
        Point output of SWAN-coarse (``y_mod``), the DEnKF analysis
        (``y_enkf``) and background (``y_enkf_fc``).
    point : int
        Index of the station in the point output.
    quantity : str
        SWAN quantity.
    dcsm : pandas.DataFrame or None
        SWAN-DCSM at the station.

    Returns
    -------
    list of tuple
        (model, RMSE, number of comparisons) per model; empty if fewer
        than `MIN_COMPARISONS` comparisons.
    """
    aligned = observed[["time", "y_obs"]]
    for column, ds in models.items():
        aligned = aligned.merge(
            pd.DataFrame(
                {
                    "time": pd.to_datetime(ds.Time.values),
                    column: ds[quantity].isel(Station=point).values,
                }
            ),
            on="time",
        )
    aligned = aligned.dropna(subset=["y_obs", "y_mod", "y_enkf"]).sort_values("time")[
        :-END_TRIM
    ]
    if len(aligned) < MIN_COMPARISONS:
        return []
    scores = [
        (
            "swan_coarse",
            rmse(aligned["y_obs"], aligned["y_mod"], quantity),
            len(aligned),
        ),
        ("denkf", rmse(aligned["y_obs"], aligned["y_enkf"], quantity), len(aligned)),
    ]
    if dcsm is not None:
        paired = observed[["time", "y_obs"]].merge(dcsm, on="time", how="inner")
        if len(paired) > MIN_COMPARISONS:
            scores.append(
                (
                    "swan_dcsm",
                    rmse(paired["y_obs"], paired["y_dcsm"], quantity),
                    len(paired),
                )
            )
    return scores


def main() -> None:
    """Compute the RMSE table for all variables and stations and write it."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path, default=SCORECARD_FILE)
    args = parser.parse_args()

    points = read_locations(DENKF_RUN / "swanModel" / "locations.txt")
    point_of = {name: i for i, name in enumerate(points["name"])}
    free_run = read_points(FREE_RUN / "ens0" / "northsea2d_points_fg_forecast.nc")
    analysis = read_points(DENKF_RUN / "ens0" / "northsea2d_points_fg_analysis.nc")
    background = read_points(DENKF_RUN / "ens0" / "northsea2d_points_fg_forecast.nc")
    free_run, analysis, background = xr.align(
        free_run, analysis, background, join="inner"
    )
    models = {
        "y_mod": add_wind(free_run),
        "y_enkf": add_wind(analysis),
        "y_enkf_fc": add_wind(background),
    }
    buoys = set(read_buoy_observations("Hsig"))

    rows = []
    for quantity in ["Hsig", "Hswell", "Tm02", "TPsmoo", "Tm_10", "Dir", "U", "U_dir"]:
        stations = (
            read_wind_observations(quantity, *PERIOD)
            if quantity in ("U", "U_dir")
            else read_buoy_observations(quantity)
        )
        for station, observed in stations.items():
            if station not in buoys:
                continue
            dcsm = read_swan_dcsm(station, quantity) if quantity in SWAN_DCSM else None
            # the wind files were read once, so only the buoy observations differ
            versions = {
                "as_published": (
                    as_published(observed) if "file_copies" in observed else observed
                ),
                "once": observed,
            }
            for counting, obs in versions.items():
                for model, value, n in station_scores(
                    obs, models, point_of[station], quantity, dcsm
                ):
                    rows.append((quantity, model, station, counting, value, n))

    table = pd.DataFrame(
        rows, columns=["variable", "model", "station", "counting", "rmse", "n"]
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.output, index=False, float_format="%.17g")


if __name__ == "__main__":
    main()

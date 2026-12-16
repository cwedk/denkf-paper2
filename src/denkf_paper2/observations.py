"""Readers for the station observations and the SWAN-DCSM benchmark.

The files are written by the scripts in ``preprocessing/`` from the providers'
downloads: buoy and platform observations (CMEMS,
``observations/cmems_insitu_buoys.nc``), observed wind (Matroos,
``observations/matroos_wind.nc``) and SWAN-DCSM (Matroos,
``benchmark/swan_dcsm_stations.nc``).
"""

import numpy as np
import pandas as pd
import xarray as xr

from denkf_paper2.paths import (
    BUOY_OBSERVATIONS_FILE,
    SWAN_DCSM_FILE,
    WIND_OBSERVATIONS_FILE,
)

# CMEMS variable observed for each SWAN output quantity
OBSERVED = {
    "Hsig": "VHM0",
    "Hswell": "SWHT",
    "Tm02": "VTZA",
    "Tm_10": "VTM10",
    "TPsmoo": "VTPK",
    "Dir": "VMDR",
}
# Observed wind speed U (m/s) and direction U_dir (coming from, degrees)
WIND = {"U": "wind_speed_observed", "U_dir": "wind_direction_observed"}
# SWAN-DCSM variable of each SWAN quantity (HE10: wave height of periods above 10 s)
SWAN_DCSM = {
    "Hsig": "Hm0_swan_dcsm_harmonie",
    "Hswell": "HE10_swan_dcsm_harmonie",
    "TPsmoo": "Tp_swan_dcsm_harmonie",
    "Tm_10": "Tm10_swan_dcsm_harmonie",
    "Dir": "Wdir_swan_dcsm_harmonie",
}
# Station names that differ between the SWAN output and the SWAN-DCSM download
SWAN_DCSM_STATION = {"IJmuidenMunitiestort": "ijmuiden munitiestort 1"}
MISSING = -900  # SWAN-DCSM marks missing values as -999


def read_buoy_observations(
    quantity: str, variable: str | None = None
) -> dict[str, pd.DataFrame]:
    """Read the buoy and platform observations of a SWAN quantity.

    Parameters
    ----------
    quantity : {"Hsig", "Hswell", "Tm02", "Tm_10", "TPsmoo", "Dir"}
        SWAN output quantity.
    variable : str, optional
        Variable of the observation file; by default the one of `quantity`
        in `OBSERVED`.

    Returns
    -------
    dict of str to pandas.DataFrame
        Per station with at least one observation of the quantity, sorted by
        time: columns ``time`` (UTC), ``y_obs`` (m, s or degrees) and
        ``file_copies`` (see `as_published`).
    """
    variable = variable or OBSERVED[quantity]
    with xr.open_dataset(BUOY_OBSERVATIONS_FILE) as ds:
        table = ds[["station", "time", variable, "file_copies"]].to_dataframe()
    table = table.rename(columns={variable: "y_obs"})
    return {
        station: group[["time", "y_obs", "file_copies"]].reset_index(drop=True)
        for station, group in table.groupby("station", sort=False)
        if group["y_obs"].notna().any()
    }


def as_published(observations: pd.DataFrame) -> pd.DataFrame:
    """Repeat the observations of each month by the number of file copies.

    Parameters
    ----------
    observations : pandas.DataFrame
        Observations of one station from `read_buoy_observations`.

    Returns
    -------
    pandas.DataFrame
        The observations of each month repeated ``file_copies`` times, in
        order of the months.

    Notes
    -----
    The download holds two copies of each January and February file (three
    of EurogeulDWE February); the statistics of the article use every copy.
    """
    parts = []
    months = observations["time"].dt.to_period("M")
    for _, month in observations.groupby(months, sort=True):
        parts += [month] * int(month["file_copies"].iloc[0])
    return pd.concat(parts, ignore_index=True)


def read_wind_observations(
    quantity: str, start: str, end: str
) -> dict[str, pd.DataFrame]:
    """Read the observed 10 m wind per station.

    Hours where speed or direction is missing, the speed is negative or the
    direction is outside 0-360 degrees are left out.

    Parameters
    ----------
    quantity : {"U", "U_dir"}
        Wind speed (m/s) or the direction the wind blows from (degrees
        clockwise from north).
    start, end : str
        First and last time, inclusive, e.g. ``"2022-01-15 00:00"``.

    Returns
    -------
    dict of str to pandas.DataFrame
        Per station with observations: columns ``time`` and ``y_obs``.
    """
    with xr.open_dataset(WIND_OBSERVATIONS_FILE) as ds:
        ds = ds.sel(time=slice(start, end)).load()
    speed, direction = ds["wind_speed_observed"], ds["wind_direction_observed"]
    valid = (
        speed.notnull()
        & direction.notnull()
        & (speed >= 0)
        & (direction >= 0)
        & (direction <= 360)
    )
    observations = {}
    for station in ds["station"].values:
        keep = valid.sel(station=station).values
        if keep.any():
            values = ds[WIND[quantity]].sel(station=station).values
            observations[str(station)] = pd.DataFrame(
                {"time": ds["time"].values[keep], "y_obs": values[keep]}
            )
    return observations


def read_swan_dcsm(station: str, quantity: str) -> pd.DataFrame | None:
    """Read the SWAN-DCSM output at a station.

    Parameters
    ----------
    station : str
        Station name as in the SWAN output; names that differ in the
        SWAN-DCSM download are translated with `SWAN_DCSM_STATION`.
    quantity : {"Hsig", "Hswell", "TPsmoo", "Tm_10", "Dir"}
        SWAN output quantity; the SWAN-DCSM variable is given by
        `SWAN_DCSM`.

    Returns
    -------
    pandas.DataFrame or None
        Columns ``time`` and ``y_dcsm``, without the missing hours; None if
        SWAN-DCSM has no output at the station.
    """
    with xr.open_dataset(SWAN_DCSM_FILE) as ds:
        name = SWAN_DCSM_STATION.get(station, station)
        if name not in ds["station"].values:
            return None
        values = ds[SWAN_DCSM[quantity]].sel(station=name).values
        times = ds["time"].values
    values = np.where(values < MISSING, np.nan, values)
    return pd.DataFrame({"time": times, "y_dcsm": values}).dropna()

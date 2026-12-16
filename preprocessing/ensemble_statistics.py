"""Compute the RMSE and ensemble spread of the DEnKF analysis (figures 10-13).

Input: the point output of the DEnKF run (``ens0`` and the members
``ens1``-``ens64``, ``northsea2d_points_fg_analysis.nc``), of the free run,
and ``observations/cmems_insitu_buoys.nc``.

Output, below ``<data_root>/derived/``:

- ``rmse_spread/<quantity>.nc`` (figure 11): per output time, the RMSE of
  the analysis (ens0) over the stations of `STATIONS`, and the ensemble
  spread over all output points.
- ``ensemble_spread_points.nc`` (figure 10): the spread of Hsig and Hswell
  over a slightly different period (see `FIGURE10_TIMES`).
- ``ensemble_stations_analysis.nc`` (figures 12 and 13): the members at the
  stations.

The ensemble spread is the square root of the mean over all output points
(stations and altimeter-track points) of the variance over the members; for
the mean wave direction the variance is the square of the circular standard
deviation.

Notes
-----
The RMSE uses, per station, the times at which the observation and the
three runs (free run, analysis and background) all have output, without
missing values and without the last `END_TRIM` of those rows. The observations
are repeated as in `denkf_paper2.observations.as_published`, which moves the
end of that trim. The stations of `STATIONS` are those of
the validation list with a complete record of the quantity in the period
and at least 20 km from the coast, in the order of the original directory
listing (which only affects rounding).

Usage: python preprocessing/ensemble_statistics.py
"""

import numpy as np
import pandas as pd
import xarray as xr

from denkf_paper2.io import read_locations
from denkf_paper2.observations import as_published, read_buoy_observations
from denkf_paper2.paths import (
    DENKF_RUN,
    ENSEMBLE_SPREAD_FILE,
    ENSEMBLE_STATIONS_FILE,
    RMSE_SPREAD_DIR,
)
from denkf_paper2.plotting.timeseries import (
    END_TRIM,
    merge_series,
    read_runs,
    rmse,
    station_index,
)

MEMBERS = range(1, 65)
STATION_MEMBERS = range(1, 64)  # members drawn in figures 12 and 13
MIN_ROWS = 10  # stations with fewer usable rows are left out
FIGURE11_TIMES = slice(None, -END_TRIM)
FIGURE10_TIMES = slice(1, -24)  # first output time and last 24 left out
UNITS = {
    "Hsig": "m",
    "Tm_10": "s",
    "Tm02": "s",
    "Hswell": "m",
    "Dir": "degree",
    "TPsmoo": "s",
}
# Observed CMEMS variable, where it differs from `denkf_paper2.observations.OBSERVED`
OBSERVED = {"Tm02": "VTM02"}
_ALL = [
    "J61",
    "6300112",
    "6200149",
    "EurogeulDWE",
    "A122",
    "IJmuidenMunitiestort2",
    "K13a3",
    "IJmuidenMunitiestort",
    "K13a",
    "EurogeulE13",
    "L91",
    "Q11",
    "A121",
    "Europlatform3",
    "6200145",
    "F3platform",
    "Europlatform2",
    "6300110",
    "6200127",
    "6200144",
    "6200146",
    "6200130",
    "Q1",
    "K141",
]
_WMO = {"6300112", "6200149", "6200145", "6300110", "6200127", "6200144", "6200146"}
STATIONS = {
    "Hsig": _ALL,
    "Tm_10": ["A122", "L91", "Q11", "Q1"],
    "Tm02": [s for s in _ALL if s != "6200130"],
    "Hswell": [s for s in _ALL if s not in _WMO | {"6200130"}],
    "Dir": ["K13a3", "IJmuidenMunitiestort"],
    "TPsmoo": [s for s in _ALL if s not in _WMO | {"6200130"}],
}
DIRECTION = "Dir"


def station_rmse(quantity: str, runs: dict) -> xr.DataArray:
    """Compute the RMSE of the analysis over the stations per output time.

    Parameters
    ----------
    quantity : str
        SWAN output quantity.
    runs : dict of str to xarray.Dataset
        Point output from `denkf_paper2.plotting.timeseries.read_runs`.

    Returns
    -------
    xarray.DataArray
        RMSE along ``time_rmse``, at every time where at least one station
        has a usable row.
    """
    observations = read_buoy_observations(quantity, OBSERVED.get(quantity))
    usable = []
    for station in STATIONS[quantity]:
        at_station = {
            name: ds.isel(Station=station_index(station)) for name, ds in runs.items()
        }
        merged = merge_series(
            as_published(observations[station]), at_station, quantity, None
        )
        rows = merged.dropna(subset=["y_obs", "y_enkf"]).iloc[:-END_TRIM]
        if len(rows) >= MIN_ROWS:
            usable.append(rows.drop_duplicates("time").set_index("time"))
    times = sorted(set().union(*(rows.index for rows in usable)))
    values = []
    for time in times:
        pairs = [rows.loc[time] for rows in usable if time in rows.index]
        values.append(
            rmse(
                [float(p["y_obs"]) for p in pairs],
                [float(p["y_enkf"]) for p in pairs],
                quantity,
            )
        )
    return xr.DataArray(
        values,
        coords={"time_rmse": pd.DatetimeIndex(times)},
        dims="time_rmse",
        attrs={
            "long_name": "RMSE of the DEnKF analysis (ens0) over the buoy "
            f"stations, {quantity}",
            "units": UNITS[quantity],
        },
    )


def read_members(quantity: str) -> xr.DataArray:
    """Read one quantity of the analysis members at all output points.

    Parameters
    ----------
    quantity : str
        SWAN output quantity.

    Returns
    -------
    xarray.DataArray
        Dimensions ``ensemble`` (members `MEMBERS`), ``Time`` and ``Station``.
    """
    members = []
    for member in MEMBERS:
        path = DENKF_RUN / f"ens{member}" / "northsea2d_points_fg_analysis.nc"
        with xr.open_dataset(path) as ds:
            members.append(ds[quantity].load())
    return xr.concat(members, dim="ensemble")


def circular_variance(directions: np.ndarray) -> np.ndarray:
    """Compute the square of the circular standard deviation along the last axis.

    Parameters
    ----------
    directions : numpy.ndarray
        Directions (degrees).

    Returns
    -------
    numpy.ndarray
        Circular variance (degree**2): ``s**2`` with ``s = sqrt(2 (1 - R))``
        for a mean resultant length ``R > 0.9`` and ``s = sqrt(-2 ln R)``
        otherwise.
    """
    angles = np.deg2rad(np.ascontiguousarray(directions))
    mean_cos = np.cos(angles).mean(axis=-1)
    mean_sin = np.sin(angles).mean(axis=-1)
    length = np.sqrt(mean_cos**2 + mean_sin**2)  # mean resultant length R
    length = np.maximum(length, 1e-10)
    deviation = np.where(
        length > 0.9, np.sqrt(2 * (1 - length)), np.sqrt(-2 * np.log(length))
    )
    return np.rad2deg(deviation) ** 2


def ensemble_spread(members: xr.DataArray) -> xr.DataArray:
    """Compute the spread over the members, averaged over the output points.

    Parameters
    ----------
    members : xarray.DataArray
        From `read_members`.

    Returns
    -------
    xarray.DataArray
        Spread along ``Time``, in the unit of the quantity.
    """
    if members.name == DIRECTION:
        variance = xr.apply_ufunc(
            circular_variance, members, input_core_dims=[["ensemble"]]
        )
    else:
        variance = members.var(dim="ensemble")
    return np.sqrt(variance.mean(dim="Station"))


def write(ds: xr.Dataset, path) -> None:
    """Write a dataset with deflate level 1 for its numeric variables.

    Parameters
    ----------
    ds : xarray.Dataset
        Dataset to write.
    path : Path
        Output file.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    encoding = {
        name: {"zlib": True, "complevel": 1, "shuffle": True}
        for name, variable in ds.data_vars.items()
        if variable.dtype.kind in "iufM"
    }
    ds.to_netcdf(path, encoding=encoding)


def station_members() -> xr.Dataset:
    """Read the members `STATION_MEMBERS` at the station points.

    Returns
    -------
    xarray.Dataset
        All output quantities along ``member``, ``Time`` and ``Station``
        (the station points of ``locations.txt``), with the station ``name``.
    """
    locations = read_locations(DENKF_RUN / "swanModel" / "locations.txt")
    stations = np.flatnonzero(~locations["satellite"].to_numpy())
    members = []
    for member in STATION_MEMBERS:
        path = DENKF_RUN / f"ens{member}" / "northsea2d_points_fg_analysis.nc"
        with xr.open_dataset(path) as ds:
            members.append(ds.isel(Station=stations).load())
    ds = xr.concat(members, dim=pd.Index(STATION_MEMBERS, name="member"))
    ds = ds.assign_coords(name=("Station", locations["name"].to_numpy()[stations]))
    ds.attrs = {
        "source": "daex16 DEnKF run, ens<member>/northsea2d_points_fg_analysis.nc, "
        "station points of swanModel/locations.txt"
    }
    return ds


def main() -> None:
    """Write the RMSE and spread tables, the figure 10 spread and the members."""
    runs = read_runs()
    figure10 = {}
    for quantity in UNITS:
        members = read_members(quantity)
        spread = ensemble_spread(members.isel(Time=FIGURE11_TIMES))
        spread.attrs = {
            "long_name": f"standard deviation of the analysis members, {quantity}",
            "units": UNITS[quantity],
        }
        stations = STATIONS[quantity]
        ds = xr.Dataset(
            {
                "rmse": station_rmse(quantity, runs),
                "spread": spread.rename(Time="time_spread"),
            },
            attrs={"station_count": len(stations), "stations": ", ".join(stations)},
        )
        write(ds, RMSE_SPREAD_DIR / f"{quantity}.nc")
        if quantity in ("Hsig", "Hswell"):
            figure10[quantity] = ensemble_spread(members.isel(Time=FIGURE10_TIMES))
    names = {"Hsig": "significant wave height", "Hswell": "swell wave height"}
    for quantity, spread in figure10.items():
        spread.attrs = {
            "long_name": f"ensemble spread of the {names[quantity]} (analysis), "
            "root of the mean member variance over all output points",
            "units": "m",
        }
    write(
        xr.Dataset(
            figure10,
            attrs={
                "source": "daex16 DEnKF run, ens1-ens64/"
                "northsea2d_points_fg_analysis.nc; first output time and last "
                "24 left out"
            },
        ),
        ENSEMBLE_SPREAD_FILE,
    )
    write(station_members(), ENSEMBLE_STATIONS_FILE)


if __name__ == "__main__":
    main()

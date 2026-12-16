"""Readers for the model and derived files of the paper-2 dataset."""

import re
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

# Output points along the altimeter tracks are named <satellite>_<yyyymmddHHMMSS>_p<n>
SATELLITE_POINT = re.compile(r"^[a-z0-9]+_\d{14}_p\d+$")


def read_table(path: Path, parse_dates: list[str] | None = None) -> pd.DataFrame:
    """Read a CSV table of the dataset.

    Parameters
    ----------
    path : Path
        CSV file.
    parse_dates : list of str, optional
        Columns to read as datetimes.

    Returns
    -------
    pandas.DataFrame
        The table, with the floating-point values exactly as written.

    Notes
    -----
    pandas' default float parser can be off in the last digit; the
    ``round_trip`` parser used here is not.
    """
    return pd.read_csv(path, float_precision="round_trip", parse_dates=parse_dates)


def read_locations(path: Path) -> pd.DataFrame:
    """Read the SWAN output locations (``locations.txt``).

    Parameters
    ----------
    path : Path
        Locations file: one line ``<lon> <lat> # '<name>'`` per output point.

    Returns
    -------
    pandas.DataFrame
        One row per output point, in file order: ``lon`` and ``lat``
        (degrees east and north), ``name``, and ``satellite`` (bool, True
        for the points on altimeter tracks).
    """
    rows = []
    with open(path) as f:
        for line in f:
            coordinates, name = line.split("#", 1)
            lon, lat = coordinates.split()
            rows.append((float(lon), float(lat), name.strip().strip("'")))
    locations = pd.DataFrame(rows, columns=["lon", "lat", "name"])
    locations["satellite"] = locations["name"].str.match(SATELLITE_POINT)
    return locations


def read_bathymetry(
    path: Path, lon_start: float, lat_start: float, step: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Read a SWAN bottom grid (ASCII, three header lines, one row per longitude).

    Parameters
    ----------
    path : Path
        Bottom file.
    lon_start, lat_start : float
        Longitude and latitude of the first grid point (degrees).
    step : float
        Grid spacing (degrees).

    Returns
    -------
    lon, lat : numpy.ndarray
        2-D longitude and latitude (degrees), latitude along the first axis.
    depth : numpy.ndarray
        Depth (m, positive down) on the same grid; land (-999 in the file)
        as NaN.
    """
    depth = np.loadtxt(path, skiprows=3).T
    depth[depth == -999] = np.nan
    lons = np.arange(lon_start, lon_start + depth.shape[1] * step, step)
    lats = np.arange(lat_start, lat_start + depth.shape[0] * step, step)
    lon, lat = np.meshgrid(lons, lats)
    return lon, lat, depth


def read_point_spectra(path: Path, point: int, times) -> xr.DataArray:
    """Read SWAN 1-D energy spectra at one output point.

    Parameters
    ----------
    path : Path
        SWAN spectral output file (NetCDF).
    point : int
        Index of the output point.
    times : datetime-like or sequence of datetime-like
        Output times (UTC).

    Returns
    -------
    xarray.DataArray
        Energy density (m2/Hz) over frequency, at the given times.
    """
    with xr.open_dataset(path) as ds:
        return ds["energy_1d"].isel(points=point).sel(time=times).load()


def read_observed_spectra(path: Path) -> xr.DataArray:
    """Read observed 1-D energy spectra (Rijkswaterstaat).

    Parameters
    ----------
    path : Path
        Spectra of one station (NetCDF), as prepared for the dataset.

    Returns
    -------
    xarray.DataArray
        Energy density, converted from cm2/Hz in the file to m2/Hz.
    """
    with xr.open_dataset(path) as ds:
        return ds["energy_density"].load() / 10_000.0


def read_map(path: Path, time) -> xr.Dataset:
    """Read one time step of a SWAN map output file of the DEnKF run.

    Parameters
    ----------
    path : Path
        Map output file (NetCDF): waves or wind.
    time : datetime-like
        Output time (UTC).

    Returns
    -------
    xarray.Dataset
        The fields at that time, with dimensions (latitude, longitude).

    Notes
    -----
    The forecast files repeat some times; the first occurrence is used. The
    wind files store (time, longitude, latitude), hence the transpose.
    """
    with xr.open_dataset(path) as ds:
        ds = ds.drop_duplicates("time", keep="first").sel(time=time)
        return ds.transpose("latitude", "longitude").load()


def add_wind(ds: xr.Dataset) -> xr.Dataset:
    """Add the wind speed and direction computed from the wind components.

    Parameters
    ----------
    ds : xarray.Dataset
        SWAN point output with the wind components ``X-Windv`` and
        ``Y-Windv`` (m/s, towards east and north).

    Returns
    -------
    xarray.Dataset
        The same dataset (modified in place) with ``U``, the wind speed
        (m/s), and ``U_dir``, the direction the wind blows from (degrees
        clockwise from north, 0-360).
    """
    ds["U"] = np.sqrt(ds["X-Windv"] ** 2 + ds["Y-Windv"] ** 2)
    ds["U_dir"] = (np.rad2deg(np.arctan2(-ds["X-Windv"], -ds["Y-Windv"])) + 360) % 360
    return ds

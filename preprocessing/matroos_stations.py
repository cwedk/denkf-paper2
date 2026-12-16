"""Convert the Matroos station time series of wind and SWAN-DCSM to NetCDF.

Matroos (Rijkswaterstaat/Deltares) series of the observed wind and of
SWAN-DCSM (operational SWAN on the DCSM grid, HARMONIE wind), hourly, as
downloaded (one ``<station>_data.csv`` per station).

Writes observations/matroos_wind.nc and benchmark/swan_dcsm_stations.nc, with
the station names of the download. Values are stored as read; missing
SWAN-DCSM values keep their code (-999).

Usage: python preprocessing/matroos_stations.py <wind folder> <SWAN-DCSM folder>
"""

import argparse
from pathlib import Path

import pandas as pd
import xarray as xr

from denkf_paper2.paths import SWAN_DCSM_FILE, WIND_OBSERVATIONS_FILE

WIND = {
    "wind_speed_observed": {"long_name": "observed wind speed", "units": "m s-1"},
    "wind_direction_observed": {
        "long_name": "observed wind direction (coming from, clockwise from north)",
        "units": "degree",
    },
}
SWAN_DCSM = {
    "Hm0_swan_dcsm_harmonie": {"long_name": "significant wave height", "units": "m"},
    "HE10_swan_dcsm_harmonie": {
        "long_name": "wave height of periods above 10 s",
        "units": "m",
    },
    "Tm10_swan_dcsm_harmonie": {"long_name": "mean wave period Tm-1,0", "units": "s"},
    "Wdir_swan_dcsm_harmonie": {
        "long_name": "mean wave direction (coming from)",
        "units": "degree",
    },
    "Tp_swan_dcsm_harmonie": {"long_name": "peak wave period", "units": "s"},
}


def read_folder(folder: Path, variables: dict, source: str) -> xr.Dataset:
    """Read the series of all stations in a download folder.

    Parameters
    ----------
    folder : Path
        Folder with one ``<station>_data.csv`` per station, all with the
        same times.
    variables : dict of str to dict
        Columns to read and their NetCDF attributes.
    source : str
        Value of the ``source`` attribute.

    Returns
    -------
    xarray.Dataset
        The variables on (station, time), values as read.
    """
    tables = {
        path.name.removesuffix("_data.csv"): pd.read_csv(
            path, index_col=0, parse_dates=True
        )
        for path in sorted(folder.glob("*_data.csv"))
    }
    times = next(iter(tables.values())).index
    assert all(
        table.index.equals(times) for table in tables.values()
    ), "stations with different times"
    ds = xr.Dataset(
        {
            name: (
                ("station", "time"),
                [table[name].to_numpy() for table in tables.values()],
                attrs,
            )
            for name, attrs in variables.items()
        },
        coords={"station": list(tables), "time": times.to_numpy()},
        attrs={"source": source},
    )
    return ds


def write(ds: xr.Dataset, path: Path) -> None:
    """Write a dataset compressed and check that it reads back identically."""
    path.parent.mkdir(parents=True, exist_ok=True)
    ds.to_netcdf(
        path,
        encoding={
            name: {"zlib": True, "complevel": 1, "shuffle": True}
            for name in ds.data_vars
        },
    )
    xr.testing.assert_identical(xr.load_dataset(path), ds)


def main() -> None:
    """Convert the wind and SWAN-DCSM folders given on the command line."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "wind", type=Path, help="folder with <station>_data.csv of the observed wind"
    )
    parser.add_argument(
        "swan_dcsm", type=Path, help="folder with <station>_data.csv of SWAN-DCSM"
    )
    args = parser.parse_args()
    write(
        read_folder(args.wind, WIND, "Matroos, observed wind"), WIND_OBSERVATIONS_FILE
    )
    write(
        read_folder(args.swan_dcsm, SWAN_DCSM, "Matroos, SWAN-DCSM (HARMONIE wind)"),
        SWAN_DCSM_FILE,
    )


if __name__ == "__main__":
    main()

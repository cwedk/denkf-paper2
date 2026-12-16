"""Convert the CMEMS altimeter wave heights to NetCDF and match them to the DEnKF run.

Input: the files of WAVE_GLO_PHY_SWH_L3_NRT_014_001 (datasets
cmems_obs-wave_glo_phy-swh_nrt_<satellite>-l3, product version 6_0),
``global_vavh_l3_rt_<code>_<start>_<end>_<production>.nc``, as downloaded,
in any folder layout below the given folder.

Output:

- ``<data_root>/observations/altimetry_swh.nc``: all records of 1 Dec 2021
  to 1 Mar 2022 within 3 W - 10 E, 51.5 - 61.5 N, with a track number.
- ``<data_root>/observations/altimetry_assimilated.nc``: per altimeter-track
  output point of the DEnKF run (``swanModel/locations.txt``), the record of
  that satellite nearest in time, if within 15 min.

Notes
-----
Some 3-hour windows were delivered more than once (another production
date). The records of all files are kept, so such records occur twice, at
times with different values (up to 0.03 m at the assimilated points). Where
a time occurs twice, the matching takes the record that comes first, so the
result depends on the order in which the files are read. The figures were
made with the files in the order of `FILE_ORDER` (a directory listing);
files that are not in that list are read after them, sorted by name.

Usage: python preprocessing/cmems_altimetry.py <download folder>
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from denkf_paper2.io import read_locations
from denkf_paper2.paths import (
    ALTIMETRY_FILE,
    ASSIMILATED_ALTIMETRY_FILE,
    DENKF_RUN,
)

# Satellite name and file-name code, in the order of the original processing
SATELLITES = {
    "altika": "al",
    "jason3": "j3",
    "sentinel3a": "s3a",
    "sentinel3b": "s3b",
    "saral": "sa",
    "cryosat": "c2",
    "cfosat": "cfo",
    "haiyang2b": "h2b",
}
FILE_ORDER = Path(__file__).with_name("altimetry_file_order.txt")
PERIOD = (np.datetime64("2021-12-01"), np.datetime64("2022-03-01"))
EXTENT = (-3.0, 10.0, 51.5, 61.5)  # lon min, lon max, lat min, lat max (degrees)
TRACK_GAP = pd.Timedelta(minutes=10)
MAX_TIME_DIFFERENCE = np.timedelta64(15, "m")
TYPES = {"satellite": str}
SOURCE = (
    "CMEMS WAVE_GLO_PHY_SWH_L3_NRT_014_001, datasets "
    "cmems_obs-wave_glo_phy-swh_nrt_<satellite>-l3, product version 6_0"
)


def ordered_files(source: Path, code: str) -> list[Path]:
    """List the files of one satellite in the order of the original processing.

    Parameters
    ----------
    source : Path
        Download folder.
    code : str
        Satellite code in the file names.

    Returns
    -------
    list of Path
        Files in `FILE_ORDER`, in that order, then the other files sorted
        by name.
    """
    found = {f.name: f for f in source.rglob(f"global_vavh_l3_rt_{code}_*.nc")}
    order = FILE_ORDER.read_text().split()
    listed = [found.pop(name) for name in order if name in found]
    return listed + [found[name] for name in sorted(found)]


def read_tracks(source: Path) -> pd.DataFrame:
    """Read the altimeter records within `PERIOD` and `EXTENT`.

    Parameters
    ----------
    source : Path
        Download folder.

    Returns
    -------
    pandas.DataFrame
        One row per record, in file order: ``time``, ``longitude``
        (degrees east, -180 to 180), ``latitude``, ``VAVH`` (m),
        ``satellite`` and ``track_id``.
    """
    parts = []
    for satellite, code in SATELLITES.items():
        for path in ordered_files(source, code):
            with xr.open_dataset(path) as ds:
                parts.append(
                    pd.DataFrame(
                        {
                            "time": ds["time"].values,
                            "longitude": ds["longitude"].values,
                            "latitude": ds["latitude"].values,
                            "VAVH": ds["VAVH"].values,
                            "satellite": satellite,
                        }
                    )
                )
    tracks = pd.concat(parts, ignore_index=True)
    tracks = tracks[(tracks["time"] >= PERIOD[0]) & (tracks["time"] <= PERIOD[1])]
    tracks["longitude"] = tracks["longitude"].where(
        tracks["longitude"] <= 180, tracks["longitude"] - 360
    )
    lon_min, lon_max, lat_min, lat_max = EXTENT
    inside = tracks["longitude"].between(lon_min, lon_max) & tracks["latitude"].between(
        lat_min, lat_max
    )
    tracks = tracks[inside].reset_index(drop=True)
    gap = tracks["time"].diff()
    tracks["track_id"] = ((gap > TRACK_GAP) | gap.isna()).cumsum()
    return tracks


def match_output_points(tracks: pd.DataFrame) -> pd.DataFrame:
    """Match the altimeter-track output points of the DEnKF run to the records.

    Parameters
    ----------
    tracks : pandas.DataFrame
        Records from `read_tracks`.

    Returns
    -------
    pandas.DataFrame
        Per output point with a record within `MAX_TIME_DIFFERENCE`, in the
        order of ``locations.txt``, the record of the same satellite nearest
        to the time in the point name (``<code>_<YYYYmmddHHMMSS>_p<n>``).
    """
    satellite_of = {code: satellite for satellite, code in SATELLITES.items()}
    by_satellite = dict(tuple(tracks.groupby("satellite", sort=False)))
    locations = read_locations(DENKF_RUN / "swanModel" / "locations.txt")
    matched = []  # row labels of `tracks`
    for name in locations.loc[locations["satellite"], "name"]:
        code, stamp, _ = name.split("_")
        records = by_satellite[satellite_of[code]]
        target = np.datetime64(pd.to_datetime(stamp, format="%Y%m%d%H%M%S"))
        difference = np.abs(records["time"].values - target)
        nearest = difference.argmin()
        if difference[nearest] <= MAX_TIME_DIFFERENCE:
            matched.append(records.index[nearest])
    return tracks.loc[matched].reset_index(drop=True)


def to_dataset(records: pd.DataFrame, **attrs) -> xr.Dataset:
    """Store altimeter records as a NetCDF dataset along ``record``.

    Parameters
    ----------
    records : pandas.DataFrame
        Records from `read_tracks` or `match_output_points`.
    **attrs
        Global attributes in addition to ``source``.

    Returns
    -------
    xarray.Dataset
        One variable per column.
    """
    variables = {
        "time": {"long_name": "measurement time"},
        "longitude": {"units": "degrees_east"},
        "latitude": {"units": "degrees_north"},
        "VAVH": {"long_name": "significant wave height (filtered)", "units": "m"},
        "satellite": {},
        "track_id": {
            "long_name": "track number: a new track starts after a gap of more "
            "than 10 min"
        },
    }
    return xr.Dataset(
        {
            name: ("record", records[name].to_numpy(dtype=TYPES.get(name)), info)
            for name, info in variables.items()
            if name in records
        },
        attrs={"source": SOURCE, **attrs},
    )


def write(ds: xr.Dataset, path: Path) -> None:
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


def main() -> None:
    """Write the track records and the records at the DEnKF output points."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("source", type=Path, help="download folder")
    args = parser.parse_args()
    tracks = read_tracks(args.source)
    write(
        to_dataset(
            tracks,
            comment="records in the order of the original processing, "
            "not sorted by time",
        ),
        ALTIMETRY_FILE,
    )
    matched = match_output_points(tracks)
    write(to_dataset(matched.drop(columns="track_id")), ASSIMILATED_ALTIMETRY_FILE)


if __name__ == "__main__":
    main()

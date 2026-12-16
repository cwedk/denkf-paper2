"""Convert the CMEMS in-situ wave observations at the validation stations to NetCDF.

Wave observations at the 24 validation buoys and platforms, 2021-12-01 to
2022-03-01, as one file.

Input: the monthly files of INSITU_GLO_PHYBGCWAV_DISCRETE_MYNRT_013_030
(cmems_obs-ins_glo_phybgcwav_mynrt_na_irr_202311, monthly/MO/<YYYYMM>/
*_TS_MO_<station>_<YYYYMM>.nc), as downloaded.
Output: <data_root>/observations/cmems_insitu_buoys.nc, one record per
station and time, sorted by station and time.

Values are taken at the first DEPTH level. Hm0 is VHM0, or VAVH for the
station-months whose file has no VHM0 (``hm0_source``). Tm02 is stored
twice, with the order of preference of the figures that use it: ``VTZA``
(VTZA, else VTZM, else VTM02; time series and scorecard) and ``VTM02``
(VTM02, else VTZA, else VTZM; figure 11). They differ at A122, L91, Q1
and Q11, which have both VTM02 and VTZA.

Note: the January and February folders hold a second copy of every file
(``*_(1).nc``; EurogeulDWE February also ``*_(2).nc``). For the stations here
the copies are byte-identical (checked below) and are read once; their number
is kept in ``file_copies``, because the statistics of the article use every
copy, see ``denkf_paper2.observations.as_published``.

Usage: python preprocessing/cmems_buoy_observations.py <monthly/MO folder>
"""

import argparse
import filecmp
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from denkf_paper2.paths import BUOY_OBSERVATIONS_FILE

MONTHS = ("202112", "202201", "202202")
PERIOD = (np.datetime64("2021-12-01T00:00"), np.datetime64("2022-03-01T00:00"))
STATIONS = [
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
# Output variable: CMEMS variables in order of preference
VARIABLES = {
    "VHM0": ["VHM0", "VAVH"],
    "SWHT": ["SWHT"],
    "VTZA": ["VTZA", "VTZM", "VTM02"],
    "VTM02": ["VTM02", "VTZA", "VTZM"],
    "VTM10": ["VTM10"],
    "VTPK": ["VTPK"],
    "VMDR": ["VMDR"],
}


def read_station_month(path: Path) -> tuple[dict, dict]:
    """Read the wave variables of one monthly station file.

    Parameters
    ----------
    path : Path
        Monthly file ``*_TS_MO_<station>_<YYYYMM>.nc``.

    Returns
    -------
    columns : dict of str to numpy.ndarray
        ``time`` (UTC), one array per output variable of `VARIABLES` (NaN if
        the file has none of its CMEMS variables) and ``hm0_source``.
    attrs : dict of str to dict
        ``standard_name`` and ``units`` of each output variable found.
    """
    with xr.open_dataset(path) as ds:
        n = ds.sizes["TIME"]
        columns = {"time": ds["TIME"].values}
        attrs = {}
        for name, candidates in VARIABLES.items():
            source = next((v for v in candidates if v in ds), None)
            columns[name] = (
                ds[source].isel(DEPTH=0).values.astype("f8")
                if source
                else np.full(n, np.nan)
            )
            if name == "VHM0":
                columns["hm0_source"] = np.full(n, candidates.index(source), "i1")
            if source:
                attrs[name] = {
                    k: ds[source].attrs[k]
                    for k in ("standard_name", "units")
                    if k in ds[source].attrs
                }
    return columns, attrs


def main() -> None:
    """Read the monthly files of all stations and write one NetCDF file."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("source", type=Path, help="the monthly/MO folder")
    args = parser.parse_args()

    tables, attrs = [], {}
    for station in STATIONS:
        for month in MONTHS:
            [path] = sorted(args.source.glob(f"{month}/*_TS_MO_{station}_{month}.nc"))
            copies = sorted(path.parent.glob(path.stem + "_(*).nc"))
            assert all(
                filecmp.cmp(path, copy, shallow=False) for copy in copies
            ), copies
            columns, file_attrs = read_station_month(path)
            columns["file_copies"] = np.full(
                len(columns["time"]), 1 + len(copies), "i1"
            )
            assert (
                pd.DatetimeIndex(columns["time"]).strftime("%Y%m") == month
            ).all(), path
            columns["station"] = np.full(len(columns["time"]), station, dtype=object)
            tables.append(columns)
            for name, a in file_attrs.items():
                attrs.setdefault(name, a)
    records = pd.DataFrame(
        {k: np.concatenate([t[k] for t in tables]) for k in ["station", *tables[0]]}
    )
    records = records[(records["time"] >= PERIOD[0]) & (records["time"] <= PERIOD[1])]
    records = records.sort_values(["station", "time"], kind="stable").reset_index(
        drop=True
    )

    ds = xr.Dataset.from_dataframe(records.rename_axis("record"))
    ds["station"] = ds["station"].astype(str)
    for name, a in attrs.items():
        ds[name].attrs.update(a)
    ds["hm0_source"].attrs = {
        "long_name": "CMEMS variable of VHM0",
        "flag_values": np.array([0, 1], "i1"),
        "flag_meanings": "VHM0 VAVH",
    }
    ds["VTZA"].attrs["comment"] = "VTZA, else VTZM, else VTM02"
    ds["VTM02"].attrs["comment"] = "VTM02, else VTZA, else VTZM"
    ds["file_copies"].attrs = {
        "long_name": "number of identical copies of the record's monthly file "
        "in the download (read by the original figure scripts)"
    }
    ds.attrs = {
        "title": "Wave observations at the validation stations, "
        "2021-12-01 to 2022-03-01",
        "source": "CMEMS INSITU_GLO_PHYBGCWAV_DISCRETE_MYNRT_013_030, "
        "cmems_obs-ins_glo_phybgcwav_mynrt_na_irr_202311, monthly files",
        "comment": "first DEPTH level; one record per station and time",
    }
    BUOY_OBSERVATIONS_FILE.parent.mkdir(parents=True, exist_ok=True)
    encoding = {
        v: {"zlib": True, "complevel": 1, "shuffle": True}
        for v in ds.data_vars
        if ds[v].dtype.kind in "fi"
    }
    ds.to_netcdf(BUOY_OBSERVATIONS_FILE, encoding=encoding)


if __name__ == "__main__":
    main()

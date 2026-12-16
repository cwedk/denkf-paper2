"""Convert the Rijkswaterstaat 1-D wave spectra (Czz10) of two stations to NetCDF.

Input: the spectra as delivered by Rijkswaterstaat, one folder per year
(``spectra.2021/``, ``spectra.2022/``), with per station an archive
``Czz10.tgz`` of daily text files ``Czz10/YYYY_MM_DD``. Each line holds one
10-minute spectrum::

    DD-MM-YY HH:MM:SS > e1,e2,...,eN/10

with the energy density in cm2/Hz at the frequencies `FREQUENCIES`
(the trailing ``/10`` is part of the file format, not a scale factor).

Output: ``<data_root>/observations/rws_spectra_1d/<station>.nc`` for A121
and IJmuiden Munitiestort (IJMM1), 2021-12-01 to 2022-03-01 (UTC).

Notes
-----
The files give the time in MET (UTC+1); it is converted to UTC here. Lines
with fewer than ``len(FREQUENCIES)`` values are skipped and further values
are dropped. Where a time occurs more than once, the spectrum that comes
first after sorting by time is kept.

Usage: python preprocessing/rws_spectra.py <folder with spectra.2021 and spectra.2022>
"""

import argparse
import re
import tarfile
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from denkf_paper2.paths import RWS_SPECTRA_DIR

STATIONS = ["A121", "IJMM1"]
YEARS = ["spectra.2021", "spectra.2022"]
PERIOD = slice("2021-12-01", "2022-03-01")
MET_TO_UTC = pd.Timedelta(hours=-1)
FREQUENCIES = np.array(
    [0.0025, *np.round(np.arange(0.01, 0.505, 0.01), 2)], dtype=np.float32
)  # Hz
LINE = re.compile(r"(\d{2}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})\s*>\s*([\d,]+?)(?:/\d+)?$")


def read_archive(path: Path) -> tuple[list, list]:
    """Read the spectra of one ``Czz10.tgz`` archive.

    Parameters
    ----------
    path : Path
        Archive of daily text files.

    Returns
    -------
    times : list of pandas.Timestamp
        Times as in the files (MET).
    spectra : list of numpy.ndarray
        Energy density (cm2/Hz) at `FREQUENCIES`.
    """
    times, spectra = [], []
    with tarfile.open(path) as archive:
        members = sorted(
            (m for m in archive.getmembers() if m.isfile()), key=lambda m: m.name
        )
        for member in members:
            for line in archive.extractfile(member).read().decode().splitlines():
                match = LINE.match(line.strip())
                if match is None:
                    continue
                values = np.array(match.group(2).split(","), dtype=float)
                if len(values) < len(FREQUENCIES):
                    continue
                times.append(pd.to_datetime(match.group(1), format="%d-%m-%y %H:%M:%S"))
                spectra.append(values[: len(FREQUENCIES)])
    return times, spectra


def station_spectra(source: Path, station: str) -> xr.Dataset:
    """Read the spectra of a station from all years and convert the time to UTC.

    Parameters
    ----------
    source : Path
        Folder with the year folders.
    station : str
        Station folder name.

    Returns
    -------
    xarray.Dataset
        ``energy_density`` (cm2/Hz, float32) on (time, frequency), time in
        UTC within `PERIOD`.
    """
    times, spectra = [], []
    for year in YEARS:
        archive_times, archive_spectra = read_archive(
            source / year / station / "Czz10.tgz"
        )
        times += archive_times
        spectra += archive_spectra
    times = pd.DatetimeIndex(times)
    order = np.argsort(times)
    times, spectra = times[order], np.array(spectra)[order]
    _, first = np.unique(times, return_index=True)
    energy = xr.DataArray(
        spectra[first].astype(np.float32),
        dims=["time", "frequency"],
        coords={"time": times[first] + MET_TO_UTC, "frequency": FREQUENCIES},
        attrs={"long_name": "wave energy density", "units": "cm2 Hz-1"},
    )
    ds = energy.to_dataset(name="energy_density").sel(time=PERIOD)
    ds["frequency"].attrs = {"long_name": "frequency", "units": "Hz"}
    ds["time"].attrs = {"long_name": "time (UTC)"}
    ds.attrs = {
        "station": station,
        "source": "Rijkswaterstaat, Czz10 spectra",
        "comment": "time converted from MET (UTC+1) to UTC",
    }
    return ds


def main() -> None:
    """Convert the spectra of `STATIONS` and write one file per station."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "source", type=Path, help="folder with spectra.2021 and spectra.2022"
    )
    args = parser.parse_args()
    RWS_SPECTRA_DIR.mkdir(parents=True, exist_ok=True)
    for station in STATIONS:
        ds = station_spectra(args.source, station)
        ds.to_netcdf(
            RWS_SPECTRA_DIR / f"{station}.nc",
            encoding={
                "energy_density": {"zlib": True, "complevel": 1, "shuffle": True}
            },
        )


if __name__ == "__main__":
    main()

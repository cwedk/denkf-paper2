"""Compute the innovations of the assimilated altimeter observations.

Innovation = observed significant wave height minus the DEnKF background
(ens0 forecast map, ``hs``) at the grid point and output time nearest to
the observation.

Input: ``observations/altimetry_assimilated.nc`` (from
``cmems_altimetry.py``) and ``model/daex16_denkf/ens0/northsea2d_fg_map_forecast.nc``.
Output: ``<data_root>/derived/satellite_innovations.csv``, one row per
observation: time, longitude, latitude, observation, model, innovation (m).

Notes
-----
The first map of the forecast file is the initial state and is left out.

Usage: python preprocessing/satellite_innovations.py
"""

import pandas as pd
import xarray as xr

from denkf_paper2.paths import ASSIMILATED_ALTIMETRY_FILE, DENKF_RUN, INNOVATIONS_FILE


def innovations() -> pd.DataFrame:
    """Compute the innovation of every assimilated altimeter observation.

    Returns
    -------
    pandas.DataFrame
        Columns ``time``, ``longitude``, ``latitude``, ``observation``,
        ``model`` and ``innovation`` (m), in the order of the observations.
    """
    observed = xr.load_dataset(ASSIMILATED_ALTIMETRY_FILE)
    with xr.open_dataset(DENKF_RUN / "ens0" / "northsea2d_fg_map_forecast.nc") as ds:
        background = ds["hs"].isel(time=slice(1, None))
        model = background.sel(
            time=observed["time"],
            longitude=observed["longitude"],
            latitude=observed["latitude"],
            method="nearest",
        ).values.astype("float64")
    table = pd.DataFrame(
        {
            "time": observed["time"].values,
            "longitude": observed["longitude"].values,
            "latitude": observed["latitude"].values,
            "observation": observed["VAVH"].values,
            "model": model,
        }
    )
    table["innovation"] = table["observation"] - table["model"]
    return table


if __name__ == "__main__":
    INNOVATIONS_FILE.parent.mkdir(parents=True, exist_ok=True)
    innovations().to_csv(INNOVATIONS_FILE, index=False)

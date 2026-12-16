"""Locations of the paper-2 dataset and of the figure output.

The data root and output directory are read from ``config.toml`` in the
repository root (see ``config.example.toml``). Below the data root the
layout is that of the published dataset (see README.md).
"""

import tomllib
from pathlib import Path

REPOSITORY = Path(__file__).resolve().parents[2]

with open(REPOSITORY / "config.toml", "rb") as f:
    _config = tomllib.load(f)

DATA_ROOT = Path(_config["data_root"]).expanduser()
OUTPUT_DIR = Path(_config.get("output_dir", REPOSITORY / "output")).expanduser()
FONT_FILE = _config.get("font_file")

MODEL_DIR = DATA_ROOT / "model"
DENKF_RUN = MODEL_DIR / "daex16_denkf"
FREE_RUN = MODEL_DIR / "daex07_free_run"

OBSERVATIONS_DIR = DATA_ROOT / "observations"
DERIVED_DIR = DATA_ROOT / "derived"

SCORECARD_FILE = DERIVED_DIR / "scorecard_rmse.csv"
RMSE_SPREAD_DIR = DERIVED_DIR / "rmse_spread"
ALTIMETRY_FILE = OBSERVATIONS_DIR / "altimetry_swh.nc"
RWS_SPECTRA_DIR = OBSERVATIONS_DIR / "rws_spectra_1d"
ASSIMILATED_ALTIMETRY_FILE = OBSERVATIONS_DIR / "altimetry_assimilated.nc"
INNOVATIONS_FILE = DERIVED_DIR / "satellite_innovations.csv"
BUOY_OBSERVATIONS_FILE = OBSERVATIONS_DIR / "cmems_insitu_buoys.nc"
WIND_OBSERVATIONS_FILE = OBSERVATIONS_DIR / "matroos_wind.nc"
SWAN_DCSM_FILE = DATA_ROOT / "benchmark" / "swan_dcsm_stations.nc"
ENSEMBLE_STATIONS_FILE = DERIVED_DIR / "ensemble_stations_analysis.nc"
ENSEMBLE_SPREAD_FILE = DERIVED_DIR / "ensemble_spread_points.nc"

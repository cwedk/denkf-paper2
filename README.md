# denkf_paper2

Code for the figures of

> de Korte et al. (2026), Ocean Dynamics 76:102, https://doi.org/10.1007/s10236-026-01858-9

Each figure of the article is drawn by one script in `figures/`. The input
is the model output of the dataset that accompanies the article, and
observations obtained from their providers. The scripts in `preprocessing/`
convert those observations and compute the derived statistics from both.

## Installation

The published figures are reproduced exactly with the versions in
`environment.yml`. The same versions are pinned in `pyproject.toml`. Python
3.11 or 3.12 is required.

```
conda env create -f environment.yml
conda activate denkf_paper2
pip install -e . --no-deps
cp config.example.toml config.toml   # then set data_root and output_dir
```

## Data

- Model output (SWAN-coarse free run, DEnKF ensemble): the dataset that
  accompanies the article on 4TU.ResearchData. Its files are zip archives.
  Unpack them all into one folder and set `data_root` to that folder.
- Obtained from their providers and converted by `preprocessing/`:
  - wave observations at buoys and platforms: Copernicus Marine Service,
    INSITU_GLO_PHYBGCWAV_DISCRETE_MYNRT_013_030
  - altimeter significant wave height: Copernicus Marine Service,
    WAVE_GLO_PHY_SWH_L3_NRT_014_001
  - 1-D wave spectra at A121 and IJmuiden Munitiestort: Rijkswaterstaat
  - observed wind and the SWAN-DCSM benchmark at the stations: Matroos
    (Rijkswaterstaat).

## Layout

```
figures/          one script per figure: figNN_<content>.py
preprocessing/    conversion of the observations, derived statistics
src/denkf_paper2/ shared code: dataset paths, readers, plotting
pyproject.toml    package, pinned dependencies, black and ruff settings
environment.yml   conda environment of the published figures
```

Run a figure script from the repository root, e.g.
`python figures/fig04_timeseries_a121.py`. The PDF is written to `output_dir`.

## Preprocessing

Run once, in this order, after setting `data_root` in `config.toml`:

```
python preprocessing/cmems_buoy_observations.py <CMEMS INSITU_GLO_PHYBGCWAV_DISCRETE_MYNRT_013_030 monthly/MO folder>
python preprocessing/cmems_altimetry.py <CMEMS WAVE_GLO_PHY_SWH_L3_NRT_014_001 download folder>
python preprocessing/rws_spectra.py <Rijkswaterstaat folder with spectra.2021 and spectra.2022>
python preprocessing/matroos_stations.py <Matroos wind folder> <Matroos SWAN-DCSM folder>
python preprocessing/scorecard.py
python preprocessing/satellite_innovations.py
python preprocessing/ensemble_statistics.py
```

| script | writes (below `data_root`) | figures |
|--------|----------------------------|---------|
| `cmems_buoy_observations.py` | `observations/cmems_insitu_buoys.nc` | 3-5, 10-13, 15 |
| `cmems_altimetry.py` | `observations/altimetry_swh.nc`, `observations/altimetry_assimilated.nc` | 1, 5, 7, 9, 12-15 |
| `rws_spectra.py` | `observations/rws_spectra_1d/{A121,IJMM1}.nc` | 6, 8 |
| `matroos_stations.py` | `observations/matroos_wind.nc`, `benchmark/swan_dcsm_stations.nc` | 3-5, 12, 13 |
| `scorecard.py` | `derived/scorecard_rmse.csv` | 3 |
| `satellite_innovations.py` | `derived/satellite_innovations.csv` | 7, 9, 14 |
| `ensemble_statistics.py` | `derived/rmse_spread/*.nc`, `derived/ensemble_spread_points.nc`, `derived/ensemble_stations_analysis.nc` | 4, 5, 10-13 |

`ensemble_statistics.py` reads the point output of all 64 members
(about 5 min, 15 GB of memory).

The altimeter download holds some 3-hour windows twice (two production
dates, values up to 0.03 m apart). Which of the two records is matched to an
assimilated point depends on the order in which the files are read.
`preprocessing/altimetry_file_order.txt` gives the order of the original
analysis, so that the published values are reproduced.

# CL61

Analysis of Vaisala CL61 ceilometer data from four sites (Vehmasmäki,
Hyytiälä, Kenttärova, Lindenberg): instrument status, background noise,
temperature-dependent instrumental background, cloud and Rayleigh
calibration, and corrected depolarisation products with uncertainties.

## Reference

This code produces the results of:

Le, V., O'Connor, E. J., Filioglou, M., and Vakkari, V.: Operational
performance of the Vaisala CL61 ceilometer for atmospheric profiling,
Atmos. Meas. Tech., 19, 4923–4941,
<https://doi.org/10.5194/amt-19-4923-2026>, 2026.

```bibtex
@article{le2026cl61,
  author  = {Le, Viet and O'Connor, Ewan J. and Filioglou, Maria and Vakkari, Ville},
  title   = {Operational performance of the {Vaisala} {CL61} ceilometer for atmospheric profiling},
  journal = {Atmospheric Measurement Techniques},
  volume  = {19},
  number  = {14},
  pages   = {4923--4941},
  year    = {2026},
  doi     = {10.5194/amt-19-4923-2026},
  url     = {https://amt.copernicus.org/articles/19/4923/2026/}
}
```

## Installation

```bash
pip install -e .            # add [hitran] for the exploratory HITRAN script
```

## Data

The raw and processed data are not in the repository. All paths are derived
from one data root, by default `/media/viet/CL61`; set another with

```bash
export CL61_DATA_ROOT=/path/to/CL61
```

The expected layout is documented in [src/cl61/config.py](src/cl61/config.py).
Figures are written to `$CL61_DATA_ROOT/img/`.

Small version-controlled inputs live in [data/](data/):
- `rayleigh_calibration_factors.csv`: results of the Rayleigh calibration
- `fmi/`: FMI weather observations (Kuopio Savilahti) for the window-condition
  figures; not included, see [Manuscript figures](#manuscript-figures)
- `hitran/`: HITRAN water-vapour lines around 910 nm

## Repository layout

```
src/cl61/                 library
├── config.py             data paths, sites, time zones, firmware periods
├── io.py                 readers for the CSV archives and raw netCDF files
├── plotting.py           panel labels, firmware shading, figure saving
├── wavelet.py            SWT denoising of profiles
├── noise.py              detection of signal-free range gates
├── near_range.py         removal of laser-temperature oscillations (STFT)
├── retrieval.py          molecular scattering, Klett inversion, depolarisation
├── products.py           instrument-corrected products with uncertainties
├── calibration/
│   ├── merge.py          merge raw files of each calibration period
│   ├── temperature.py    temperature-binned instrumental reference
│   ├── cloud.py          liquid-cloud calibration
│   └── rayleigh.py       Rayleigh calibration (all cases in CASES)
└── fetch/
    ├── cloudnet.py       download from the Cloudnet API
    └── processing.py     on-the-fly processing into daily CSV archives

scripts/                  one script per figure group, run in order
├── 00_fetch/
├── 01_instrument_status/
├── 02_background_noise/
├── 03_instrumental_calibration/
├── 04_absolute_calibration/
├── 05_corrected_products/
└── exploratory/          unfinished or non-running analyses, kept for reference
```

The scripts use `# %%` cells and can be run as a whole
(`python scripts/02_background_noise/solar_background_compare.py`) or cell
by cell in VS Code / Jupyter.

## Workflow

1. **Download**: `scripts/00_fetch/`. The per-site CSV archives
   (`Diag`, `Noise`, `Integration`, `sw`, `Cloud`) are made with
   `cl61.fetch.processing.fetch_processing` / `fetch_attrs`; see the module
   docstring for the calls.
2. **Instrumental calibration**: `merge_calibration.py`, then
   `build_calibration_reference.py` (writes `calibration/result/<site>/`).
3. **Cloud calibration**: `cloud_calibration.py` (writes
   `cloud_calibration/*.csv`) before `calibration_factor_timeseries.py`.
4. Every other script only reads data and writes figures.

## Manuscript figures

The figures of the main manuscript, the script that makes each of them and
what has to be run first (supplement figures: [below](#supplement-figures)).
Scripts are in [scripts/](scripts/) and write to `$CL61_DATA_ROOT/img/`.

| Figure (`img/`) | Script | Run first |
|---|---|---|
| `20240328_bk_noise.png` | `02_background_noise/background_noise_case.py` | – |
| `solar_example.png` | `02_background_noise/solar_background_example.py` | `build_calibration_reference.py` |
| `bk_ts.png` | `02_background_noise/background_noise_timeseries.py` | – |
| `bk_laser.png` | `02_background_noise/background_noise_timeseries.py` | – |
| `calibration_all_combined.png` | `03_instrumental_calibration/calibration_reference_profiles.py` | `merge_calibration.py` |
| `calibration_1k_combined.png` | `03_instrumental_calibration/calibration_reference_profiles.py` | `merge_calibration.py` |
| `calibration_temperature_vehmasmaki_overtime.png` | `03_instrumental_calibration/calibration_stability_vehmasmaki.py` | `merge_calibration.py` |
| `calibration_factor_ts.png` | `04_absolute_calibration/calibration_factor_timeseries.py` | `cloud_calibration.py` |
| `studycase_depo_corrected_profile.png` | `05_corrected_products/corrected_depolarisation.py` | `build_calibration_reference.py` |
| `studycase_depo_corrected.png` | `05_corrected_products/corrected_depolarisation.py` | `build_calibration_reference.py` |
| `window_condition_study_case_vehmasmaki.png` | `01_instrument_status/window_condition.py` | FMI weather file, see below |

To make all of them from a complete data root:

```bash
export CL61_DATA_ROOT=/path/to/CL61
python scripts/03_instrumental_calibration/merge_calibration.py
python scripts/03_instrumental_calibration/build_calibration_reference.py
python scripts/04_absolute_calibration/cloud_calibration.py

python scripts/01_instrument_status/window_condition.py
python scripts/02_background_noise/background_noise_case.py
python scripts/02_background_noise/solar_background_example.py
python scripts/02_background_noise/background_noise_timeseries.py
python scripts/03_instrumental_calibration/calibration_reference_profiles.py
python scripts/03_instrumental_calibration/calibration_stability_vehmasmaki.py
python scripts/04_absolute_calibration/calibration_factor_timeseries.py
python scripts/05_corrected_products/corrected_depolarisation.py
```

Notes:
- `calibration_{all,1k}_combined.png` are the Vehmasmäki, Hyytiälä and
  Kenttärova figures (`calibration_{all,1k}_<site>.png`) side by side; the
  script writes both the per-site and the combined figures.
- The published Vehmasmäki instrumental reference uses four calibration
  periods: 2023-06-16, 2024-04-11, 2024-05-28 and 2024-10-22 (not
  2024-11-27).
- `calibration_factor_ts.png` reads the Rayleigh factors from
  [data/rayleigh_calibration_factors.csv](data/rayleigh_calibration_factors.csv);
  `04_absolute_calibration/rayleigh_calibration.py` recomputes them.
- `window_condition_study_case_vehmasmaki.png` needs the air temperature
  at the FMI station Kuopio Savilahti on 19 May 2023, as
  `data/fmi/kuopio_savilahti_20230519.csv` (CSV download from
  <https://en.ilmatieteenlaitos.fi/download-observations>, with the columns
  `Year`, `Month`, `Day`, `Time [UTC]` and `Air temperature [°C]`).

## Supplement figures

The figures of the supplement, in the same form as above.

| Figure (`img/`) | Script | Run first |
|---|---|---|
| `overlap_function.png` | `01_instrument_status/overlap_function.py` | – |
| `window_condition_vehmasmaki.png` | `01_instrument_status/window_condition.py` | FMI weather file, see above |
| `solar_compare.png` | `02_background_noise/solar_background_compare.py` | – |
| `calibration_all_no_range_combined.png` | `03_instrumental_calibration/calibration_reference_profiles.py` | `merge_calibration.py` |
| `calibration_1k_no_range_combined.png` | `03_instrumental_calibration/calibration_reference_profiles.py` | `merge_calibration.py` |
| `calibration_fft.png` | `03_instrumental_calibration/laser_temperature_fft.py` | `merge_calibration.py` |
| `cloud_calibration_vehmasmaki.png` | `04_absolute_calibration/cloud_calibration.py` | – |
| `cloud_calibration_hyytiala.png` | `04_absolute_calibration/cloud_calibration.py` | – |
| `cloud_calibration_kenttarova.png` | `04_absolute_calibration/cloud_calibration.py` | – |
| `cloud_calibration_lindenberg.png` | `04_absolute_calibration/cloud_calibration.py` | – |
| `aerosol_noise_lindenberg.png` | `04_absolute_calibration/laser_power_aerosol_case.py` | – |
| `studycase_lindenberg_corrected.png` | `04_absolute_calibration/laser_power_cloud_case.py` | – |
| `corrected_instrumental_profiles.png` | `05_corrected_products/corrected_instrumental_background.py` | `build_calibration_reference.py` |
| `studycase_depo_corrected_profile_avg.png` | `05_corrected_products/corrected_depolarisation.py` | `build_calibration_reference.py` |

To make all of them (after the three preparation scripts above, which also
write the four `cloud_calibration_<site>.png`):

```bash
python scripts/01_instrument_status/overlap_function.py
python scripts/01_instrument_status/window_condition.py
python scripts/02_background_noise/solar_background_compare.py
python scripts/03_instrumental_calibration/calibration_reference_profiles.py
python scripts/03_instrumental_calibration/laser_temperature_fft.py
python scripts/04_absolute_calibration/laser_power_aerosol_case.py
python scripts/04_absolute_calibration/laser_power_cloud_case.py
python scripts/05_corrected_products/corrected_instrumental_background.py
python scripts/05_corrected_products/corrected_depolarisation.py
```

Notes:
- `calibration_{all,1k}_no_range_combined.png` are the per-site
  `calibration_{all,1k}_no_range_<site>.png` side by side, like the
  manuscript figures.
- `cloud_calibration.py` writes the four `cloud_calibration_<site>.png` and
  the monthly factors used by `calibration_factor_ts.png`.
- `window_condition.py` reads the Kuopio Savilahti file of 2023-05-19 before
  it draws `window_condition_vehmasmaki.png`, so it also needs
  `data/fmi/kuopio_savilahti_20230519.csv`.
- The Lindenberg raw files contain no overlap function, so
  `overlap_function.png` shows the other three sites.

## Reproducibility notes

- File lists are kept in file-system order (`cl61.config.glob_files`), not
  sorted, because some figures select files by position (`files[0]`,
  `files[2]`) or colour them by order, as in the original analysis.
- One choice of the original analysis is kept as it was and marked with
  `NOTE` in the code: `solar_background_example.py` computes the molecular
  depolarisation with the wavelength in nm and 380 ppmv CO2.

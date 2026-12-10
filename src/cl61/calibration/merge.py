"""Merge raw files of each instrumental-calibration period into one file.

Calibration periods are listed in ``<data root>/calibration/calibration.txt``
(columns ``site, date1, time1, date2, time2, file``; ``file`` is a glob
pattern of the raw files). Each period is written to
``calibration/<site>/merged/<YYYYMMDD>.nc`` with the co-/cross-polar signals
and the laser and internal temperatures.
"""

import os

import pandas as pd
import xarray as xr

from cl61.config import CALIBRATION_DIR, glob_files, merged_calibration_dir


def read_calibration_periods() -> pd.DataFrame:
    """Calibration periods with start (``t1``) and end (``t2``) timestamps."""
    calibration = pd.read_csv(CALIBRATION_DIR / "calibration.txt").astype(str)
    calibration["t1"] = pd.to_datetime(
        calibration["date1"] + " " + calibration["time1"]
    )
    calibration["t2"] = pd.to_datetime(
        calibration["date2"] + " " + calibration["time2"]
    )
    return calibration


def _hyytiala_preprocess(x):
    # Old Hyytiälä firmware stores monitoring values as attributes
    x["internal_temperature"] = (["time"], [x.attrs["internal_temperature"]])
    x["laser_temperature"] = (["time"], [x.attrs["laser_temperature"]])
    return x.assign_coords(time=[pd.to_datetime(float(x.attrs["Timestamp"]), unit="s")])


def _vehmasmaki_preprocess(x):
    return x.sortby("time")


def _open_monitoring(site, t1, paths):
    if site == "hyytiala" and t1 < pd.to_datetime("2024-01-01"):
        preprocess = _hyytiala_preprocess
    elif site == "vehmasmaki":
        preprocess = _vehmasmaki_preprocess
    else:
        preprocess = None
    return xr.open_mfdataset(paths, group="monitoring", preprocess=preprocess)


def merge_calibration(site: str, calibration: pd.DataFrame | None = None):
    """Merge every calibration period of ``site`` not merged yet."""
    if calibration is None:
        calibration = read_calibration_periods()

    for _, row in calibration[calibration["site"] == site].iterrows():
        t1, t2 = row["t1"], row["t2"]
        save_name = merged_calibration_dir(site) / f"{t1.strftime('%Y%m%d')}.nc"
        if os.path.isfile(save_name):
            continue
        print(save_name)

        # Raw file names: <prefix>_<YYYYMMDD>_<HHMMSS>.nc
        df_path = pd.DataFrame(
            {"path": glob_files(CALIBRATION_DIR / site, row["file"])}
        )
        name_parts = df_path["path"].map(os.path.basename).str.split("_")
        df_path["date"] = name_parts.str[1]
        df_path["time"] = name_parts.str[2].str.split(".").str[0]
        df_path["datetime"] = pd.to_datetime(df_path["date"] + " " + df_path["time"])
        path_cal = df_path.loc[
            (df_path["datetime"] > t1) & (df_path["datetime"] < t2), "path"
        ].values

        df = xr.open_mfdataset(path_cal)
        df = df.isel(range=slice(1, None))
        df_cal = df.sel(time=slice(t1, t2))[["p_pol", "x_pol"]]

        df_diag = _open_monitoring(site, t1, path_cal)
        df_diag_cal = df_diag.sel(time=slice(t1, t2))
        df_diag_cal = df_diag_cal[["laser_temperature", "internal_temperature"]]
        df_diag_cal = df_diag_cal.reindex(
            time=df_cal.time.values, method="nearest", tolerance="8s"
        )
        df_diag_cal = df_diag_cal.dropna(dim="time")

        df_diag_cal.merge(df_cal, join="inner").to_netcdf(save_name)
        print("Saved")

"""Readers for the processed CSV archives and the raw study-case netCDF files."""

import numpy as np
import pandas as pd
import xarray as xr

from cl61.config import (
    OVERLAP_REFERENCE_DATES,
    SITE_TIMEZONES,
    glob_files,
    site_dir,
    studycase_dir,
)

# Rows written with a broken clock carry 1970 timestamps
VALID_AFTER = "2000-01-01"


def _concat(frames: list[pd.DataFrame]) -> pd.DataFrame:
    if not frames:
        return pd.DataFrame({})
    return pd.concat(frames).reset_index(drop=True)


def utc_to_local(times: pd.Series, site: str) -> pd.Series:
    """Convert naive UTC timestamps to naive local time of ``site``."""
    return (
        times.dt.tz_localize("UTC")
        .dt.tz_convert(SITE_TIMEZONES[site])
        .dt.tz_localize(None)
    )


def read_csv_folder(folder, **read_csv_kwargs) -> pd.DataFrame:
    """Concatenate every ``*.csv`` file of ``folder``."""
    return pd.concat(
        [pd.read_csv(f, **read_csv_kwargs) for f in glob_files(folder, "*.csv")],
        ignore_index=True,
    )


def read_diag(
    site: str,
    columns=("datetime", "laser_power_percent", "internal_temperature"),
    between: tuple[str, str] | None = None,
    resample: str = "1h",
    local_time: bool = False,
) -> pd.DataFrame:
    """Read the housekeeping (``Diag``) archive of a site.

    Files that lack any of ``columns`` are skipped. Each file is optionally
    converted to local time, restricted to the daily window ``between`` and
    averaged to ``resample``.
    """
    frames = []
    for file in glob_files(site_dir(site, "Diag"), "*.csv"):
        df = pd.read_csv(file)
        try:
            df = df[list(columns)]
        except KeyError:
            continue
        df["datetime"] = pd.to_datetime(df["datetime"])
        df = df[df["datetime"] > VALID_AFTER]
        if local_time:
            df["datetime"] = utc_to_local(df["datetime"], site)
        df = df.set_index("datetime")
        if between is not None:
            df = df.between_time(*between)
        frames.append(df.resample(resample).mean().reset_index())
    return _concat(frames)


def read_noise(
    site: str,
    range_bin: str = "(6000, 8000]",
    between: tuple[str, str] | None = None,
    resample: str = "1h",
    local_time: bool = False,
) -> pd.DataFrame:
    """Read the background-noise (``Noise``) archive of a site for one range bin."""
    frames = []
    for file in glob_files(site_dir(site, "Noise"), "*.csv"):
        df = pd.read_csv(file)
        df["datetime"] = pd.to_datetime(df["datetime"])
        df = df[df["datetime"] > VALID_AFTER]
        if local_time:
            df["datetime"] = utc_to_local(df["datetime"], site)
        df = df.groupby("range").get_group(range_bin)
        df = df.set_index("datetime")
        if between is not None:
            df = df.between_time(*between)
        frames.append(df.resample(resample).mean(numeric_only=True).reset_index())
    return _concat(frames)


def read_integration(site: str) -> pd.DataFrame:
    """Read the integration-time archive of a site, keyed by calendar ``date``."""
    df = read_csv_folder(site_dir(site, "Integration"))
    df["datetime"] = pd.to_datetime(df["datetime"], format="mixed")
    df["date"] = df["datetime"].dt.date
    return df.drop(columns=["datetime"])


def read_window_condition(site: str, after: str = VALID_AFTER) -> pd.DataFrame:
    """Hourly mean window condition [%] of a site."""
    frames = []
    for file in glob_files(site_dir(site, "Diag"), "*.csv"):
        df = pd.read_csv(file)
        if "window_condition" not in df.columns:
            continue
        df["datetime"] = pd.to_datetime(df["datetime"])
        df = df[df["datetime"] > after]
        frames.append(
            df.set_index("datetime")["window_condition"]
            .resample("1h")
            .mean(numeric_only=True)
            .reset_index()
        )
    return pd.concat(frames, ignore_index=True)


def background_noise(site: str, date: str) -> pd.DataFrame:
    """Background noise of the 10-12 km range bin on one day (``date`` YYYYMMDD)."""
    files = glob_files(site_dir(site, "Noise"), "*.csv")
    file = [x for x in files if date in x][0]
    df = pd.read_csv(file)
    df["datetime"] = pd.to_datetime(df["datetime"])
    df = df[df["datetime"] > VALID_AFTER]
    return df.groupby("range").get_group("(10000, 12000]")


def load_studycase(file_dir, t1, t2) -> xr.Dataset:
    """Load raw profiles and monitoring data of a study case between t1 and t2.

    Monitoring data are matched to the profiles (nearest, 8 s tolerance) and
    the signals divided by range squared (``ppol_r``, ``xpol_r``)
    and the integer ``internal_temperature_bins`` are added. The first range
    gate is dropped.
    """
    files = glob_files(file_dir, "*.nc")
    signal = xr.open_mfdataset(files)
    diag = xr.open_mfdataset(files, group="monitoring")
    time_slice = slice(pd.to_datetime(t1), pd.to_datetime(t2))
    signal = signal.sel(time=time_slice)
    diag = diag.sel(time=time_slice)

    diag = diag.reindex(time=signal.time.values, method="nearest", tolerance="8s")
    diag = diag.dropna(dim="time")
    df = diag.merge(signal, join="inner")

    df["ppol_r"] = df.p_pol / (df.range**2)
    df["xpol_r"] = df.x_pol / (df.range**2)
    df["internal_temperature_bins"] = np.floor(df.internal_temperature)
    return df.isel(range=slice(1, None))


def open_overlap(site: str) -> xr.DataArray:
    """Overlap function stored in a reference raw file of the site."""
    files = glob_files(studycase_dir(site, OVERLAP_REFERENCE_DATES[site]), "*.nc")
    return xr.open_dataset(files[0])["overlap_function"]


def open_ecmwf(site: str, dates, pattern: str = "*ecmwf.nc") -> xr.Dataset:
    """Open the model files stored with the study case(s) of ``dates``."""
    files = []
    for date in dates:
        files += glob_files(studycase_dir(site, date) / "weather", pattern)
    return xr.open_mfdataset(files)

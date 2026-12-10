"""Process raw CL61 files on the fly while downloading them.

Each processor takes the HTTP response of one raw file and returns a
DataFrame; :func:`fetch_processing` / :func:`fetch_attrs` write one CSV per
day. These produce the per-site archives read by :mod:`cl61.io`::

    fetch_processing(noise, site, start, end, f"{DATA_ROOT}/{site}/Noise/")
    fetch_processing(housekeeping, ..., ".../Diag/")
    fetch_processing(cloud_calibration, ..., ".../Cloud/")
    fetch_attrs(integration, ..., ".../Integration/")
    fetch_attrs(sw_version, ..., ".../sw/")
"""

import importlib.resources
import io
import os

import numpy as np
import pandas as pd
import xarray as xr

from cl61.fetch.cloudnet import download_with_retry, process_files, query_raw_files
from cl61.noise import noise_detection

# Normalised reference profile of a liquid cloud, for the cross-correlation
with importlib.resources.files("cl61.fetch").joinpath("cal_ref.npy").open("rb") as f:
    CLOUD_REFERENCE = np.load(f)

NOISE_RANGE_BINS = [0, 2000, 4000, 6000, 8000, 10000, 12000, 14000]


# --------------------------------------------------------------------------
# Drivers
# --------------------------------------------------------------------------
def fetch_processing(func, site, start_date, end_date, save_path):
    """Apply ``func`` to all files of each day and save one CSV per day."""
    for day in pd.period_range(start=start_date, end=end_date, freq="D"):
        out = save_path + day.strftime("%Y%m%d") + ".csv"
        if os.path.exists(out):
            continue
        date = day.strftime("%Y-%m-%d")
        print(date)
        metadata = query_raw_files(site, date, date)
        if not metadata:
            continue
        result = process_files(metadata, func)
        print("saving")
        result.to_csv(out, index=False)


def fetch_attrs(func, site, start_date, end_date, save_path):
    """Apply ``func`` to the first "live" file of each day (file attributes)."""
    for day in pd.period_range(start=start_date, end=end_date, freq="D"):
        date = day.strftime("%Y-%m-%d")
        print(date)
        metadata = query_raw_files(site, date, date)
        if not metadata:
            continue
        for row in metadata:
            if "live" in row["filename"]:
                result = download_with_retry(row, func)
                if result is not False:
                    print("saving")
                    result.to_csv(
                        save_path + day.strftime("%Y%m%d") + ".csv", index=False
                    )
                break


# --------------------------------------------------------------------------
# File readers
# --------------------------------------------------------------------------
def response(res):
    """Profiles (root group) and diagnostics of one raw file.

    The diagnostics layout differs between firmware versions: a
    ``diagnostics`` group, ``monitoring``/``status`` attributes or
    ``monitoring``/``status`` variables.
    """
    df = xr.open_groups(io.BytesIO(res.content))
    if "/diagnostics" in df.keys():
        df["/"] = df["/"].swap_dims({"profile": "time"})
        diag = pd.DataFrame([df["/diagnostics"].attrs])
        diag["datetime"] = df["/"].time[0].values
    elif "Timestamp" in df["/monitoring"].attrs:
        monitoring = _attrs_to_frame(df["/monitoring"])
        status = _attrs_to_frame(df["/status"])
        diag = monitoring.merge(status)
    else:
        monitoring = df["/monitoring"].to_dataframe().reset_index()
        monitoring = monitoring.rename({"time": "datetime"}, axis=1)
        status = df["/status"].to_dataframe().reset_index()
        status = status.rename({"time": "datetime"}, axis=1)
        diag = monitoring.merge(status)
    return df["/"], diag


def _attrs_to_frame(group):
    frame = pd.DataFrame([group.attrs])
    frame = frame.rename({"Timestamp": "datetime"}, axis=1)
    frame.datetime = frame.datetime.astype(float)
    frame["datetime"] = pd.to_datetime(frame["datetime"], unit="s")
    return frame


# --------------------------------------------------------------------------
# Processors
# --------------------------------------------------------------------------
def noise(res):
    """Mean and std of the background (signal-free gates) per 2 km range bin."""
    df, _ = response(res)
    df = noise_detection(df)
    df_noise = df.where(df["noise"])
    df_noise["p_pol"] = df_noise["p_pol"] / (df["range"] ** 2)
    df_noise["x_pol"] = df_noise["x_pol"] / (df["range"] ** 2)
    grp_range = df_noise[["p_pol", "x_pol"]].groupby_bins("range", NOISE_RANGE_BINS)

    grp_mean = grp_range.mean(dim=["range", "time"])
    grp_std = grp_range.std(dim=["range", "time"])
    return pd.DataFrame(
        {
            "datetime": df.time[0].values,
            "co_mean": grp_mean["p_pol"],
            "co_std": grp_std["p_pol"],
            "cross_mean": grp_mean["x_pol"],
            "cross_std": grp_std["x_pol"],
            "range": grp_mean.range_bins.values.astype(str),
        }
    )


def housekeeping(res):
    """Diagnostics / monitoring data of the file."""
    _, diag = response(res)
    return diag


def integration(res):
    """Median profile interval and the integration time from the attributes."""
    df = xr.open_dataset(io.BytesIO(res.content))
    result = pd.DataFrame(
        {
            "datetime": [df.time[0].values],
            "integration_t": [
                np.median(
                    np.diff(df["time"].values).astype("timedelta64[ns]")
                    / np.timedelta64(1, "s")
                )
            ],
        }
    )
    for attr in [
        "time between consecutive profiles in seconds",
        "profile_interval_in_seconds",
    ]:
        if attr in df.attrs:
            result["integration"] = df.attrs[attr]
    return result


def sw_version(res):
    """Firmware version of the file, or False if not stored."""
    df = xr.open_dataset(io.BytesIO(res.content))
    if "sw_version" in df.attrs:
        return pd.DataFrame(
            {"datetime": [df.time[0].values], "sw_version": [df.attrs["sw_version"]]}
        )
    return False


def _convolve_1d(arr, kernel):
    return np.convolve(arr, kernel, mode="same")


def _convolve_range(beta_att, kernel):
    return xr.apply_ufunc(
        _convolve_1d,
        beta_att,
        input_core_dims=[["range"]],
        kwargs={"kernel": kernel},
        output_core_dims=[["range"]],
        vectorize=True,
    )


def cloud_calibration(res):
    """Liquid-cloud candidates for the cloud calibration, one row per profile.

    The profile (100-5000 m) is cross-correlated with a reference cloud
    profile; the maximum gives the cloud ``range``. ``etaS`` is computed from
    the integrated backscatter and ``cloud_beta_percent`` is the fraction of
    it found within the cloud.
    """
    df, _ = response(res)
    df = df.sel(range=slice(100, 5000))
    correlation = _convolve_range(df.beta_att, CLOUD_REFERENCE)
    in_cloud_sum = _convolve_range(df.beta_att, CLOUD_REFERENCE > 1e-5)

    range_max = correlation.idxmax(dim="range").values
    sum_beta = df.beta_att.sum(dim="range")
    cloud_beta_sum = in_cloud_sum.sel(range=xr.DataArray(range_max, dims="time"))
    return pd.DataFrame(
        {
            "datetime": correlation.time.values,
            "cross_correlation": correlation.max(dim="range").values,
            "etaS": 1 / (2 * sum_beta * 4.8),
            "range": range_max,
            "cloud_beta_percent": cloud_beta_sum / sum_beta,
        }
    )

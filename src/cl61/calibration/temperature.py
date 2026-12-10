"""Temperature-binned reference of the instrumental (internal) signal.

During calibration periods the window is covered, so the measured signal is
the instrument's own contribution. Its mean and standard deviation are binned
by internal temperature (1 degC bins) and smoothed with a wavelet filter; the
result is subtracted from atmospheric measurements.
"""

import numpy as np
import xarray as xr

from cl61.config import glob_files
from cl61.wavelet import noise_filter_std

TEMPERATURE_EDGES = np.arange(-10, 40)  # 1 degC bins, labelled by lower edge
N_RAW_GATES = 50  # first gates of the mean profile are kept unfiltered


def temperature_ref(df):
    """Bin a calibration dataset by internal temperature.

    Adds ``ppol_r``/``xpol_r`` (signal / r^2) to ``df`` and returns the per-bin
    mean, standard deviation and count over time. Mean and std datasets carry
    the wavelet-smoothed profiles ``ppol_ref``/``xpol_ref``.

    Returns
    -------
    df_mean, df_std, df_count : xarray.Dataset
        Indexed by ``internal_temperature_bins``.
    """
    temp_range = TEMPERATURE_EDGES
    df["ppol_r"] = df.p_pol / (df.range**2)
    df["xpol_r"] = df.x_pol / (df.range**2)

    df_gr = df.groupby_bins("internal_temperature", temp_range, labels=temp_range[:-1])
    df_mean = df_gr.mean(dim="time", skipna=True)
    df_std = df_gr.std(dim="time", skipna=True)
    df_count = df_gr.count(dim="time")

    dropna_kwargs = dict(
        dim="internal_temperature_bins", how="all", subset=["ppol_r", "xpol_r"]
    )
    df_mean = df_mean.dropna(**dropna_kwargs)
    df_std = df_std.dropna(**dropna_kwargs)

    mean_ref = {"ppol_r": [], "xpol_r": []}
    std_ref = {"ppol_r": [], "xpol_r": []}
    for t in df_mean.internal_temperature_bins.values:
        for var in mean_ref:
            profile = df_mean.sel(internal_temperature_bins=t)[var]
            filtered = noise_filter_std(profile)
            filtered[:N_RAW_GATES] = profile[:N_RAW_GATES].values
            mean_ref[var].append(filtered)
        for var in std_ref:
            std_ref[var].append(
                noise_filter_std(df_std.sel(internal_temperature_bins=t)[var])
            )

    dims = ["internal_temperature_bins", "range"]
    for out, ref in ((df_mean, mean_ref), (df_std, std_ref)):
        out["ppol_ref"] = xr.DataArray(ref["ppol_r"], dims=dims)
        out["xpol_ref"] = xr.DataArray(ref["xpol_r"], dims=dims)

    return df_mean, df_std, df_count


def temperature_calibration(path_in, path_out):
    """Build the calibration reference from all merged files in ``path_in``.

    Writes ``calibration_{mean,std,count}.nc`` to ``path_out``.
    """
    df = xr.open_mfdataset(glob_files(path_in, "*.nc"))
    df_mean, df_std, df_count = temperature_ref(df)
    for name, out in (("mean", df_mean), ("std", df_std), ("count", df_count)):
        out.drop_vars(["p_pol", "x_pol"]).to_netcdf(f"{path_out}/calibration_{name}.nc")

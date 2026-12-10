"""Instrument-corrected backscatter and depolarisation products with uncertainties.

Pipeline for one study case:

1. subtract the temperature-dependent instrumental signal (calibration
   reference interpolated to the internal temperature of each profile);
2. combine the instrumental noise (calibration std) with the solar background
   noise (excess over the instrumental noise at 10-12 km);
3. retrieve the particle backscatter coefficient (forward Klett, S = 50 sr,
   c = 1) and the particle depolarisation ratio, with uncertainties.
"""

import numpy as np
import xarray as xr

from cl61 import retrieval
from cl61.config import calibration_result_dir, glob_files, studycase_dir
from cl61.io import background_noise, load_studycase

LIDAR_RATIO = 50  # [sr]
CALIBRATION_CONSTANT = 1 / 1
SIGNAL_RELATIVE_UNCERTAINTY_SQ = 0.01  # (10 %)^2 calibration uncertainty of beta'


def _reference_at_temperature(site, name, temperature_bins):
    ref = xr.open_dataset(calibration_result_dir(site) / f"calibration_{name}.nc")
    return ref.interp(
        internal_temperature_bins=temperature_bins,
        method="linear",
        kwargs={"fill_value": "extrapolate", "bounds_error": False},
    ).drop_vars("internal_temperature_bins")


def _total_std(instrument_std, background_std):
    """Add the solar part of the 10-12 km background to the instrumental std."""
    instrument_1012 = instrument_std.sel(range=slice(10000, 12000)).mean(
        dim="range", skipna=True
    )
    solar_1012 = xr.where(
        instrument_1012 < background_std,
        np.sqrt(background_std**2 - instrument_1012**2),
        0,
    )
    return np.sqrt(instrument_std**2 + solar_1012**2)


def _interp_to_height(x, z, z_new):
    return np.interp(z_new, z, x)


def _model_on_range(site, date, time_slice, times, ranges):
    model = xr.open_dataset(
        glob_files(studycase_dir(site, date) / "weather", "*ecmwf.nc")[0]
    )
    model = model.sel(time=time_slice)
    model = model[["temperature", "pressure", "q", "height"]]
    model = model.interp(time=times, method="nearest")

    z_new = xr.DataArray(ranges.values, dims=["range"])
    for x in ["q", "temperature", "pressure"]:
        model[x] = xr.apply_ufunc(
            _interp_to_height,
            model[x],  # (time, level)
            model.height,  # (time, level)
            z_new,  # (range)
            input_core_dims=[["level"], ["level"], ["range"]],
            output_core_dims=[["range"]],
            vectorize=True,
            dask="parallelized",
            output_dtypes=[model[x].dtype],
        )
        model[x] = model[x].assign_coords(range=z_new)
    return model


def corrected_products(site: str, start: str, end: str) -> xr.Dataset:
    """Corrected products for a study case between ``start`` and ``end``.

    ``start``/``end`` are ISO strings on the same day, e.g. "2024-06-04T13:00".

    Added variables: ``ppol_c``, ``xpol_c`` (corrected signal / r^2),
    ``beta_c``/``beta_0`` (corrected/original attenuated backscatter),
    ``depo_c``/``depo_0`` (corrected/original volume depolarisation),
    ``ppol_std``, ``xpol_std``, ``beta_v_std``, ``depo_c_std``,
    ``beta_p``/``beta_p_std`` (particle backscatter) and
    ``depo_aerosol``/``depo_aerosol_sigma`` (particle depolarisation).
    """
    date = start[:10].replace("-", "")
    time_slice = slice(start, end)
    df = load_studycase(studycase_dir(site, date), start, end)

    bk_noise = background_noise(site, date)
    bk_noise = bk_noise.rename(columns={"datetime": "time"})
    bk_noise = bk_noise.set_index("time").to_xarray()
    bk_noise = bk_noise.interp(time=df.time, method="linear")

    ref_mean = _reference_at_temperature(site, "mean", df.internal_temperature_bins)
    ref_std = _reference_at_temperature(site, "std", df.internal_temperature_bins)

    # Instrument-corrected signals
    df = df.sel(range=slice(50, 15000))
    df["ppol_c"] = df["ppol_r"] - ref_mean["ppol_ref"]
    df["xpol_c"] = df["xpol_r"] - ref_mean["xpol_ref"]
    df["depo_c"] = df["xpol_c"] / df["ppol_c"]
    df["beta_c"] = (df["ppol_c"] + df["xpol_c"]) * (df.range**2)
    df["beta_0"] = (df["ppol_r"] + df["xpol_r"]) * (df.range**2)
    df["depo_0"] = df["xpol_r"] / df["ppol_r"]

    # Uncertainties. For depo no range correction is needed, the relative
    # uncertainty is the same.
    df["xpol_std"] = _total_std(ref_std["xpol_r"], bk_noise["cross_std"])
    df["ppol_std"] = _total_std(ref_std["ppol_r"], bk_noise["co_std"])
    df["beta_v_std"] = np.sqrt(
        (df["ppol_std"] ** 2 + df["xpol_std"] ** 2) * df.range**4
        + SIGNAL_RELATIVE_UNCERTAINTY_SQ * df["beta_c"] ** 2
    )
    df["depo_c_std"] = np.abs(df["depo_c"]) * np.sqrt(
        (df["xpol_std"] / df["xpol_c"]) ** 2 + (df["ppol_std"] / df["ppol_c"]) ** 2
    )

    # Particle backscatter and depolarisation
    model = _model_on_range(site, date, time_slice, df.time, df.range)
    beta_mol = (
        retrieval.molecular_backscatter(
            np.pi,
            model["temperature"],
            model["pressure"] / 100,  # Pa to hPa
        )
        / 1000
    )
    depo_mol = retrieval.molecular_depo(model["q"])

    df["beta_p"] = retrieval.forward(
        df.beta_c, beta_mol, LIDAR_RATIO, CALIBRATION_CONSTANT, df.range
    )
    df["beta_p_std"] = retrieval.forward_sigma(
        df["beta_p"],
        beta_mol,
        LIDAR_RATIO,
        CALIBRATION_CONSTANT,
        df.range,
        df["beta_v_std"],
    )

    depo_volume = df["xpol_c"] / df["ppol_c"]
    beta_ratio = retrieval.backscatter_ratio(df["beta_p"], beta_mol)
    df["depo_aerosol"] = retrieval.depo_aerosol(depo_volume, depo_mol, beta_ratio)
    df["depo_aerosol_sigma"] = retrieval.depo_aerosol_sigma(
        depo_volume,
        depo_mol,
        beta_ratio,
        df["depo_c_std"],
        df["beta_p_std"],
        beta_mol,
    )
    return df

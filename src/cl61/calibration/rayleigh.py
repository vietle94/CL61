"""Rayleigh (molecular) calibration of night-time averaged profiles.

Workflow for one case (see ``scripts/04_absolute_calibration/rayleigh_calibration.py``):

1. average the attenuated backscatter over the night and smooth it;
2. compute the attenuated molecular backscatter from ECMWF T, p;
3. normalise the profile to the molecular one in a particle-free reference
   layer ``[z1, z2]`` (candidate layers can be screened with
   :func:`scan_reference_layers`);
4. retrieve the particle backscatter below ``zref`` (backward Klett);
5. fit the calibration factor ``c`` between the observed profile and the
   attenuated (molecular + particle) backscatter.

The cases used in the study are listed in :data:`CASES`.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
import xarray as xr
from scipy.integrate import cumulative_trapezoid
from scipy.linalg import lstsq

from cl61 import retrieval
from cl61.config import STUDYCASE_DIR, WAVELENGTH_NM, glob_files, studycase_dir
from cl61.io import open_ecmwf

SMOOTHING_BINS = 30
MIN_RANGE = 100  # [m]
SNR_LIMIT = 0.05
LIDAR_RATIO = 50  # default particle lidar ratio [sr]
AOD_TO_LIDAR_RATIO_SCALE = 4.8  # range resolution [m] used in the AOD closure


@dataclass
class AodClosure:
    """AERONET AOD used to attenuate the reference and (optionally) fix S.

    The AOD at 910.55 nm is interpolated between 870 and 1020 nm from
    observation number ``row`` of ``date`` in ``file`` (relative to the
    Lindenberg study-case folder).
    """

    file: str
    date: str
    row: int = 0
    iterate_lidar_ratio: bool = True  # solve S so that S * sum(beta_p) = AOD


@dataclass
class RayleighCase:
    site: str
    start_date: str  # YYYY-MM-DD
    end_date: str
    z1: float  # bottom of the reference layer [m]
    z2: float | None = None  # top of the reference layer, default z1 + 500
    zref: float | None = None  # reference height, default (z1 + z2) / 2
    start_time: str = "20:00"
    end_time: str = "04:00"
    lidar_ratio: float = LIDAR_RATIO
    scan_start: float = 4000  # lowest candidate reference layer [m]
    aod: AodClosure | None = None
    note: str = ""
    model_pattern: str = "*ecmwf.nc"
    file_dates: list[str] | None = None  # YYYYMMDD folders, default start & end

    def __post_init__(self):
        if self.z2 is None:
            self.z2 = self.z1 + 500
        if self.zref is None:
            self.zref = (self.z1 + self.z2) / 2

    @property
    def dates(self) -> list[str]:
        if self.file_dates is not None:
            return self.file_dates
        return [d.replace("-", "") for d in (self.start_date, self.end_date)]

    @property
    def time_slice(self) -> slice:
        return slice(
            f"{self.start_date}T{self.start_time}", f"{self.end_date}T{self.end_time}"
        )

    @property
    def figure_name(self) -> str:
        site = "Lindenberg" if self.site == "lindenberg" else self.site
        return f"klett_{site}_{self.start_date.replace('-', '')}.png"


def _night(site, start_date, z1, **kwargs):
    end = (pd.Timestamp(start_date) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    return RayleighCase(site, start_date, kwargs.pop("end_date", end), z1, **kwargs)


_AOD_2023 = "20230101_20231231_MetObs_Lindenberg.lev20"
_AOD_2024 = "20240101_20241231_MetObs_Lindenberg.lev20"
_AOD_NOTE = (
    "AOD only available around 10 UTC, when the boundary-layer aerosol is "
    "definitely different; lidar ratio fixed to 70 sr"
)

CASES: list[RayleighCase] = [
    # --- Vehmasmaki ---------------------------------------------------------
    *[
        _night("vehmasmaki", d, z1, model_pattern="*.nc", **kw)
        for d, z1, kw in [
            ("2022-06-24", 4200, {}),
            ("2022-08-14", 5100, {}),
            ("2023-02-10", 5600, {"end_time": "02:00"}),
            ("2023-04-15", 5100, {}),
            ("2023-06-15", 4700, {}),
            ("2023-08-07", 4100, {}),
            ("2023-10-20", 4300, {}),
            ("2024-03-18", 6300, {}),
            ("2024-05-08", 6600, {}),
            ("2024-06-22", 5400, {}),
            ("2024-07-21", 5000, {}),
            ("2024-09-04", 4500, {}),
        ]
    ],
    # --- Hyytiala -----------------------------------------------------------
    *[
        _night("hyytiala", d, z1, **kw)
        for d, z1, kw in [
            ("2023-01-01", 6100, {}),
            ("2023-03-31", 5400, {}),
            ("2023-05-13", 4100, {}),
            ("2023-07-11", 4200, {"note": "excluded from the final results"}),
            ("2023-09-17", 4200, {"end_time": "00:30"}),
            ("2024-01-01", 4300, {}),
            ("2024-02-08", 5900, {}),
            ("2024-04-30", 5400, {}),
            ("2024-06-25", 4800, {}),
            ("2024-08-07", 5700, {}),
            ("2024-10-28", 5500, {}),
            ("2024-12-30", 5600, {}),
        ]
    ],
    # --- Kenttarova ---------------------------------------------------------
    *[
        _night("kenttarova", d, z1, zref=zref)
        for d, z1, zref in [
            ("2023-07-02", 5800, 6000),
            ("2023-11-10", 5300, 5600),
            ("2024-01-24", 5400, 5700),
            ("2024-03-25", 5100, 5300),
            ("2024-05-08", 4500, 4800),
            ("2024-07-13", 4500, 4800),
            ("2024-09-15", 4200, 4500),
            ("2024-11-27", 4300, 4500),
        ]
    ],
    # --- Lindenberg ---------------------------------------------------------
    _night(
        "lindenberg", "2023-09-10", 4000, zref=4200,
        aod=AodClosure(_AOD_2023, "2023-09-11"),
    ),
    _night(
        "lindenberg", "2023-10-17", 4300, zref=4500, lidar_ratio=70,
        aod=AodClosure(_AOD_2023, "2023-10-18", iterate_lidar_ratio=False),
        note=_AOD_NOTE,
    ),
    _night(
        "lindenberg", "2024-01-09", 4000, zref=4300, lidar_ratio=70,
        end_date="2024-01-09", end_time="23:00", scan_start=3000,
        file_dates=["20240109", "20240110"],
        aod=AodClosure(_AOD_2024, "2024-01-09", row=-1, iterate_lidar_ratio=False),
        note=_AOD_NOTE,
    ),
    _night(
        "lindenberg", "2024-03-16", 5200, zref=5400, scan_start=5000,
        aod=AodClosure(_AOD_2024, "2024-03-17"),
    ),
]  # fmt: skip


def get_case(site: str, start_date: str) -> RayleighCase:
    for case in CASES:
        if case.site == site and case.start_date == start_date:
            return case
    raise KeyError(f"No Rayleigh case for {site} {start_date}")


# --------------------------------------------------------------------------
# Steps
# --------------------------------------------------------------------------
def load_profiles(case: RayleighCase) -> tuple[xr.Dataset, xr.Dataset]:
    """Raw profiles of the night and their time mean (with smoothed beta)."""
    files = []
    for date in case.dates:
        files += glob_files(studycase_dir(case.site, date), "*.nc")
    df = xr.open_mfdataset(files).sel(time=case.time_slice)

    df_mean = df.mean(dim="time", skipna=True)
    df_mean = df_mean.sel(range=slice(MIN_RANGE, None))
    df_mean["beta_att_smooth"] = (
        ("range"),
        np.convolve(
            df_mean["beta_att"],
            np.repeat(1 / SMOOTHING_BINS, SMOOTHING_BINS),
            mode="same",
        ),
    )
    return df, df_mean


def molecular_profiles(case: RayleighCase, ranges) -> tuple[xr.DataArray, xr.DataArray]:
    """Molecular backscatter [m-1 sr-1] and its two-way attenuated version."""
    model = open_ecmwf(case.site, case.dates, case.model_pattern)
    model = model.sel(time=case.time_slice).mean(dim="time")
    model = model.swap_dims({"level": "height"})
    model = model[["temperature", "pressure", "q"]]
    model = model.drop_vars("level")
    model = model.interp(height=ranges)

    beta_mol = (
        retrieval.molecular_backscatter(
            np.pi,
            model["temperature"],
            model["pressure"] / 100,  # Pa to hPa
        )
        / 1000  # km-1 to m-1
    )
    return beta_mol, retrieval.attenuated_molecular_backscatter(beta_mol)


def aod_at_ceilometer_wavelength(closure: AodClosure) -> float:
    """AERONET AOD interpolated to 910.55 nm."""
    aod = pd.read_csv(STUDYCASE_DIR / "lindenberg" / closure.file, skiprows=6)
    aod["datetime"] = aod["Date(dd:mm:yyyy)"] + " " + aod["Time(hh:mm:ss)"]
    aod["datetime"] = pd.to_datetime(aod["datetime"], format="%d:%m:%Y %H:%M:%S")
    aod = aod.set_index("datetime")
    return np.interp(
        WAVELENGTH_NM,
        np.array([870, 1020]),
        aod.loc[closure.date, ["AOD_870nm", "AOD_1020nm"]].iloc[closure.row].values,
    )


def snr_profile(df, df_mean):
    """SNR of the smoothed mean profile and the first height where SNR < limit."""
    noise_std = (df.beta_att / (df.range**2)).isel(range=slice(-300, None)).std()
    snr = (df_mean["beta_att_smooth"] / (df.range**2)) / noise_std
    return snr, (snr > SNR_LIMIT).idxmin().values


def normalise(beta, reference, z1, z2):
    """Scale ``beta`` to the mean of ``reference`` within [z1, z2]."""
    return beta * (
        reference.sel(range=slice(z1, z2)).mean() / beta.sel(range=slice(z1, z2)).mean()
    )


def scan_reference_layers(df_mean, reference, start, stop, depth=500, step=100):
    """Screen candidate 500 m reference layers between ``start`` and ``stop``.

    For each layer the particle extinction ``a`` (from the slope of
    log(beta / beta_mol), smaller is better; Baars et al., 2016) and the slope
    difference between log(beta) and log(beta_mol) are reported.
    """
    rows = []
    for z1 in np.arange(start, stop, step):
        z2 = z1 + depth
        layer = slice(z1, z2)
        pnorm = normalise(df_mean.beta_att_smooth, reference, z1, z2)
        heights = df_mean.range.sel(range=layer).values.reshape(-1, 1)
        try:
            a = (
                -1
                / 2
                * lstsq(
                    heights, np.log(pnorm.sel(range=layer) / reference.sel(range=layer))
                )[0][0]
            )
            b = lstsq(heights, np.log(pnorm.sel(range=layer)))[0][0]
            c = lstsq(heights, np.log(reference).sel(range=layer))[0][0]
        except ValueError:
            continue
        print(z1, z2, a, np.abs(b - c))
        rows.append({"z1": z1, "z2": z2, "extinction": a, "slope_diff": np.abs(b - c)})
    return pd.DataFrame(rows)


def particle_backscatter(case, pnorm, beta_mol, ranges, aod=None):
    """Backward Klett inversion below ``zref``.

    With an AOD closure the lidar ratio is iterated (max. 10 times, starting
    at ``case.lidar_ratio``) until S * sum(beta_p) * 4.8 matches the AOD.

    Returns
    -------
    beta_p : xarray.DataArray
        Particle backscatter coefficient below ``zref``.
    lidar_ratio : float
        Lidar ratio used for the calibration step. With iteration this is the
        last updated value while ``beta_p`` is from the previous iteration,
        as in the original analysis.
    """
    lr = case.lidar_ratio
    if aod is None or not case.aod.iterate_lidar_ratio:
        return retrieval.backward(pnorm, beta_mol, lr, case.zref, ranges), lr

    for _ in range(10):
        beta_p = retrieval.backward(pnorm, beta_mol, lr, case.zref, ranges)
        lr_new = aod / (beta_p.sum().values * AOD_TO_LIDAR_RATIO_SCALE)
        if np.abs(lr - lr_new) < 0.1:
            lr = lr_new
            break
        lr = lr_new
        print(lr)
    return beta_p, lr


def calibration_factor(df_mean, beta_mol, beta_p, lidar_ratio, zref):
    """Least-squares calibration factor c between modelled and observed beta'."""
    below = slice(MIN_RANGE, zref)
    beta_mol, beta_p = beta_mol.sel(range=below), beta_p.sel(range=below)
    modelled = (beta_mol + beta_p) * np.exp(
        -2
        * cumulative_trapezoid(
            lidar_ratio * beta_p + (beta_mol * 8 / 3 * np.pi),
            df_mean.range.sel(range=below),
            initial=0,
        )
    )
    observed = df_mean["beta_att_smooth"].sel(range=below)
    return (
        1 / lstsq(modelled.values.reshape(-1, 1), observed.values.reshape(-1, 1))[0][0]
    )


def run_case(case: RayleighCase, scan: bool = True) -> dict:
    """Run all steps for one case and return the intermediate products."""
    df, df_mean = load_profiles(case)
    beta_mol, beta_mol_att = molecular_profiles(case, df_mean.range)

    aod = None
    reference = beta_mol_att
    if case.aod is not None:
        aod = aod_at_ceilometer_wavelength(case.aod)
        reference = beta_mol_att * (np.exp(-2 * aod))

    snr, snr_height = snr_profile(df, df_mean)
    if scan:
        scan_reference_layers(df_mean, reference, case.scan_start, snr_height + 500)

    pnorm = normalise(df_mean["beta_att_smooth"], reference, case.z1, case.z2)
    beta_p, lr = particle_backscatter(case, pnorm, beta_mol, df_mean.range, aod)
    c = calibration_factor(df_mean, beta_mol, beta_p, lr, case.zref)
    print(c)
    klett = retrieval.forward(df_mean.beta_att, beta_mol, lr, 1 / c, df_mean.range)

    return {
        "df_mean": df_mean,
        "beta_mol": beta_mol,
        "reference": reference,
        "snr": snr,
        "snr_height": snr_height,
        "lidar_ratio": lr,
        "c": c,
        "klett": klett,
    }

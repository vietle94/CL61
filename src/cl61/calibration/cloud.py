"""Liquid-cloud calibration.

For a fully attenuating liquid-water cloud the integrated attenuated
backscatter fixes the product eta*S (multiple-scattering factor x lidar
ratio). For each month the calibration factor ``c`` is the one that places
the largest fraction of the observed (eta*S / c, cloud height) pairs inside
the theoretically expected eta*S range.
"""

import matplotlib.path as mpath
import numpy as np
import pandas as pd

from cl61.config import site_dir
from cl61.io import VALID_AFTER, read_csv_folder

# Expected eta*S range of liquid clouds: cloud height [km], lower, upper bound
ETA_S_BOUNDS = np.array(
    [
        [0.5, 16.7674, 18.0927],
        [1.0, 15.5382, 17.4691],
        [1.5, 14.6756, 16.9479],
        [2.0, 14.0247, 16.5001],
        [2.5, 13.5116, 16.1084],
        [3.0, 13.095, 15.761],
        [3.5, 12.7492, 15.4498],
        [4.0, 12.4572, 15.1687],
        [4.5, 12.2074, 14.9129],
        [5.0, 11.9913, 14.6787],
        [5.5, 11.8025, 14.4634],
        [6.0, 11.6364, 14.2645],
        [6.5, 11.4892, 14.08],
        [7.0, 11.3578, 13.9083],
        [7.5, 11.2401, 13.7481],
        [8.0, 11.1341, 13.5981],
        [8.5, 11.0381, 13.4574],
        [9.0, 10.951, 13.3251],
        [9.5, 10.8716, 13.2004],
        [10.0, 10.799, 13.0827],
    ]
)

# Offset of the convolution reference profile (centre shift and flip) [m]
REFERENCE_RANGE_OFFSET = 76.8

# Candidate calibration factors
C_RANGE = np.arange(0.5, 10 + 0.01, 0.01)

MIN_PROFILES_PER_MONTH = 500


def eta_s_polygon() -> mpath.Path:
    """Polygon (eta*S, cloud height [m]) of the expected liquid-cloud range."""
    m = ETA_S_BOUNDS
    polygon_x = np.r_[m[:, 1], m[::-1, 2], m[0, 1]]
    polygon_y = np.r_[m[:, 0] * 1000, m[::-1, 0] * 1000, m[0, 0] * 1000]
    return mpath.Path(np.c_[polygon_x, polygon_y])


def read_cloud_detections(site: str) -> pd.DataFrame:
    """Liquid-cloud detections between 500 and 5000 m with >90 % of beta in-cloud."""
    df = read_csv_folder(site_dir(site, "Cloud"))
    df["datetime"] = pd.to_datetime(df["datetime"], format="mixed")
    df = df[df["datetime"] > pd.to_datetime(VALID_AFTER)]
    df["range"] = df["range"] + REFERENCE_RANGE_OFFSET
    df = df[df.range > 500]
    df = df[df.range < 5000]
    df = df[df["cloud_beta_percent"] > 0.9]
    df["month_year"] = df["datetime"].dt.to_period("M")
    return df


def select_clouds(site: str, month: pd.Period, grp: pd.DataFrame) -> pd.DataFrame:
    """Apply the site/month-specific cross-correlation threshold."""
    if site == "vehmasmaki":
        low_threshold_months = ["2023-07", "2023-08", "2023-09", "2024-11", "2024-12"]
        if month in [pd.Period(m) for m in low_threshold_months]:
            return grp[grp.cross_correlation > 3e-7]
        return grp[grp.cross_correlation > 7e-7]

    if site == "hyytiala":
        if month in [pd.Period("2024-02"), pd.Period("2024-03")]:
            # discard 15 Feb - 14 Mar 2024
            grp = grp.drop(
                grp[
                    (grp.datetime > pd.to_datetime("2024-02-15"))
                    & (grp.datetime < pd.to_datetime("2024-03-14"))
                ].index
            )
        return grp[grp.cross_correlation > 5e-7]

    if site in ("kenttarova", "lindenberg"):
        return grp[grp.cross_correlation > 5e-7]

    return grp


def best_calibration_factor(grp: pd.DataFrame, polygon: mpath.Path) -> float:
    """Factor c maximising the fraction of (eta*S / c, height) inside ``polygon``."""
    fraction_inside = []
    for x in C_RANGE:
        inside = polygon.contains_points(np.c_[grp.etaS / x, grp.range])
        fraction_inside.append(np.sum(inside) / len(inside))
    return C_RANGE[np.argmax(fraction_inside)]

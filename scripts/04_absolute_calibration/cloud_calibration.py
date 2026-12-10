"""Monthly liquid-cloud calibration factor of each site.

Input: ``<site>/Cloud/*.csv`` (from :func:`cl61.fetch.processing.cloud_calibration`)

Outputs, for each site:
- ``img/cloud_calibration_<site>.png``: calibrated eta*S vs cloud height per month
- ``cloud_calibration/cloud_calibration_<site>.csv``: monthly factor c
"""

# %%
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from cl61.calibration.cloud import (
    ETA_S_BOUNDS,
    MIN_PROFILES_PER_MONTH,
    best_calibration_factor,
    eta_s_polygon,
    read_cloud_detections,
    select_clouds,
)
from cl61.config import CLOUD_CALIBRATION_DIR, SITES
from cl61.plotting import save_figure

N_COLS = 6
BINS_ETA_S = np.linspace(0, 20, 50)
BINS_RANGE = np.linspace(500, 5000, 50)

polygon = eta_s_polygon()

# %%
for site in SITES:
    df = read_cloud_detections(site)
    filtered = df.groupby(df.month_year).filter(
        lambda x: len(x) > MIN_PROFILES_PER_MONTH
    )
    filtered_grouped = filtered.groupby(filtered.month_year)
    n_group = len(filtered_grouped)

    fig, axes = plt.subplots(
        (n_group + N_COLS - 1) // N_COLS,
        N_COLS,
        figsize=(16, 9),
        sharex=True,
        sharey=True,
        constrained_layout=True,
        squeeze=False,
    )
    calibration_factor = []
    calibration_time = []
    for (month, grp), ax in zip(filtered_grouped, axes.flatten()):
        grp = select_clouds(site, month, grp)
        c = best_calibration_factor(grp, polygon)
        print(c)
        calibration_factor.append(c)
        calibration_time.append(month.to_timestamp())

        p = ax.hist2d(grp.etaS / c, grp.range, bins=[BINS_ETA_S, BINS_RANGE], cmin=1)
        fig.colorbar(p[3], ax=ax, label="Counts")
        ax.plot(ETA_S_BOUNDS[:, 1], ETA_S_BOUNDS[:, 0] * 1000, color="red")
        ax.plot(ETA_S_BOUNDS[:, 2], ETA_S_BOUNDS[:, 0] * 1000, color="red")
        ax.set_xlim(0, 20)
        ax.set_ylim(500, None)
        ax.grid()
        ax.set_title(month.strftime("%Y-%m"))
        ax.text(
            0.1, 0.8, f"c={c:.2f}", transform=ax.transAxes, color="red", weight="bold"
        )

    for ax_ in axes[-1, :]:
        ax_.set_xlabel(r"$\eta S$")
    for ax_ in axes[:, 0]:
        ax_.set_ylabel("Cloud height (m)")
    save_figure(fig, f"cloud_calibration_{site}.png")

    pd.DataFrame(
        {
            "datetime": calibration_time,
            "site": site,
            "calibration_factor": calibration_factor,
        }
    ).to_csv(CLOUD_CALIBRATION_DIR / f"cloud_calibration_{site}.csv", index=False)

    # Quick look at the monthly factors (not saved)
    fig, ax = plt.subplots()
    ax.plot(calibration_time, calibration_factor, marker="o")
    ax.grid()
    ax.set_ylabel("Calibration factor")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%m\n%Y"))

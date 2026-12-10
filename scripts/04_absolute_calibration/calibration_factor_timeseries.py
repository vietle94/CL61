"""Cloud and Rayleigh calibration factors with the monthly mean laser power.

Inputs: ``cloud_calibration/cloud_calibration_<site>.csv`` (from
``cloud_calibration.py``) and ``data/rayleigh_calibration_factors.csv``
(from ``rayleigh_calibration.py``).

Output: ``img/calibration_factor_ts.png``
"""

# %%
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D

from cl61.config import CLOUD_CALIBRATION_DIR, FIRMWARE_PERIODS, REPO_DATA_DIR, SITES
from cl61.io import read_diag
from cl61.plotting import add_panel_labels, save_figure, shade_firmware_periods

rayleigh_data = pd.read_csv(
    REPO_DATA_DIR / "rayleigh_calibration_factors.csv", comment="#"
)
rayleigh_data["datetime"] = pd.to_datetime(rayleigh_data["datetime"])

# %%
fig, ax = plt.subplots(2, 2, figsize=(9, 6), sharex=True, sharey=True)
for site, ax_ in zip(SITES, ax.flatten()):
    cloud = pd.read_csv(CLOUD_CALIBRATION_DIR / f"cloud_calibration_{site}.csv")
    cloud["datetime"] = pd.to_datetime(cloud["datetime"])

    diag = read_diag(site, resample="5min")
    diag = diag[diag["datetime"] < pd.to_datetime("2025-01-01")]
    diag["month_year"] = diag["datetime"].dt.to_period("M")
    diag = diag.groupby(diag.month_year)["laser_power_percent"].mean()
    diag = diag.reset_index()

    rayleigh = rayleigh_data[rayleigh_data["site"] == site]

    ax_.plot(cloud["datetime"], cloud["calibration_factor"], ".-", color="C0")
    ax_.set_ylabel("c", color="C0")
    ax_.tick_params(axis="y", labelcolor="C0")
    ax_.grid()
    ax_2 = ax_.twinx()
    ax_2.plot(
        diag["month_year"].dt.to_timestamp(),
        diag["laser_power_percent"],
        ".-",
        color="C1",
    )
    ax_.plot(rayleigh["datetime"], rayleigh["c"], "x", color="C0")

    ax_2.set_ylabel("Laser power [%]", color="C1")
    ax_2.tick_params(axis="y", labelcolor="C1")
    ax_2.set_ylim(0, 105)
    ax_.axhline(1, color="grey", linestyle="--")

for site, ax_ in zip(SITES, ax.flatten()):
    shade_firmware_periods(ax_, FIRMWARE_PERIODS[site])
ax_.set_xlim(right=pd.to_datetime("2024-12-31"))
ax_.set_ylim(0.5, 2)

add_panel_labels(ax)
for ax_ in ax.flatten():
    ax_.tick_params(axis="x", labelrotation=45)
    ax_.yaxis.set_tick_params(labelleft=True)

handles, labels = ax[0, 0].get_legend_handles_labels()
fig.legend(handles, labels, loc="lower left", ncol=2, title="Firmware version")

# Second legend explaining line/marker styles
line_legend_handles = [
    Line2D(
        [0], [0], marker=".", color="C0", linestyle="-",
        label="Cloud calibration", markersize=6,
    ),
    Line2D(
        [0], [0], marker="x", color="C0", linestyle="None",
        label="Rayleigh calibration", markersize=6,
    ),
    Line2D(
        [0], [0], marker=".", color="C1", linestyle="-",
        label="Laser power [%]", markersize=6,
    ),
    Line2D([0], [0], color="grey", linestyle="--", label="Reference c = 1"),
]  # fmt: skip
fig.legend(
    line_legend_handles,
    [h.get_label() for h in line_legend_handles],
    loc="lower right",
    ncol=2,
)
fig.subplots_adjust(left=-0.1, bottom=0.2, hspace=0.3, wspace=0.42, right=0.95)
save_figure(fig, "calibration_factor_ts.png")

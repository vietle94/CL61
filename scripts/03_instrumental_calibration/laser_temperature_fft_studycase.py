"""Removal of laser-temperature oscillations below 300 m (Kenttärova).

Outlier frequencies are learned from a signal-free period on 2023-09-26
(11:15-16:10 UTC) and removed from 2023-09-26 and 2023-10-02.

Output: ``img/calibration_fft_studycase.png``
"""

# %%
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd
import xarray as xr
from matplotlib.colors import LogNorm

from cl61.config import glob_files, studycase_dir
from cl61.near_range import analyze_noise, denoise_fft
from cl61.plotting import add_panel_labels, save_figure

site = "kenttarova"


def open_day(date):
    return xr.open_mfdataset(glob_files(studycase_dir(site, date), "*.nc"))


# %% Outlier frequencies from the signal-free period
noise = (
    open_day("20230926")
    .sel(
        range=slice(None, 300),
        time=slice(
            pd.to_datetime("2023-09-26T111500"), pd.to_datetime("2023-09-26T161000")
        ),
    )
    .p_pol
)
_, outlier_mask = analyze_noise(noise)

# %%
fig, ax = plt.subplots(
    4, 2, sharex="col", sharey=True, figsize=(12, 9), constrained_layout=True
)
for col, date in enumerate(["20230926", "20231002"]):
    df = open_day(date).sel(range=slice(None, 300))
    rows = [
        (df.p_pol.T, "ppol"),
        (denoise_fft(df.p_pol, outlier_mask).T, "ppol"),
        (df.x_pol.T, "xpol"),
        (denoise_fft(df.x_pol, outlier_mask).T, "xpol"),
    ]
    for row, (data, label) in enumerate(rows):
        p = ax[row, col].pcolormesh(
            df.time.values,
            df.range.values,
            data,
            shading="auto",
            norm=LogNorm(vmin=1e-7, vmax=1e-4),
        )
        cbar = fig.colorbar(p, ax=ax[row, col])
        cbar.ax.set_ylabel(label)

ax[0, 0].set_xlim(
    pd.to_datetime("2023-09-26 10:00"), pd.to_datetime("2023-09-26 12:00")
)
ax[0, 1].set_xlim(
    pd.to_datetime("2023-10-02 10:00"), pd.to_datetime("2023-10-02 12:00")
)
add_panel_labels(ax)
for ax_ in ax.flatten():
    ax_.xaxis.set_major_locator(mdates.HourLocator(interval=1))
    ax_.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
save_figure(fig, "calibration_fft_studycase.png")

"""Instrumental profiles of each calibration period.

Outputs:
- ``img/calibration_noise_<site>.png``: smoothed mean profile per period
- ``img/calibration_temperature_<site>.png``: smoothed reference per period
  in each 1 degC internal-temperature bin
"""

# %%
import matplotlib.pyplot as plt
import numpy as np
import xarray as xr

from cl61.calibration.temperature import temperature_ref
from cl61.config import glob_files, merged_calibration_dir
from cl61.plotting import add_panel_labels, save_figure
from cl61.wavelet import noise_filter


def period_label(df):
    return df.time.values[0].astype("datetime64[D]").astype(str)


# %% Mean profile of each period
for site in ["vehmasmaki", "hyytiala", "kenttarova"]:
    fig, ax = plt.subplots(1, 2, figsize=(9, 4), sharey=True, constrained_layout=True)
    for file in glob_files(merged_calibration_dir(site), "*.nc"):
        df = xr.open_dataset(file)
        ppol = df["p_pol"].mean(dim="time") / (df["range"]) ** 2
        xpol = df["x_pol"].mean(dim="time") / (df["range"]) ** 2
        ax[0].plot(noise_filter(ppol), ppol.range, ".", label=period_label(df))
        ax[1].plot(noise_filter(xpol), xpol.range, ".", label=period_label(df))
        ax[0].set_xlim([-1e-14, 1e-14])
        ax[1].set_xlim([-5e-15, 5e-15])
        df.close()
    ax[0].set_xlabel("ppol/range^2")
    ax[1].set_xlabel("xpol/range^2")
    ax[0].set_ylabel("range")
    for ax_ in ax.flatten():
        ax_.grid()
        ax_.legend()
    save_figure(fig, f"calibration_noise_{site}.png")

# %% Reference per temperature bin and period
# site: (temperature bins [degC], panel rows, panel columns, figure size)
LAYOUT = {
    "vehmasmaki": (range(16, 26), 2, 5, (12, 6)),
    "hyytiala": (range(13, 15), 1, 2, (6, 3)),
    "kenttarova": (range(17, 20), 1, 3, (9, 3)),
}
cmap = plt.get_cmap("tab10")

for site, (t_range, nrows, ncols, figsize) in LAYOUT.items():
    fig, ax = plt.subplots(
        nrows,
        ncols,
        sharex=True,
        sharey=True,
        figsize=figsize,
        constrained_layout=True,
        squeeze=False,
    )
    for i, file in enumerate(glob_files(merged_calibration_dir(site), "*.nc")):
        df = xr.open_dataset(file)
        df_date = period_label(df)
        print(df_date)
        df["internal_temperature_floor"] = np.floor(df.internal_temperature)
        for ax_, t in zip(ax.flatten(), t_range):
            if t not in df["internal_temperature_floor"].values:
                continue
            df_mean, _, _ = temperature_ref(
                df.where(df.internal_temperature_floor == t)
            )
            df_plot = df_mean.sel(internal_temperature_bins=t)
            ax_.plot(df_plot.ppol_ref, df_plot.range, label=df_date, c=cmap(i))
        df.close()

    for ax_, t in zip(ax.flatten(), t_range):
        ax_.grid()
        ax_.legend(loc="upper right")
        ax_.set_xlim([-1e-14, 1e-14])
        ax_.set_title(f"T: {t}°C")
    for ax_ in ax[:, 0]:
        ax_.set_ylabel("range")
    for ax_ in ax[-1, :]:
        ax_.set_xlabel("ppol/r^2")
    add_panel_labels(ax)
    save_figure(fig, f"calibration_temperature_{site}.png")

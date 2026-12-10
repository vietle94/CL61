"""Example of one calibration period (Kenttärova, first merged file).

Raw co-polar signal and the original vs wavelet-smoothed mean and standard
deviation at 19 degC.

Output: ``img/cal_example.png``
"""

# %%
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import xarray as xr
from matplotlib.colors import LogNorm

from cl61.calibration.temperature import temperature_ref
from cl61.config import glob_files, merged_calibration_dir
from cl61.plotting import add_panel_labels, save_figure
from cl61.wavelet import noise_filter_std

site = "kenttarova"
T = 19  # [degC]

# %%
files = glob_files(merged_calibration_dir(site), "*.nc")
df = xr.open_dataset(files[0])
df_mean, df_std, _ = temperature_ref(df)

# %%
fig, ax = plt.subplots(1, 3, figsize=(9, 3), sharey=True, constrained_layout=True)
p = ax[0].pcolormesh(df.time, df.range, df.p_pol.T, norm=LogNorm(vmin=1e-7, vmax=1e-4))
fig.colorbar(p, ax=ax[0])
ax[0].set_ylabel("Range [m]")

mean, std = (
    df_mean.sel(internal_temperature_bins=T),
    df_std.sel(internal_temperature_bins=T),
)
ax[1].scatter(mean.ppol_r, df_mean.range, s=1, label="original")
ax[1].scatter(mean.ppol_ref, df_mean.range, s=1, label="smoothed")
ax[2].scatter(std.ppol_r, df_std.range, s=1, label="original")
ax[2].scatter(noise_filter_std(std.ppol_r), df_std.range, s=1, label="smoothed")

ax[0].xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
ax[0].xaxis.set_major_locator(mdates.HourLocator(interval=1))
ax[1].set_xlim(-1e-14, 1e-14)
ax[2].set_xlim(2e-14, 6e-14)
for ax_ in ax[1:]:
    ax_.grid()
    ax_.legend(loc="upper right")

add_panel_labels(ax)
save_figure(fig, "cal_example.png")

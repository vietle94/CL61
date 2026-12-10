"""Stability of the Vehmasmäki instrumental reference between calibration periods.

Mean and standard deviation of the reference at 23 and 24 degC for every
period; the lower row zooms into the first kilometre.

Output: ``img/calibration_temperature_vehmasmaki_overtime.png``
"""

# %%
import matplotlib.pyplot as plt
import numpy as np
import xarray as xr

from cl61.calibration.temperature import temperature_ref
from cl61.config import glob_files, merged_calibration_dir
from cl61.plotting import add_panel_labels, save_figure

site = "vehmasmaki"
t_range = range(23, 25)

MU = r"$\mu_{\parallel P_\mathrm{instrument}}$ [a.u.]"
SIGMA = r"$\sigma_{\parallel P_\mathrm{instrument}}$ [a.u.]"

# %%
fig, ax = plt.subplots(2, 4, sharey="row", figsize=(9, 6), constrained_layout=True)
cmap = plt.get_cmap("tab10")
for ii, file in enumerate(glob_files(merged_calibration_dir(site), "*.nc")):
    df = xr.open_dataset(file)
    df_date = df.time.values[0].astype("datetime64[D]").astype(str)
    print(df_date)
    df["internal_temperature_floor"] = np.floor(df.internal_temperature)
    for i, t in enumerate(t_range):
        if t not in df["internal_temperature_floor"].values:
            continue
        df_mean, df_std, _ = temperature_ref(
            df.where(df.internal_temperature_floor == t)
        )
        df_plot = df_mean.sel(internal_temperature_bins=t)
        df_plot_std = df_std.sel(internal_temperature_bins=t)
        style = dict(label=df_date, c=cmap(ii))
        ax_mean, ax_std = ax[:, i * 2], ax[:, i * 2 + 1]
        for row, mean_xlim in enumerate([[-1e-14, 1e-14], [-5e-14, 1.5e-13]]):
            ax_mean[row].plot(df_plot.ppol_ref, df_plot.range, **style)
            ax_mean[row].set_xlim(mean_xlim)
            ax_mean[row].set_title(f"T: {t}°C")
            ax_std[row].plot(df_plot_std.ppol_ref, df_plot_std.range, **style)
            ax_std[row].set_xlim([0.5e-14, 3e-14])
            ax_std[row].set_title(f"T: {t}°C")
            if row == 1:
                ax_mean[row].set_ylim([0, 1000])
                ax_std[row].set_ylim([0, 1000])
    df.close()

for ax_ in ax.flatten():
    ax_.grid()
    ax_.legend(loc="upper right")
ax[0, 0].set_ylabel("Range [m]")
ax[1, 0].set_ylabel("Range [m]")
for ax_ in ax[:, [0, 2]].flatten():
    ax_.set_xlabel(MU)
for ax_ in ax[:, [1, 3]].flatten():
    ax_.set_xlabel(SIGMA)

add_panel_labels(ax)
for ax_ in ax.flatten():
    ax_.xaxis.get_offset_text().set_fontsize(8)
save_figure(fig, f"calibration_temperature_{site}_overtime.png", dpi=300)

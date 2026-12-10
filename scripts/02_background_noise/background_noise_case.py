"""Background-noise detection for one day (Kenttärova, 2024-03-28).

Signal-free gates are found with :func:`cl61.noise.noise_detection`; the mean
and variance of the remaining background are shown per 2 km range bin.

Output: ``img/20240328_bk_noise.png``
"""

# %%
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd
import xarray as xr
from matplotlib.colors import LogNorm

from cl61.config import glob_files, studycase_dir
from cl61.noise import noise_detection
from cl61.plotting import add_panel_labels, save_figure

# %%
df = xr.open_mfdataset(
    glob_files(studycase_dir("kenttarova", "20240328"), "*.nc"),
    preprocess=noise_detection,
)

# %%
df_noise = df.where(df["noise"])
df_noise["p_pol"] = df_noise["p_pol"] / (df["range"] ** 2)
df_noise["x_pol"] = df_noise["x_pol"] / (df["range"] ** 2)
grp_range = df_noise[["p_pol", "x_pol"]].groupby_bins(
    "range", [4000, 6000, 8000, 10000, 12000, 14000]
)
grp_mean = grp_range.mean(dim=["range"], skipna=False)
grp_std = grp_range.std(dim=["range"], skipna=False)

# %%
fig, ax = plt.subplots(
    4, 2, constrained_layout=True, figsize=(12, 8), sharex=True, sharey="row"
)
norm = dict(vmin=1e-7, vmax=1e-4)
panels = [
    (ax[0, 0], df["p_pol"], r"$^\parallel\beta'$ [a.u.]"),
    (ax[0, 1], df["x_pol"], r"$^\perp\beta'$ [a.u.]"),
    (ax[1, 0], df["p_pol"].where(df["noise"]), r"$^\parallel\beta'$ [a.u.]"),
    (ax[1, 1], df["x_pol"].where(df["noise"]), r"$^\perp\beta'$ [a.u.]"),
]
for ax_, data, label in panels:
    p = ax_.pcolormesh(df["time"], df["range"], data.T, norm=LogNorm(**norm))
    cbar = fig.colorbar(p, ax=ax_)
    cbar.ax.set_ylabel(label)
ax[0, 0].set_xlim(df.time.values[0], df.time.values[-1] + pd.Timedelta(minutes=5))

for x in grp_mean.range_bins.values:
    label = f"{x.left}-{x.right}"
    style = dict(alpha=0.5, label=label)
    ax[2, 0].plot(grp_mean.time, grp_mean.sel(range_bins=x).p_pol, ".", **style)
    ax[2, 1].plot(grp_mean.time, grp_mean.sel(range_bins=x).x_pol, ".", **style)
    ax[3, 0].plot(grp_std.time, grp_std.sel(range_bins=x).p_pol ** 2, ".", **style)
    ax[3, 1].plot(grp_std.time, grp_std.sel(range_bins=x).x_pol ** 2, ".", **style)

ax[0, 0].set_ylabel("Range [m]")
ax[1, 0].set_ylabel("Range [m]")
ax[2, 0].set_ylabel(r"$\mu_{\parallel P_\mathrm{res}}$ [a.u.]")
ax[2, 1].set_ylabel(r"$\mu_{\perp P_\mathrm{res}}$ [a.u.]")
ax[3, 0].set_ylabel(r"$\sigma²_{\parallel P_\mathrm{res}}$ [a.u.]")
ax[3, 1].set_ylabel(r"$\sigma²_{\perp P_\mathrm{res}}$ [a.u.]")
ax[3, 0].set_xlabel("Time [UTC]")
ax[3, 1].set_xlabel("Time [UTC]")

handles, labels = ax[3, 1].get_legend_handles_labels()
fig.legend(handles, labels, ncol=6, loc="outside lower center", title="Range bins [m]")
for ax_ in ax.flatten()[4:]:
    ax_.grid()
    ax_.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
    ax_.xaxis.set_major_locator(mdates.HourLocator([0, 6, 12, 18, 24]))

add_panel_labels(ax, x=-0.1, y=1.1)
save_figure(fig, "20240328_bk_noise.png", dpi=300)

"""Aerosol profiles at Lindenberg before and after the laser-power drop.

Nights of 2024-03-07 and 2024-12-01 (20-24 UTC), below 8 km.

Output: ``img/aerosol_noise_lindenberg.png``
"""

# %%
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import xarray as xr
from matplotlib.colors import LogNorm

from cl61.config import glob_files, studycase_dir
from cl61.plotting import add_panel_labels, save_figure


def open_night(date, start, end):
    df = xr.open_mfdataset(glob_files(studycase_dir("lindenberg", date), "*.nc"))
    return df.sel(time=slice(start, end)).sel(range=slice(0, 8000))


df_before = open_night("20240307", "2024-03-07 20:00:00", "2024-03-08 00:00:00")
df_after = open_night("20241201", "2024-12-01 20:00:00", "2024-12-02 00:00:00")

# %%
profile_before = df_before["p_pol"].mean(dim="time")
profile_after = df_after["p_pol"].mean(dim="time")

fig, ax = plt.subplots(1, 3, figsize=(12, 4), constrained_layout=True, sharey=True)
for ax_, df, title in [
    (ax[0], df_before, "2024-03-07"),
    (ax[1], df_after, "2024-12-02"),
]:
    p = ax_.pcolormesh(
        df["time"], df["range"], df["p_pol"].T, norm=LogNorm(vmin=1e-7, vmax=1e-4)
    )
    fig.colorbar(p, ax=ax_, label=r"$\beta'$ [a.u.]")
    ax_.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
    ax_.xaxis.set_major_locator(mdates.HourLocator(interval=2))
    ax_.set_title(title, weight="bold")
    ax_.set_xlabel("Time [UTC]")
ax[0].set_ylabel("Range [m]")

ax[2].plot(profile_before, profile_before.range, ".", label="2024-03-07", zorder=1)
ax[2].plot(profile_after, profile_after.range, ".", label="2024-12-02", zorder=0)
ax[2].set_xlabel(r"$\beta'$ [a.u.]")
ax[2].set_xlim([-1e-6, 2e-6])
ax[2].legend()
ax[2].grid()

add_panel_labels(ax, y=1.03)
save_figure(fig, "aerosol_noise_lindenberg.png")

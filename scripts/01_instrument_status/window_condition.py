"""Window condition, window blower/heater and internal dew point.

Outputs:
- ``img/window_condition_study_case_vehmasmaki.png``: case of 2023-05-19
- ``img/window_condition_vehmasmaki.png``: hourly window condition, Vehmasmäki
- ``img/window_condition_hyytiala.png``: hourly window condition, Hyytiälä

The ambient temperature comes from FMI open-data downloads (Kuopio Savilahti
weather station), stored as ``data/fmi/kuopio_savilahti_<YYYYMMDD>.csv``.
"""

# %%
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import numpy as np
import pandas as pd
import xarray as xr
from matplotlib.colors import LogNorm

from cl61.config import REPO_DATA_DIR, glob_files, site_dir, studycase_dir
from cl61.io import read_window_condition
from cl61.plotting import add_panel_labels, save_figure

# Observations downloaded from https://en.ilmatieteenlaitos.fi/download-observations
FMI_KUOPIO = {
    date: REPO_DATA_DIR / "fmi" / f"kuopio_savilahti_{date}.csv"
    for date in ["20230519", "20241027"]
}


def get_dew_point_c(t_air_c, rel_humidity):
    """Dew point [degC] from air temperature [degC] and relative humidity [%]."""
    A = 17.27
    B = 237.7
    alpha = ((A * t_air_c) / (B + t_air_c)) + np.log(rel_humidity / 100.0)
    return (B * alpha) / (A - alpha)


def read_fmi_observations(path):
    """FMI open-data CSV with a ``datetime`` column built from its date fields."""
    t = pd.read_csv(path)
    t["Year"] = t["Year"].astype(str)
    t["Month"] = t["Month"].astype(str).str.zfill(2)
    t["Day"] = t["Day"].astype(str).str.zfill(2)
    t["Time [UTC]"] = t["Time [UTC]"].astype(str)
    t["datetime"] = pd.to_datetime(
        t["Year"] + "-" + t["Month"] + "-" + t["Day"] + " " + t["Time [UTC]"]
    )
    return t


def read_diag_day(date):
    df = pd.read_csv(site_dir("vehmasmaki", "Diag") / f"{date}.csv")
    df["datetime"] = pd.to_datetime(df["datetime"])
    return df


# %% Study case Vehmasmaki 2023-05-19
date = "20230519"
df_full = xr.open_mfdataset(glob_files(studycase_dir("vehmasmaki", date), "*.nc"))
df_full = df_full.sel(range=slice(0, 10000))

fig, ax = plt.subplots(3, 2, figsize=(12, 6), sharex=True, constrained_layout=True)
p = ax[0, 0].pcolormesh(
    df_full["time"],
    df_full["range"],
    df_full["beta_att"].T,
    norm=LogNorm(vmin=1e-7, vmax=1e-5),
)
ax[0, 0].set_ylabel("Range [m]")
fig.colorbar(p, ax=ax[0, 0], label=r"$\beta'$ [a.u.]")

df = read_diag_day(date)
dp = get_dew_point_c(df["internal_temperature"].values, df["internal_humidity"].values)
t = read_fmi_observations(FMI_KUOPIO[date])

ax[1, 0].plot(df["datetime"], df["window_condition"], ".")
ax[1, 0].yaxis.set_major_formatter(mtick.PercentFormatter(xmax=100))
ax[1, 0].set_ylabel("Window condition")

ax[2, 0].plot(df["datetime"], df["window_blower_heater"], ".")
ax[2, 0].set_ylabel("Window blower heater")
ax[2, 0].set_yticks([0, 1])
ax[2, 0].set_yticklabels(["Off", "On"])

ax[0, 1].plot(df["datetime"], df["internal_temperature"], ".")
ax[0, 1].set_ylabel("Internal temperature [°C]")

ax[1, 1].plot(df["datetime"], df["internal_humidity"], ".")
ax[1, 1].set_ylabel("Internal humidity [%]")
ax[1, 1].tick_params(axis="y")

ax[2, 1].plot(df["datetime"], dp, ".", label="Internal dew point")
ax[2, 1].plot(t["datetime"], t["Air temperature [°C]"], ".", label="Air temperature")
ax[2, 1].legend()
ax[2, 1].set_ylabel("T [°C]")

ax[0, 0].xaxis.set_major_formatter(mdates.DateFormatter("%Y\n%m-%d\n%H:%M"))

add_panel_labels(ax)
for ax_ in ax.flatten():
    ax_.grid()
save_figure(fig, "window_condition_study_case_vehmasmaki.png", dpi=300)

# %% Window condition time series, Vehmasmaki
df = read_window_condition("vehmasmaki")

fig, ax = plt.subplots(figsize=(6, 2))
ax.scatter(df["datetime"], df["window_condition"], alpha=0.5, s=5, edgecolors="None")
ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
ax.xaxis.set_major_locator(mdates.MonthLocator(interval=6))
ax.set_ylim(70, 105)
ax.set_axisbelow(True)
ax.grid()
ax.set_ylabel("Window condition")
ax.yaxis.set_major_formatter(mtick.PercentFormatter(xmax=100))
save_figure(fig, "window_condition_vehmasmaki.png", dpi=300)

# %% Window condition time series, Hyytiala
site = "hyytiala"
df = read_window_condition(site)

fig, ax = plt.subplots(figsize=(9, 3))
ax.scatter(df["datetime"], df["window_condition"], alpha=0.5, s=5, edgecolors="None")
ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
ax.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
ax.set_ylim(70, 105)
ax.set_axisbelow(True)
ax.grid()
ax.set_ylabel("Window condition")
save_figure(fig, f"window_condition_{site}.png", dpi=300)

# %% Study case Vehmasmaki 2024-10-27 (not saved)
date = "20241027"
df = xr.open_mfdataset(glob_files(studycase_dir("vehmasmaki", date), "*.nc"))

fig, ax = plt.subplots(4, 1, figsize=(12, 6), sharex=True, constrained_layout=True)
p = ax[0].pcolormesh(
    df["time"],
    df["range"],
    df["p_pol"].T,
    norm=LogNorm(vmin=1e-7, vmax=1e-5),
)
fig.colorbar(p, ax=ax[0], label=r"$\beta$ [m-1 sr-1]")

df = read_diag_day(date)
dp = get_dew_point_c(df["internal_temperature"].values, df["internal_humidity"].values)
t = read_fmi_observations(FMI_KUOPIO[date])

ax[1].scatter(df["datetime"], df["window_condition"], alpha=0.5, s=5, edgecolors="None")
ax[3].plot(df["datetime"], df["window_blower_heater"], ".")
ax[3].grid()
ax[2].plot(df["datetime"], dp, ".", label="Internal dew point")
ax[2].plot(t["datetime"], t["Air temperature [°C]"], ".", label="Air temperature")
ax[2].legend()
ax[2].set_ylabel("Temperature [°C]")
ax[1].set_ylabel("Window condition")
ax[3].set_ylabel("Window blower heater")
ax[1].grid()
ax[2].grid()
ax[0].xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))

# %% Window condition after 2024-10-15, Vehmasmaki (not saved)
df = read_window_condition("vehmasmaki", after="2024-10-15")

fig, ax = plt.subplots(figsize=(9, 3))
ax.scatter(df["datetime"], df["window_condition"], alpha=0.5, s=5, edgecolors="None")
ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
ax.xaxis.set_major_locator(mdates.MonthLocator(interval=6))
ax.set_ylim(70, 105)
ax.set_axisbelow(True)
ax.grid()
ax.set_ylabel("Window condition")

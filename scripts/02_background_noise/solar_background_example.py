"""Daytime (solar) background compared to the instrumental background.

Kenttärova 2024-03-05, 11-13 UTC: mean and variance of the measured profiles
next to the molecular signal and the instrumental reference at 18 degC.

Output: ``img/solar_example.png``
"""

# %%
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import xarray as xr
from matplotlib.colors import LogNorm
from matplotlib.ticker import FuncFormatter

from cl61 import retrieval
from cl61.calibration.temperature import temperature_ref
from cl61.config import glob_files, merged_calibration_dir, studycase_dir
from cl61.io import open_overlap
from cl61.plotting import add_panel_labels, save_figure

site = "kenttarova"
CALIBRATION_TEMPERATURE = 18  # [degC]

# %% Instrumental reference (third merged calibration file, file-system order)
files = glob_files(merged_calibration_dir(site), "*.nc")
df = xr.open_dataset(files[2])
df_mean, df_std, _ = temperature_ref(df)
overlap = open_overlap(site)

# %% Study case
file_dir = studycase_dir(site, "20240305")
df_case_full = xr.open_mfdataset(f"{file_dir}/*.nc")
df_case_full = df_case_full.sel(time=slice("2024-03-05T11:00", "2024-03-05T16:00"))
df_case = df_case_full.sel(time=slice("2024-03-05T11:00", "2024-03-05T13:00"))
df_case = df_case.isel(range=slice(1, None))
df_case["ppol_r"] = df_case["p_pol"] / (df_case["range"] ** 2)
df_case["xpol_r"] = df_case["x_pol"] / (df_case["range"] ** 2)
df_case_mean = df_case.mean(dim="time", skipna=True)
df_case_std = df_case.std(dim="time", skipna=True)

# %% Molecular signal
model = xr.open_dataset(file_dir / "weather" / "20240305_kenttarova_ecmwf.nc")
model = model.sel(time=slice("2024-03-05T11:00", "2024-03-05T13:00")).mean(dim="time")
model = model.swap_dims({"level": "height"})
model = model[["temperature", "pressure", "q"]]
model = model.drop_vars("level")
model = model.sel(height=slice(None, 15000))
model = model.interp(height=df_mean.sel(range=slice(100, 15000)).range)
mol_scatter = retrieval.molecular_backscatter(
    np.pi,
    model["temperature"],
    model["pressure"] / 100,  # Pa to hPa
)
# NOTE: wavelength given in nm and CO2 = 380 ppmv here (0.91055 um and 425 ppmv
# elsewhere); kept as in the published figure.
mol_depo = retrieval.molecular_depo(model["q"], wavelength=910.55, co2=380)
mol_scatter = retrieval.attenuated_molecular_backscatter(mol_scatter / 1000)

mol_ppol = mol_scatter * (1 - mol_depo)
mol_xpol = mol_scatter * mol_depo

# %%
fig = plt.figure(layout="constrained", figsize=(16, 9))
ax_dict = fig.subplot_mosaic(
    [
        ["time", "time", "time", "time"],
        ["mean_case", "mean_case_x", "mean_cal", "mean_cal_x"],
        ["std_case", "std_case_x", "std_cal", "std_cal_x"],
    ],
    sharey=True,
)
p = ax_dict["time"].pcolormesh(
    df_case_full["time"],
    df_case_full["range"],
    df_case_full["p_pol"].T,
    norm=LogNorm(vmin=1e-7, vmax=1e-4),
)
fig.colorbar(p, ax=ax_dict["time"], label=r"$^\parallel\beta'$ [a.u.]")
ax_dict["time"].xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
ax_dict["time"].xaxis.set_major_locator(mdates.HourLocator(interval=1))
ax_dict["time"].set_ylabel("Range [km]")
ax_dict["time"].set_xlabel("Time [UTC]")

# Mean of the study case
ax_dict["mean_case"].scatter(
    df_case_mean.p_pol, df_case_mean.range, s=1, label=r"$\mu_{^\parallel\beta'}$"
)
ax_dict["mean_case"].scatter(
    mol_ppol, mol_ppol.height, s=1, label=r"$^\parallel\beta'_{mol}$", c="C3"
)
ax_dict["mean_case"].set_xlabel(r"$\mu_{^\parallel\beta'}$ [a.u.]")
ax_dict["mean_case"].set_ylabel("Range [km]")
ax_dict["mean_case"].legend(loc="upper right")

ax_dict["mean_case_x"].scatter(
    df_case_mean.x_pol, df_case_mean.range, s=1, label=r"$\mu_{^\perp\beta'}$"
)
ax_dict["mean_case_x"].scatter(
    mol_xpol, mol_xpol.height, s=1, label=r"$^\perp\beta'_{mol}$", c="C3"
)
ax_dict["mean_case_x"].legend(loc="upper right")
ax_dict["mean_case_x"].set_xlabel(r"$\mu_{^\perp\beta'}$ [a.u.]")

# Mean of the instrumental reference
cal_mean = df_mean.sel(internal_temperature_bins=CALIBRATION_TEMPERATURE)
for key, var, label in [
    ("mean_cal", "p_pol", r"$\mu_{\parallel P_\mathrm{instrument} O(r)}$ [a.u.]"),
    ("mean_cal_x", "x_pol", r"$\mu_{\perp P_\mathrm{instrument} O(r)}$ [a.u.]"),
]:
    ax_dict[key].scatter(
        cal_mean[var] / (df_mean.range**2) * overlap.fillna(1),
        df_mean.range,
        s=1,
        c="C0",
    )
    ax_dict[key].set_xlabel(label)

# Variance of the study case
ax_dict["std_case"].scatter(df_case_std.ppol_r**2, df_case_std.range, s=1)
ax_dict["std_case"].set_xlabel(r"$\sigma²_{^\parallel\beta'/r²}$ [a.u.]")
ax_dict["std_case"].set_ylabel("Range [km]")

ax_dict["std_case_x"].scatter(df_case_std.xpol_r**2, df_case_std.range, s=1)
ax_dict["std_case_x"].set_xlabel(r"$\sigma²_{^\perp\beta'/r²}$ [a.u.]")

# Variance of the instrumental reference
cal_std = df_std.sel(internal_temperature_bins=CALIBRATION_TEMPERATURE)
for key, var, label in [
    ("std_cal", "ppol_r", r"$\sigma²_{\parallel P_\mathrm{instrument} O(r)}$ [a.u.]"),
    ("std_cal_x", "xpol_r", r"$\sigma²_{\perp P_\mathrm{instrument} O(r)}$ [a.u.]"),
]:
    ax_dict[key].scatter(cal_std[var] ** 2 * overlap.fillna(1) ** 2, df_std.range, s=1)
    ax_dict[key].set_xlabel(label)

# %% Axes
for x in ["mean_case", "mean_case_x"]:
    ax_dict[x].set_xlim(-5e-7, 5e-7)
ax_dict["mean_cal"].set_xlim(-1e-14, 10e-14)
ax_dict["mean_cal_x"].set_xlim(-1e-14, 10e-14)
for x in ["std_case", "std_case_x", "std_cal", "std_cal_x"]:
    ax_dict[x].set_xlim(4e-28, 36e-28)

add_panel_labels(list(ax_dict.values()))
for name, ax_ in ax_dict.items():
    if name != "time":
        ax_.grid()
    ax_.yaxis.set_major_formatter(FuncFormatter(lambda x, pos: f"{x / 1000:.0f}"))
    ax_.set_ylim(0, 14000)
save_figure(fig, "solar_example.png", dpi=300)

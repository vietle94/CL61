"""Instrumental-background correction of a Vehmasmäki study case (2024-12-09).

Reference: calibration period 2024-11-27, by internal temperature.

Outputs:
- ``img/studycase_vehmasmaki_20241209_timeseries.png``: original vs corrected
  co-polar signal (in the original script this figure was overwritten by
  the next one, which used the same file name)
- ``img/studycase_vehmasmaki_20241209.png``: one profile before/after
  correction and the reference
"""

# %%
import matplotlib.pyplot as plt
import numpy as np
import xarray as xr
from matplotlib.colors import LogNorm

from cl61.calibration.temperature import temperature_ref
from cl61.config import merged_calibration_dir, studycase_dir
from cl61.io import load_studycase
from cl61.plotting import add_panel_labels, save_figure

# %%
df_sample = load_studycase(
    studycase_dir("vehmasmaki", "20241209"), "20241209 000000", "20241209 120000"
)

df = xr.open_dataset(merged_calibration_dir("vehmasmaki") / "20241127.nc")
df_mean, _, _ = temperature_ref(df)

full_T = dict(internal_temperature_bins=np.arange(-10, 40))
df_mean_full, _ = xr.align(
    df_mean, xr.DataArray(dims=full_T, coords=full_T), join="outer"
)
df_mean_ref_sample = df_mean_full.sel(
    internal_temperature_bins=df_sample.internal_temperature_bins
).drop_vars("internal_temperature_bins")

# %%
for pol, ref, corrected in [
    ("p_pol", "ppol_ref", "ppol_c"),
    ("x_pol", "xpol_ref", "xpol_c"),
]:
    df_sample[corrected] = (
        df_sample[pol] - df_mean_ref_sample[ref] * df_mean_ref_sample["range"] ** 2
    )

# %%
fig, ax = plt.subplots(1, 2, figsize=(9, 4), sharey=True, constrained_layout=True)
for ax_, var in zip(ax, ["p_pol", "ppol_c"]):
    ax_.pcolormesh(
        df_sample.time,
        df_sample.range,
        df_sample[var].T,
        shading="nearest",
        norm=LogNorm(vmin=1e-7, vmax=1e-4),
    )
save_figure(fig, "studycase_vehmasmaki_20241209_timeseries.png")

# %%
profile = df_sample.isel(time=2)
ref_profile = df_mean.sel(internal_temperature_bins=profile.internal_temperature_bins)

fig, ax = plt.subplots(1, 3, sharey=True, figsize=(9, 3), sharex=True)
ax[0].plot(profile.ppol_r, df_sample.range, ".")
ax[1].plot(profile.ppol_r - ref_profile.ppol_ref, df_sample.range, ".")
ax[2].plot(ref_profile.ppol_ref, df_sample.range, ".")
ax[0].set_xlim([-2e-13, 5e-14])

add_panel_labels(ax, y=1.03)
for ax_ in ax.flatten():
    ax_.grid()
save_figure(fig, "studycase_vehmasmaki_20241209.png")

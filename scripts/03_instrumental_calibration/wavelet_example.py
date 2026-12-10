"""Original vs wavelet-filtered instrumental reference at 10, 20 and 30 degC.

Kenttärova, all calibration periods.

Output: ``img/wavelet_example.png``
"""

# %%
import matplotlib.pyplot as plt
import xarray as xr

from cl61.calibration.temperature import temperature_ref
from cl61.config import glob_files, merged_calibration_dir
from cl61.plotting import add_panel_labels, save_figure

df = xr.open_mfdataset(glob_files(merged_calibration_dir("kenttarova"), "*.nc"))
df_mean, df_std, _ = temperature_ref(df)

# %%
fig, ax = plt.subplots(1, 3, figsize=(9, 4), constrained_layout=True, sharey=True)
for ax_, t in zip(ax.flatten(), [10, 20, 30]):
    ax_.plot(
        df_mean["ppol_r"].sel(internal_temperature_bins=t),
        df_mean["range"],
        label="original",
    )
    ax_.plot(
        df_mean["ppol_ref"].sel(internal_temperature_bins=t),
        df_mean["range"],
        label="filtered",
    )
    ax_.legend(loc="upper right")
    ax_.set_xlabel("ppol/r^2")
    ax_.set_xlim([-1e-14, 1e-14])
    ax_.grid()

add_panel_labels(ax, y=1.03)
save_figure(fig, "wavelet_example.png")

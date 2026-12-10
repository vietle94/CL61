"""Number of calibration profiles per internal-temperature bin and period.

Output: ``img/calibration_temperature.png``
"""

# %%
import matplotlib.pyplot as plt
import numpy as np
import xarray as xr

from cl61.calibration.temperature import TEMPERATURE_EDGES
from cl61.config import glob_files, merged_calibration_dir
from cl61.plotting import add_panel_labels, save_figure

# %%
fig, axes = plt.subplots(1, 3, figsize=(10, 4), constrained_layout=True, sharex=True)
xlim = [0, 0]
for ax, site in zip(axes.flatten(), ["vehmasmaki", "hyytiala", "kenttarova"]):
    temp_range = TEMPERATURE_EDGES
    bottom = np.zeros(temp_range[:-1].size)
    for file in glob_files(merged_calibration_dir(site), "*.nc"):
        df = xr.open_dataset(file)
        plot_time = df.time.values[0].astype("datetime64[D]").astype(str)
        df_count = (
            df[["internal_temperature"]]
            .groupby_bins("internal_temperature", temp_range, labels=temp_range[:-1])
            .count(dim="time")
        )
        internal_temperature = np.nan_to_num(df_count.internal_temperature.values)
        ax.bar(
            df_count.internal_temperature_bins.values,
            internal_temperature,
            bottom=+bottom,
            label=plot_time,
        )
        bottom += np.nan_to_num(internal_temperature)
        df.close()
    ax.set_ylabel("Count")
    ax.set_xlabel("Internal temperature (°C)")
    ax.legend(
        bbox_to_anchor=(0.0, -0.3, 1.0, 0.102),
        loc="upper left",
        ncols=2,
        mode="expand",
        borderaxespad=0.0,
    )
    ax.grid()
    # x-limits: one bin either side of the occupied bins, common to all panels
    lim_index = (np.nonzero(bottom)[0][0] - 1, np.nonzero(bottom)[0][-1] + 1)
    new_xlim = [temp_range[x] for x in lim_index]
    xlim[0] = min(xlim[0], new_xlim[0])
    xlim[1] = max(xlim[1], new_xlim[1])
    ax.tick_params(axis="x", which="minor")
ax.set_xlim(xlim)
add_panel_labels(axes, y=1.03)
save_figure(fig, "calibration_temperature.png", dpi=300)

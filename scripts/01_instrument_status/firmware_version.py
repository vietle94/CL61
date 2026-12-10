"""Firmware (software) version over the measurement period at each site.

Output: ``img/sw_version.png``
"""

# %%
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd

from cl61.config import site_dir
from cl61.io import read_csv_folder
from cl61.plotting import add_panel_labels, save_figure

# %%
fig, ax = plt.subplots(
    2, 2, figsize=(9, 6), sharex=True, sharey=True, constrained_layout=True
)
for site, ax_ in zip(
    ["hyytiala", "vehmasmaki", "kenttarova", "lindenberg"], ax.flatten()
):
    df = read_csv_folder(site_dir(site, "sw"))
    df["datetime"] = pd.to_datetime(df["datetime"], format="mixed")
    ax_.plot(df["datetime"], df["sw_version"], ".")
    ax_.xaxis.set_major_locator(mdates.MonthLocator(6, 12))
    ax_.grid()
    ax_.set_title(site.capitalize(), weight="bold")

add_panel_labels(ax, y=1.03)
ax[0, 0].set_ylabel("SW Version")
ax[1, 0].set_ylabel("SW Version")
save_figure(fig, "sw_version.png")

"""Profile integration time over the measurement period at each site.

Output: ``img/integration_cal.png``
"""

# %%
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd

from cl61.config import SITES, site_dir
from cl61.io import read_csv_folder
from cl61.plotting import save_figure

# %%
fig, ax = plt.subplots(
    2, 2, figsize=(9, 4), sharex=True, sharey=True, constrained_layout=True
)
for site, ax_ in zip(SITES, ax.flatten()):
    df = read_csv_folder(site_dir(site, "Integration"))
    df["datetime"] = pd.to_datetime(df["datetime"], format="mixed")
    # integration time from the file attributes: df["integration"]
    ax_.plot(df["datetime"], df["integration_t"], ".", label="Integration_cal")
    ax_.grid()
    ax_.legend()
    ax_.set_title(site.capitalize(), weight="bold")
    ax_.xaxis.set_major_locator(mdates.MonthLocator(6, 12))
    ax_.set_ylim([0, 15])
save_figure(fig, "integration_cal.png")

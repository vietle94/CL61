"""Hourly internal relative humidity of the Vehmasmäki instrument.

Output: ``img/RH_vehmasmaki.png``
"""

# %%
import matplotlib.pyplot as plt
import pandas as pd

from cl61.config import glob_files, site_dir
from cl61.plotting import save_figure


def hourly_internal_humidity(file):
    df = pd.read_csv(file)
    if "internal_humidity" not in df.columns:
        return None
    df["datetime"] = pd.to_datetime(df["datetime"])
    df = df[df["datetime"] > "2021-06-01"]
    return (
        df.set_index("datetime")
        .resample("1h")
        .mean(numeric_only=True)["internal_humidity"]
        .reset_index()
    )


df = pd.concat(
    [
        hourly_internal_humidity(f)
        for f in glob_files(site_dir("vehmasmaki", "Diag"), "*.csv")
    ],
    ignore_index=True,
)

# %%
fig, ax = plt.subplots(figsize=(10, 3))
ax.scatter(df["datetime"], df["internal_humidity"], alpha=0.1, s=1)
ax.grid()
ax.set_ylabel("RH [%]")
save_figure(fig, "RH_vehmasmaki.png")

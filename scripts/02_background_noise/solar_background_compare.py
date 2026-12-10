"""Variance of the co-polar signal / r^2 at night, at noon and in the evening.

Kenttärova, 2024-03-05 00-02 UTC and 14-15 UTC, and 2024-03-06 20-22 UTC.

Output: ``img/solar_compare.png``
"""

# %%
import matplotlib.pyplot as plt
import xarray as xr

from cl61.config import studycase_dir
from cl61.plotting import add_panel_labels, save_figure

site = "kenttarova"
PERIODS = [
    ("20240305", "2024-03-05T00:00", "2024-03-05T02:00"),
    ("20240305", "2024-03-05T14:00", "2024-03-05T15:00"),
    ("20240306", "2024-03-06T20:00", "2024-03-06T22:00"),
]


def ppol_r_std(df_full, start, end):
    """Standard deviation over time of p_pol / r^2 (first gate dropped)."""
    df_case = df_full.sel(time=slice(start, end))
    df_case = df_case.isel(range=slice(1, None))
    df_case["ppol_r"] = df_case["p_pol"] / (df_case["range"] ** 2)
    return df_case.std(dim="time", skipna=True)


# %%
fig, ax = plt.subplots(1, 3, sharey=True, figsize=(9, 4))
for ax_, (date, start, end) in zip(ax, PERIODS):
    df_full = xr.open_mfdataset(f"{studycase_dir(site, date)}/*.nc")
    df_case_std = ppol_r_std(df_full, start, end)
    ax_.plot(df_case_std.ppol_r**2, df_case_std.range, ".")
    ax_.set_xlim(4e-28, 1e-26)
ax[0].set_ylabel("Range [km]")

add_panel_labels(ax)
for ax_ in ax:
    ax_.set_ylim(0, 14000)
    ax_.grid()
    ax_.set_xlabel(r"$\sigma²_{^\parallel\beta'/r²}$ [a.u.]")
save_figure(fig, "solar_compare.png")

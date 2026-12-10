"""Cloud profiles at Lindenberg before and after recalibration.

2024-03-03 and 2024-11-16, 16:30-17:00 UTC, below 4 km. The calibrated
profiles use factors 1.5 and 0.6.

Output: ``img/studycase_lindenberg_corrected.png``
"""

# %%
import matplotlib.pyplot as plt
import xarray as xr

from cl61.config import glob_files, studycase_dir
from cl61.plotting import add_panel_labels, save_figure

# date folder, time window, calibration factor, panel title
CASES = [
    ("20240303", "2024-03-03 16:30:00", "2024-03-03 17:00:00", 1.5, "2024-03-03"),
    ("20241116", "2024-11-16 16:30:00", "2024-11-16 17:00:00", 0.6, "2024-11-16"),
]

# %%
fig, ax = plt.subplots(
    1, 2, figsize=(7, 3), constrained_layout=True, sharey=True, sharex=True
)
style = dict(alpha=0.5, edgecolor="none", s=20)
for ax_, (date, start, end, factor, title) in zip(ax, CASES):
    df = xr.open_mfdataset(glob_files(studycase_dir("lindenberg", date), "*.nc"))
    df = df.sel(time=slice(start, end)).sel(range=slice(0, 4000))
    profile = df["p_pol"].mean(dim="time")
    ax_.scatter(profile, profile.range, label="uncalibrated", **style)
    ax_.scatter(profile * factor, profile.range, label="calibrated", **style)
    ax_.set_title(title, weight="bold")
ax[0].set_xlim([-5e-7, 2e-6])

add_panel_labels(ax, y=1.03)
for ax_ in ax.flatten():
    ax_.legend()
    ax_.grid()
    ax_.set_xlabel(r"$^\parallel \beta'$ [a.u.]")
save_figure(fig, "studycase_lindenberg_corrected.png")

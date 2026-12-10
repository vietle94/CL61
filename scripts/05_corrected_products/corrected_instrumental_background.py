"""Profiles before and after the instrumental-background correction.

Kenttärova, 2023-10-02, mean of 12:30-13:30 UTC.

Output: ``img/corrected_instrumental_profiles.png``
"""

# %%
import matplotlib.pyplot as plt

from cl61.plotting import add_panel_labels, save_figure
from cl61.products import corrected_products

df_sample = corrected_products("kenttarova", "2023-10-02T11:00", "2023-10-02T15:00")
df_plot = df_sample.sel(time=slice("2023-10-02T12:30", "2023-10-02T13:30")).mean(
    dim="time"
)

# %%
fig, ax = plt.subplots(1, 3, figsize=(9, 3), constrained_layout=True, sharey=True)
r2 = df_plot.range**2
ax[0].plot(df_plot["xpol_r"] * r2, df_plot.range, label=r"$^\perp \beta'$")
ax[0].plot(
    df_plot["xpol_c"] * r2, df_plot.range, label=r"$^\perp \beta'_\mathrm{corrected}$"
)
ax[0].set_xlim(-1e-9, 5e-9)
ax[0].set_xlabel(r"$^\perp \beta'$ [a.u.]")

ax[1].plot(df_plot["ppol_r"] * r2, df_plot.range, label=r"$^\parallel \beta'$")
ax[1].plot(
    df_plot["ppol_c"] * r2,
    df_plot.range,
    label=r"$^\parallel \beta'_\mathrm{corrected}$",
)
ax[1].set_xlim(-1e-7, 1e-6)
ax[1].set_xlabel(r"$^\parallel \beta'$ [a.u.]")

ax[2].plot(df_plot["depo_0"], df_plot.range, label=r"$\delta$")
ax[2].plot(df_plot["depo_c"], df_plot.range, label=r"$\delta_\mathrm{corrected}$")
ax[2].set_xlim(-0.001, 0.01)
ax[2].set_xlabel(r"$\delta$")
ax[0].set_ylabel("Range [m]")

add_panel_labels(ax, y=1.03)
for ax_ in ax.flatten():
    ax_.legend()
    ax_.set_ylim(0, 500)
    ax_.grid()
save_figure(fig, "corrected_instrumental_profiles.png", bbox_inches=None)

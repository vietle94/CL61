"""Corrected backscatter and depolarisation with uncertainties.

Kenttärova, 2024-06-04 13-17 UTC; see :func:`cl61.products.corrected_products`.

Outputs:
- ``img/studycase_depo_corrected.png``: time-height plots
- ``img/studycase_depo_corrected_profile.png``: profile at 13:00 UTC
- ``img/studycase_depo_corrected_profile_avg.png``: 13:00-13:10 UTC average
"""

# %%
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm

from cl61.plotting import add_panel_labels, save_figure
from cl61.products import corrected_products

df_sample = corrected_products("kenttarova", "2024-06-04T13:00", "2024-06-04T17:00")

# %% Time-height plots
# (row, col): variable, colour scaling, colour-bar label, y-limit
TIME_HEIGHT_PANELS = {
    (0, 0): ("beta_c", dict(norm=LogNorm(vmin=1e-7, vmax=1e-4)),
             r"$\beta'_\mathrm{v} \mathrm{~[sr^{-1}~m^{-1}]}$", None),
    (0, 1): ("beta_v_std", dict(norm=LogNorm(vmin=1e-16, vmax=1e-10)),
             r"$\sigma^2_{\beta'_\mathrm{v}} \mathrm{~[sr^{-2}~m^{-2}]}$", 4000),
    (1, 0): ("depo_c", dict(vmin=0, vmax=0.3), r"$\delta_\mathrm{v}$", None),
    (1, 1): ("depo_c_std", dict(vmin=0, vmax=0.1),
             r"$\sigma^2_{\delta_\mathrm{v}}$", 4000),
    (2, 0): ("beta_p", dict(norm=LogNorm(vmin=1e-7, vmax=1e-4)),
             r"$\beta_\mathrm{p}\mathrm{~[sr^{-1}~m^{-1}]}$", None),
    (2, 1): ("beta_p_std", dict(norm=LogNorm(vmin=1e-16, vmax=1e-12)),
             r"$\sigma^2_{\beta_\mathrm{p}}\mathrm{~[sr^{-2}~m^{-2}]}$", 1000),
    (3, 0): ("depo_aerosol", dict(vmin=0, vmax=0.3), r"$\delta_\mathrm{p}$", None),
    (3, 1): ("depo_aerosol_sigma", dict(vmin=0, vmax=0.1),
             r"$\sigma^2_{\delta_\mathrm{p}}$", 1000),
}  # fmt: skip

fig, ax = plt.subplots(
    4, 2, figsize=(12, 9), constrained_layout=True, sharey="row", sharex=True
)
for (row, col), (var, scale, label, ylim) in TIME_HEIGHT_PANELS.items():
    data = df_sample[var] if col == 0 else df_sample[var] ** 2  # right: variance
    p = ax[row, col].pcolormesh(df_sample.time, df_sample.range, data.T, **scale)
    fig.colorbar(p, ax=ax[row, col], label=label)
    if ylim is not None:
        ax[row, col].set_ylim(0, ylim)
ax[3, 0].xaxis.set_major_formatter(mdates.DateFormatter("%Y\n%m-%d\n%H:%M"))
ax[3, 0].xaxis.set_major_locator(mdates.HourLocator(interval=1))
for ax_ in ax[:, 0]:
    ax_.set_ylabel("Range [m]")

add_panel_labels(ax, y=1.03)
save_figure(fig, "studycase_depo_corrected.png")


# %% Profiles
def plot_profiles(ranges, mean, std):
    """Backscatter and depolarisation profiles with their variance.

    ``mean`` keys: beta_v, beta_p, beta_0, depo_v, depo_p, depo_0;
    ``std`` keys: beta_v, beta_p, depo_v, depo_p.
    """
    fig, ax = plt.subplots(2, 2, figsize=(9, 6), constrained_layout=True, sharey=True)
    err = dict(fmt=".", alpha=0.3)
    ax[0, 0].errorbar(
        mean["beta_v"], ranges, xerr=std["beta_v"], label=r"$\beta_\mathrm{v}'$", **err
    )
    ax[0, 0].errorbar(
        mean["beta_p"], ranges, xerr=std["beta_p"], label=r"$\beta_\mathrm{p}$", **err
    )
    ax[0, 0].plot(mean["beta_0"], ranges, ".", alpha=0.3, label=r"$\beta'$")
    ax[0, 0].set_xlim(1e-8, 4e-7)
    ax[0, 0].set_xlabel(r"$\beta\mathrm{~[sr^{-1}~m^{-1}]}$")

    ax[0, 1].plot(
        std["beta_v"] ** 2, ranges, ".", label=r"$\sigma^2_{\beta_\mathrm{v}'}$"
    )
    ax[0, 1].plot(
        std["beta_p"] ** 2, ranges, ".", label=r"$\sigma^2_{\beta_\mathrm{p}}$"
    )
    ax[0, 1].set_xlim(1e-17, 1e-14)
    ax[0, 1].set_xlabel(r"$\sigma^2_{\beta}\mathrm{~[sr^{-2}~m^{-2}]}$")

    ax[1, 0].errorbar(
        mean["depo_v"], ranges, xerr=std["depo_v"], label=r"$\delta_\mathrm{v}$", **err
    )
    ax[1, 0].errorbar(
        mean["depo_p"], ranges, xerr=std["depo_p"], label=r"$\delta_\mathrm{p}$", **err
    )
    ax[1, 0].plot(mean["depo_0"], ranges, ".", alpha=0.3, label=r"$\delta$")
    ax[1, 0].set_xlim(0, 0.3)
    ax[1, 0].set_xlabel(r"$\delta$")

    ax[1, 1].plot(
        std["depo_v"] ** 2, ranges, ".", label=r"$\sigma^2_{\delta_\mathrm{v}}$"
    )
    ax[1, 1].plot(
        std["depo_p"] ** 2, ranges, ".", label=r"$\sigma^2_{\delta_\mathrm{p}}$"
    )
    ax[1, 1].set_xlim(0, 0.1)
    ax[1, 1].set_xlabel(r"$\sigma^2_{\delta}$")

    for ax_ in ax[:, 0]:
        ax_.set_ylabel("Range [m]")
    add_panel_labels(ax, y=1.03)
    for ax_ in ax.flatten():
        ax_.legend()
        ax_.set_ylim(50, 1000)
        ax_.grid()
    return fig


MEAN_VARS = {
    "beta_v": "beta_c",
    "beta_p": "beta_p",
    "beta_0": "beta_0",
    "depo_v": "depo_c",
    "depo_p": "depo_aerosol",
    "depo_0": "depo_0",
}
STD_VARS = {
    "beta_v": "beta_v_std",
    "beta_p": "beta_p_std",
    "depo_v": "depo_c_std",
    "depo_p": "depo_aerosol_sigma",
}

# %% Single profile at 13:00 UTC
df_plot = df_sample.sel(time="2024-06-04T13:00", method="nearest")
fig = plot_profiles(
    df_plot.range,
    {k: df_plot[v] for k, v in MEAN_VARS.items()},
    {k: df_plot[v] for k, v in STD_VARS.items()},
)
save_figure(fig, "studycase_depo_corrected_profile.png")

# %% 10-minute average, 13:00-13:10 UTC
df_plot = df_sample.sel(time=slice("2024-06-04T13:00", "2024-06-04T13:10"))
n_time = df_plot.time.size
fig = plot_profiles(
    df_plot.range,
    {k: df_plot[v].mean(dim="time") for k, v in MEAN_VARS.items()},
    {
        k: np.sqrt((df_plot[v] ** 2).sum(dim="time")) / n_time
        for k, v in STD_VARS.items()
    },
)
save_figure(fig, "studycase_depo_corrected_profile_avg.png")

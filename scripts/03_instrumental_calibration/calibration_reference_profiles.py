"""Temperature-binned instrumental reference (mean and variance) of each site.

Only temperature bins with more than 200 profiles are shown; colours go
from cold (blue) to warm (red).

Outputs, for each site:
- ``img/calibration_all_<site>.png``: x overlap function, full range
- ``img/calibration_1k_<site>.png``: x overlap function, below 1 km
- ``img/calibration_all_no_range_<site>.png``: x r^2 (attenuated backscatter)
- ``img/calibration_1k_no_range_<site>.png``: x r^2, below 1 km

and the three sites side by side, ``img/calibration_<name>_combined.png``
(``all`` and ``1k`` in the manuscript, ``all_no_range`` and ``1k_no_range`` in
the supplement).
"""

# %%
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import xarray as xr
from PIL import Image

from cl61.calibration.temperature import temperature_ref
from cl61.config import IMG_DIR, glob_files, merged_calibration_dir
from cl61.io import open_overlap
from cl61.plotting import add_panel_labels, save_figure

SITES = ["vehmasmaki", "hyytiala", "kenttarova"]
MIN_PROFILES = 200

PANEL_LABELS = {
    "vehmasmaki": ["a", "b", "c", "d"],
    "hyytiala": ["e", "f", "g", "h"],
    "kenttarova": ["i", "j", "k", "l"],
}
LABELS_OVERLAP = [
    r"$\mu_{\parallel P_\mathrm{instrument} O(r)}$ [a.u.]",
    r"$\sigma²_{\parallel P_\mathrm{instrument} O(r)}$ [a.u.]",
    r"$\mu_{\perp P_\mathrm{instrument} O(r)}$ [a.u.]",
    r"$\sigma²_{\perp P_\mathrm{instrument} O(r)}$ [a.u.]",
]
LABELS_BETA = [
    r"$\mu_{^\parallel\beta'}$ [a.u.]",
    r"$\sigma²_{^\parallel\beta'}$ [a.u.]",
    r"$\mu_{^\perp\beta'}$ [a.u.]",
    r"$\sigma²_{^\perp\beta'}$ [a.u.]",
]

# x-limits per site: [[mean min, mean max], [variance min, variance max]]
XLIM = {
    "all": {
        "vehmasmaki": [[-2e-15, 2e-15], [6e-29, 0.9e-28]],
        "hyytiala": [[-2e-15, 2e-15], [25e-30, 9e-28]],
        "kenttarova": [[-2e-15, 2e-15], [4e-28, 64e-28]],
    },
    "1k": {
        "vehmasmaki": [[-1e-14, 0.8e-13], [0.25e-28, 1.1e-28]],
        "hyytiala": [[-1e-13, 1e-13], [25e-30, 5e-28]],
        "kenttarova": [[-3e-14, 0.8e-13], [4e-28, 64e-28]],
    },
    "all_no_range": dict.fromkeys(SITES, [[-1.5e-7, 2.5e-7], [1e-20, 1e-9]]),
    "1k_no_range": dict.fromkeys(SITES, [[-0.1e-9, 0.5e-8], [1e-21, 1e-14]]),
}


def plot_reference(
    site,
    df_mean,
    df_std,
    t_valid,
    mean_factor,
    var_factor,
    xlim,
    xlabels,
    ylim=None,
    log_variance=False,
):
    """2x2 panels: co-/cross-polar (rows) mean and variance (columns)."""
    n1 = t_valid.size // 2
    n2 = t_valid.size - n1
    colors = mpl.colormaps["RdBu_r"](
        np.append(np.linspace(0, 0.4, n1), np.linspace(0.6, 1, n2))
    )

    fig, ax = plt.subplots(2, 2, figsize=(6, 6), sharey=True)
    for t, color in zip(t_valid, colors):
        mean = df_mean.sel(internal_temperature_bins=t)
        std = df_std.sel(internal_temperature_bins=t)
        style = dict(color=color, label=t)
        ax[0, 0].plot(mean.ppol_ref * mean_factor, df_mean.range, **style)
        ax[0, 1].plot(std.ppol_ref**2 * var_factor, df_mean.range, **style)
        ax[1, 0].plot(mean.xpol_ref * mean_factor, df_mean.range, **style)
        ax[1, 1].plot(std.xpol_ref**2 * var_factor, df_mean.range, **style)

    handles, labels = ax[0, 0].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="lower center", ncol=6, title="Internal Temperature [°C]"
    )
    ax[0, 0].set_xlim(xlim[0])
    ax[1, 0].set_xlim(xlim[0])
    ax[0, 1].set_xlim(xlim[1])
    ax[1, 1].set_xlim(xlim[1])
    if log_variance:
        ax[0, 1].set_xscale("log")
        ax[1, 1].set_xscale("log")

    for ax_, label in zip(ax.flatten(), xlabels):
        ax_.set_xlabel(label)
    if ylim is not None:
        ax[0, 0].set_ylim(ylim)
    ax[0, 0].set_ylabel("Range [m]")
    ax[1, 0].set_ylabel("Range [m]")
    fig.subplots_adjust(bottom=0.3, hspace=0.5)

    add_panel_labels(ax, y=1.03, labels=PANEL_LABELS[site])
    for ax_ in ax.flatten():
        ax_.xaxis.get_offset_text().set_fontsize(8)
        ax_.grid()
    fig.suptitle(site.capitalize(), y=0.98, weight="bold")
    return fig


# %%
for site in SITES:
    df = xr.open_mfdataset(glob_files(merged_calibration_dir(site), "*.nc"))
    df_mean, df_std, df_count = temperature_ref(df)
    t_valid = df_count.internal_temperature_bins.where(
        (df_count.internal_temperature > MIN_PROFILES).compute(), drop=True
    ).values

    overlap = open_overlap(site).ffill(dim="range")
    by_overlap = dict(
        mean_factor=overlap, var_factor=overlap**2, xlabels=LABELS_OVERLAP
    )
    by_range = dict(
        mean_factor=df_mean.range**2,
        var_factor=df_mean.range**4,
        xlabels=LABELS_BETA,
        log_variance=True,
    )
    figures = {
        "all": by_overlap,
        "1k": by_overlap | {"ylim": [0, 1000]},
        "all_no_range": by_range,
        "1k_no_range": by_range | {"ylim": [50, 1000]},
    }
    for name, kwargs in figures.items():
        fig = plot_reference(
            site, df_mean, df_std, t_valid, xlim=XLIM[name][site], **kwargs
        )
        save_figure(fig, f"calibration_{name}_{site}.png", bbox_inches=None)
        plt.close(fig)


# %% Manuscript and supplement figures: the per-site figures side by side
def combine_horizontally(names, out_name):
    panels = [Image.open(IMG_DIR / name).convert("RGB") for name in names]
    combined = Image.new(
        "RGB",
        (sum(p.width for p in panels), max(p.height for p in panels)),
    )
    x = 0
    for panel in panels:
        combined.paste(panel, (x, 0))
        x += panel.width
    combined.save(IMG_DIR / out_name)


for name in ["all", "1k", "all_no_range", "1k_no_range"]:
    combine_horizontally(
        [f"calibration_{name}_{site}.png" for site in SITES],
        f"calibration_{name}_combined.png",
    )

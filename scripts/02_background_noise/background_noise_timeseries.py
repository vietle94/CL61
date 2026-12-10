"""Background-noise variance (6-8 km) versus time and laser power.

The noise variance of the co-polar signal / r^2 is multiplied by the
integration time so that different averaging settings are comparable.

Outputs:
- ``img/bk_ts.png``: night-time (22-24 UTC) noise and laser power per site
- ``img/bk_laser.png``: noise versus laser power, all day and around midnight
  (local time)
"""

# %%
import locale

import matplotlib.dates as mdates
import matplotlib.pyplot as plt

from cl61.config import FIRMWARE_PERIODS, SITES
from cl61.io import read_diag, read_integration, read_noise
from cl61.plotting import add_panel_labels, save_figure, shade_firmware_periods

locale.setlocale(locale.LC_ALL, "en_US.UTF-8")

NOISE_LABEL = r"$\sigma²_{^\parallel\beta'/r^2} \times t_{integration}$ [a.u.]"
NIGHT_UTC = ("22:00", "23:59")
AROUND_MIDNIGHT = ("23:00", "01:00")
ALL_DAY = ("01:00", "23:00")


def scaled_noise_variance(df):
    return (df["co_std"] ** 2) * df["integration"]


# %% Time series
fig, axes = plt.subplots(4, 1, figsize=(9, 9), sharex=True, sharey=True)
for ax, site in zip(axes, SITES):
    diag = read_diag(site, between=NIGHT_UTC)
    noise = read_noise(site, between=NIGHT_UTC)
    df = noise.merge(diag, on="datetime", how="left")

    df_integration = read_integration(site)
    if site == "kenttarova":
        df_integration.loc[df_integration["integration"] > 20, "integration"] = 120
    df["date"] = df.datetime.dt.date
    df = df.merge(df_integration, on="date", how="outer")

    ax1 = ax.twinx()
    ax.scatter(df["datetime"], scaled_noise_variance(df), alpha=0.5, s=1)
    ax.set_ylabel(NOISE_LABEL, color="C0")
    ax.set_yscale("log")
    ax.tick_params(axis="y", labelcolor="C0")
    ax.set_ylim(top=1e-24)

    ax1.scatter(diag.datetime, diag["laser_power_percent"], alpha=0.5, s=1, color="C1")
    ax1.set_ylabel("Laser power [%]", color="C1")
    ax1.tick_params(axis="y", labelcolor="C1")
    ax1.grid()
    ax.grid()
    ax1.set_ylim(0, 110)
    ax1.set_yticks(list(range(0, 120, 25)))

firmware = FIRMWARE_PERIODS | {"lindenberg": [("2024-03-01", "2025-01-01", "1.1.10")]}
for ax, site in zip(axes, SITES):
    shade_firmware_periods(ax, firmware[site])

add_panel_labels(axes)
for ax_ in axes.flatten():
    ax_.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    ax_.xaxis.set_major_locator(mdates.MonthLocator(12))
    ax_.xaxis.set_minor_locator(mdates.MonthLocator(6))

handles, labels = axes[0].get_legend_handles_labels()
fig.subplots_adjust(bottom=0.1, hspace=0.4)
fig.legend(handles, labels, loc="lower center", ncol=2, title="Firmware version")
save_figure(fig, "bk_ts.png", dpi=300)


# %% Noise versus laser power (local time)
def noise_and_laser_power(site, between, df_integration):
    diag = read_diag(site, between=between, local_time=True)
    noise = read_noise(site, between=between, local_time=True)
    df = diag.merge(noise, on="datetime", how="outer")
    df = df.dropna(subset=["laser_power_percent", "co_std"])
    df["date"] = df.datetime.dt.date
    return df.merge(df_integration, on="date", how="outer")


fig, axes = plt.subplots(
    2, 2, figsize=(9, 6), sharex=True, constrained_layout=True, sharey=True
)
for ax, site in zip(axes.flatten(), SITES):
    df_integration = read_integration(site)

    df = noise_and_laser_power(site, ALL_DAY, df_integration)
    ax.scatter(
        df["laser_power_percent"],
        scaled_noise_variance(df),
        c="grey",
        alpha=0.5,
        s=1,
        label="All day",
    )

    df = noise_and_laser_power(site, AROUND_MIDNIGHT, df_integration)
    ax.scatter(
        df["laser_power_percent"],
        scaled_noise_variance(df),
        alpha=0.5,
        s=1,
        label="23:00 - 01:00",
    )
    ax.grid()
    ax.set_yscale("log")
    ax.legend(loc="lower left")

add_panel_labels(axes)
axes[1, 0].set_xlabel("Laser power [%]")
axes[1, 1].set_xlabel("Laser power [%]")
axes[0, 0].set_ylabel(NOISE_LABEL)
axes[1, 0].set_ylabel(NOISE_LABEL)
save_figure(fig, "bk_laser.png", dpi=300)

"""Rayleigh calibration of night-time profiles (Klett inversion).

The cases (site, night, reference layer, lidar ratio, AOD closure) are
listed in :data:`cl61.calibration.rayleigh.CASES`. The reference layer of a
new case can be chosen from the SNR figure and the printed screening of
candidate layers. The resulting factors are collected in
``data/rayleigh_calibration_factors.csv``.

Output, for each case: ``img/klett_<site>_<YYYYMMDD>.png``
(``klett_Lindenberg_...`` for Lindenberg)
"""

# %%
import matplotlib.pyplot as plt
import pandas as pd

from cl61.calibration.rayleigh import CASES, run_case
from cl61.plotting import add_panel_labels, save_figure

# Run every case, or pick some, e.g. [get_case("kenttarova", "2024-11-27")]
CASES_TO_RUN = CASES

# x-range of the diagnostic profile panel (only set for these sites)
DIAGNOSTIC_XLIM = {"hyytiala": (-3e-7, 3e-7), "vehmasmaki": (-3e-7, 3e-7)}
MOLECULAR_LABEL = r"$^\parallel\beta^'_{mol}$"


def plot_diagnostics(case, res):
    """Mean profile vs molecular reference, and SNR (not saved)."""
    df_mean, reference, h = res["df_mean"], res["reference"], res["snr_height"]
    above = slice(1500, None)
    fig, ax = plt.subplots(1, 2, figsize=(9, 4), sharey=True)
    ax[0].plot(df_mean.beta_att, df_mean.range, label="beta_att")
    ax[0].plot(
        reference.sel(range=above),
        reference.sel(range=above).height,
        label=MOLECULAR_LABEL,
    )
    ax[0].set_xlabel(r"$\beta$")
    ax[1].plot(res["snr"], df_mean.range)
    ax[1].axhline(h, color="red", linestyle="--", label=f"SNR=0.05\n at {h} m")
    ax[1].set_xlim(-0.01, 1)
    if case.site in DIAGNOSTIC_XLIM:
        ax[0].set_xlim(*DIAGNOSTIC_XLIM[case.site])
    ax[1].set_xlabel("SNR")
    ax[0].set_ylabel("Height [m]")
    ax[0].set_ylim(None, 14000)
    for ax_ in ax:
        ax_.grid()
        ax_.legend()
    return fig


def plot_klett(res):
    """Observed vs molecular profile, and the retrieved particle backscatter."""
    df_mean, reference, klett = res["df_mean"], res["reference"], res["klett"]
    above = slice(1500, None)
    fig, ax = plt.subplots(1, 2, figsize=(8, 3), sharex=True, sharey=True)
    ax[0].plot(df_mean.beta_att, df_mean.range, label=r"$\beta'$")
    ax[0].plot(
        reference.sel(range=above),
        res["beta_mol"].sel(range=above).height,
        label=MOLECULAR_LABEL,
    )
    ax[1].plot(klett, klett.range)
    ax[1].set_xlabel(r"$\beta_{aerosol}$")
    ax[0].set_ylabel("Height [m]")
    ax[0].set_ylim(None, 14000)
    ax[0].set_xlabel(r"$\beta^'$")
    ax[0].legend()

    add_panel_labels(ax)
    for ax_ in ax.flatten():
        ax_.grid()
    fig.suptitle(f"c = {res['c'][0]:.2f}")
    return fig


# %%
results = []
for case in CASES_TO_RUN:
    print(f"--- {case.site} {case.start_date} {case.note}")
    res = run_case(case)
    plot_diagnostics(case, res)
    fig = plot_klett(res)
    save_figure(fig, case.figure_name, dpi=300)
    plt.close("all")
    results.append({"site": case.site, "datetime": case.start_date, "c": res["c"][0]})

print(pd.DataFrame(results).round(2).to_string(index=False))

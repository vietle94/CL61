"""Near-range signal and laser temperature during a calibration period, and
their Fourier spectra (Kenttärova, 2023-09-26 12-14 UTC, first merged file).

Output: ``img/calibration_fft.png``
"""

# %%
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr
from matplotlib.colors import LogNorm

from cl61.config import glob_files, merged_calibration_dir
from cl61.plotting import add_panel_labels, save_figure

site = "kenttarova"
files = glob_files(merged_calibration_dir(site), "*.nc")
df = xr.open_dataset(files[0])

# %%
df = df.sel(
    time=slice(
        pd.to_datetime("2023-09-26T12:00:00"), pd.to_datetime("2023-09-26T14:01:00")
    )
)
df_ = df.sel(range=slice(None, 300))
timestep = (
    np.median(df.time.values[1:] - df.time.values[:-1])
    .astype("timedelta64[s]")
    .astype(np.int32)
)


def shifted_fft(signal):
    """FFT along time (last axis) with the zero frequency centred."""
    return np.fft.fftshift(np.fft.fft(signal), axes=-1)


fft_ppol = shifted_fft(df_.p_pol.T.values)
fft_xpol = shifted_fft(df_.x_pol.T.values)
freqx = np.fft.fftshift(np.fft.fftfreq(fft_ppol.shape[1], d=timestep))

# %%
fig, ax = plt.subplots(3, 2, figsize=(9, 6), constrained_layout=True, sharex="col")
norm = dict(vmin=1e-7, vmax=1e-4)

for ax_, x, data, label in [
    (ax[0, 0], df_.time, df_.p_pol.T, r"$^\parallel \beta'$ [a.u.]"),
    (ax[1, 0], df_.time, df_.x_pol.T, r"$^\perp \beta'$ [a.u.]"),
    (ax[0, 1], freqx, np.abs(fft_ppol), r"$^\parallel \beta'$ [a.u.]"),
    (ax[1, 1], freqx, np.abs(fft_xpol), r"$^\perp \beta'$ [a.u.]"),
]:
    p = ax_.pcolormesh(x, df_.range, data, shading="nearest", norm=LogNorm(**norm))
    cbar = fig.colorbar(p, ax=ax_)
    cbar.ax.set_ylabel(label)

ax[2, 0].plot(df_.time, df_.laser_temperature)
ax[2, 0].set_ylabel(r"Laser Temperature [$\degree C$]")
ax[2, 0].grid()

fft_laser = np.fft.fft(df_.laser_temperature.values) / df_.laser_temperature.size
fft_laser = np.fft.fftshift(fft_laser)
freqx = np.fft.fftshift(np.fft.fftfreq(fft_laser.size, d=timestep))

# dominant non-zero frequency (larger index of the 2nd/3rd strongest peaks)
max_freq = freqx[np.max(np.argsort(np.abs(fft_laser), axis=0)[-3:-1])]
ax[2, 1].plot(freqx, np.abs(fft_laser))
ax[2, 1].grid()
ax[2, 1].set_ylabel(r"Laser Temperature [$\degree C$]")
ax[2, 1].axvline(x=max_freq, color="r", linestyle="--")
ax[2, 1].annotate(
    f"Frequency: {max_freq:.2g}Hz\nTime: {1 / max_freq:.2f}s",
    (0.05, 0.8),
    xycoords="axes fraction",
    color="r",
)

for ax_ in ax.flatten()[:4]:
    ax_.set_ylabel("Range [m]")
for ax_ in ax[:, 0]:
    ax_.xaxis.set_major_formatter(mdates.DateFormatter("%Y\n%m-%d\n%H:%M"))
    ax_.xaxis.set_major_locator(mdates.HourLocator(interval=1))

ax[-1, -1].set_xlabel("Frequency [Hz]")
ax[-1, -1].set_ylim(0, 1)

add_panel_labels(ax)
save_figure(fig, "calibration_fft.png")

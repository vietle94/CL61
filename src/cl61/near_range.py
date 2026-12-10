"""Removal of periodic (laser-temperature driven) noise in the near range.

The short-time Fourier spectrum of a signal-free period is used to find
frequencies with outlying amplitude (``analyze_noise``). The same
frequencies are then replaced by a running median in any other signal
(``denoise_fft``).
"""

import numpy as np
from scipy.ndimage import median_filter
from scipy.signal import ShortTimeFFT, get_window
from scipy.stats import iqr

N_KEEP_LOW_FREQ = 5  # lowest frequency bins are never modified


def _stft() -> ShortTimeFFT:
    return ShortTimeFFT(win=get_window("hamm", 256), hop=128, fs=10)


def denoise_fft(signal, outlier_mask):
    """Replace the amplitude of outlier frequencies by its median-filtered value.

    Parameters
    ----------
    signal : xarray.DataArray (time, range)
        Signal to denoise.
    outlier_mask : numpy.ndarray (frequency, range)
        Outlier frequencies, from :func:`analyze_noise`.

    Returns
    -------
    numpy.ndarray (time, range)
        Denoised signal.
    """
    fft = _stft()
    f_signal = fft.stft(signal.values, axis=0)  # (frequency, range, time)
    magnitude = np.abs(f_signal)
    phase = np.angle(f_signal)

    magnitude_median = median_filter(magnitude, size=(21, 1, 1))
    mask = np.repeat(outlier_mask[:, :, np.newaxis], f_signal.shape[2], axis=2)
    magnitude_filtered = np.where(mask, magnitude_median, magnitude)
    magnitude_filtered[:N_KEEP_LOW_FREQ] = magnitude[:N_KEEP_LOW_FREQ]

    f_filtered = magnitude_filtered * np.exp(1j * phase)
    return np.real(fft.istft(f_filtered, k1=signal.shape[0], f_axis=0, t_axis=2))


def analyze_noise(noise):
    """Find outlier frequencies in a signal-free period and denoise it.

    A frequency is an outlier (for a range gate) when its amplitude exceeds
    the median-filtered amplitude by more than 1.5 x IQR in any time slice.

    Returns
    -------
    noise_filtered : numpy.ndarray (time, range)
        Denoised input.
    outlier_mask : numpy.ndarray (frequency, range)
        Outlier frequencies, to be passed to :func:`denoise_fft`.
    """
    magnitude = np.abs(_stft().stft(noise.values, axis=0))
    residual = magnitude - median_filter(magnitude, size=(21, 1, 1))
    outlier_mask = residual > (1.5 * iqr(residual, axis=0))
    outlier_mask = np.max(outlier_mask, axis=2)
    return denoise_fft(noise, outlier_mask), outlier_mask

"""Stationary-wavelet-transform (SWT) denoising of single profiles."""

import numpy as np
import pywt


def swt_denoise(
    profile,
    wavelet: str,
    level: int,
    extra_blocks: int,
    pad_mode: str = "constant",
    threshold: str = "universal",
    threshold_mode: str = "soft",
):
    """Denoise a 1-D profile by thresholding its SWT detail coefficients.

    The profile is padded on both sides to a multiple of ``2**level`` (plus
    ``extra_blocks`` blocks), transformed, its detail coefficients thresholded
    and transformed back.

    Parameters
    ----------
    profile : array-like
        1-D profile.
    wavelet : str
        PyWavelets wavelet name, e.g. ``"bior1.5"``.
    level : int
        SWT decomposition level.
    extra_blocks : int
        Additional ``2**level`` blocks of padding.
    pad_mode : str
        :func:`numpy.pad` mode (``"constant"`` pads with zeros).
    threshold : {"universal", "minimax"}
        Threshold rule, both scaled by the noise estimate
        ``median(|d1|) / 0.6745`` of the finest detail coefficients ``d1``.
    threshold_mode : {"soft", "hard"}
        :func:`pywt.threshold` mode.

    Returns
    -------
    filtered : numpy.ndarray
        Denoised profile, same length as ``profile``.
    thresh : float
        Threshold value that was applied.
    """
    n = len(profile)
    n_pad = (n // 2**level + extra_blocks) * 2**level - n
    left = n_pad - n_pad // 2
    coeff = pywt.swt(
        np.pad(profile, (left, n_pad // 2), pad_mode),
        wavelet,
        trim_approx=True,
        level=level,
    )

    n_coeff = len(coeff[1])
    if threshold == "universal":
        thresh = np.median(np.abs(coeff[1])) / 0.6745 * np.sqrt(2 * np.log(n_coeff))
    elif threshold == "minimax":
        thresh = (
            np.median(np.abs(coeff[1])) / 0.6745 * (0.3936 + 0.1829 * np.log2(n_coeff))
        )
    else:
        raise ValueError(f"Unknown threshold rule: {threshold}")

    coeff[1:] = (
        pywt.threshold(c, value=thresh, mode=threshold_mode) for c in coeff[1:]
    )
    filtered = pywt.iswt(coeff, wavelet)
    return filtered[left : n + left], thresh


def noise_filter(profile, wavelet="bior1.5"):
    """Smooth a mean calibration profile (zero padding, universal soft threshold)."""
    filtered, _ = swt_denoise(profile, wavelet, level=8, extra_blocks=4)
    return filtered


def noise_filter_std(profile, wavelet="bior2.2"):
    """Smooth a calibration profile (symmetric padding, universal soft threshold)."""
    filtered, _ = swt_denoise(
        profile, wavelet, level=8, extra_blocks=4, pad_mode="symmetric"
    )
    return filtered

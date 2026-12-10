"""Detection of signal-free (background-only) range gates."""

from cl61.wavelet import swt_denoise


def noise_detection(df, wavelet="bior1.1"):
    """Flag the range gates of a raw file that contain only background noise.

    The time-mean of ``p_pol / r^2`` is denoised with an SWT (minimax hard
    threshold); gates whose denoised value is below half the threshold are
    flagged as noise.

    Adds to the dataset (first range gate dropped):

    - ``noise`` (range): True for background-only gates
    - ``p_pol_smooth`` (range): denoised mean profile
    - ``attrs["minimax_thresh"]``: threshold value
    """
    df = df.isel(range=slice(1, None))
    profile = (df["p_pol"] / (df["range"] ** 2)).mean(dim="time")

    filtered, minimax_thresh = swt_denoise(
        profile,
        wavelet,
        level=7,
        extra_blocks=3,
        threshold="minimax",
        threshold_mode="hard",
    )

    df["noise"] = (["range"], filtered < 0.5 * minimax_thresh)
    df["p_pol_smooth"] = (["range"], filtered)
    df.attrs["minimax_thresh"] = minimax_thresh
    return df

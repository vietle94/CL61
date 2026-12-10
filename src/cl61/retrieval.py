"""Molecular scattering, Klett inversion and depolarisation-ratio retrievals.

References
----------
Bucholtz, A. (1995). Rayleigh-scattering calculations for the terrestrial
atmosphere. Applied Optics, 34(15), 2765-2773.
https://doi.org/10.1364/AO.34.002765

Tomasi, C., Vitale, V., Petkov, B., Lupi, A. & Cacciari, A. (2005). Improved
algorithm for calculations of Rayleigh-scattering optical depth in standard
atmospheres. Applied Optics, 44, 3320.
https://doi.org/10.1364/AO.44.003320
"""

import numpy as np
from scipy.integrate import cumulative_trapezoid

# Molecular extinction-to-backscatter ratio (lidar ratio) [sr]
MOLECULAR_LIDAR_RATIO = 8 / 3 * np.pi


# --------------------------------------------------------------------------
# Molecular scattering (Bucholtz, 1995)
# --------------------------------------------------------------------------
def molecular_backscatter(angle, temperature, pressure):
    """Molecular backscatter coefficient at 910.55 nm.

    Parameters
    ----------
    angle : float
        Scattering angle [rad] (``np.pi`` for backscatter).
    temperature : array-like
        Temperature [K].
    pressure : array-like
        Pressure [hPa].

    Returns
    -------
    array-like
        Molecular backscatter coefficient [km-1 sr-1].
    """
    y = 1.384e-2
    phase_function = (
        3 / (4 * (1 + 2 * y)) * ((1 + 3 * y) + (1 - y) * np.cos(angle) ** 2)
    )
    return (
        1.5e-3
        * (pressure / 1013.25)
        * (288.15 / temperature)
        / (4 * np.pi)
        * phase_function
    )


def attenuated_molecular_backscatter(beta_mol):
    """Two-way molecular attenuation applied to ``beta_mol`` (dim ``height``)."""
    # written as ``beta_mol * 8 / 3 * pi`` (not MOLECULAR_LIDAR_RATIO) to keep
    # the floating-point evaluation order of the published analysis
    return beta_mol * np.exp(
        -2 * cumulative_trapezoid(beta_mol * 8 / 3 * np.pi, beta_mol.height, initial=0)
    )


# --------------------------------------------------------------------------
# Molecular depolarisation ratio (Tomasi et al., 2005)
# --------------------------------------------------------------------------
def _king_factor_n2(wavelength):
    return 1.034 + 3.17 * 1e-4 * wavelength ** (-2)


def _king_factor_o2(wavelength):
    return 1.096 + 1.385 * 1e-3 * wavelength ** (-2) + 1.448 * 1e-4 * wavelength ** (-4)


def king_factor(wavelength, co2, water_over_air):
    """King factor of moist air.

    Parameters
    ----------
    wavelength : float
        Wavelength [um].
    co2 : float
        CO2 concentration [ppmv].
    water_over_air : array-like
        Water-vapour to air pressure ratio.
    """
    numerator = (
        0.78084 * _king_factor_n2(wavelength)
        + 0.20946 * _king_factor_o2(wavelength)
        + 0.00934 * 1
        + 1e-6 * co2 * 1.15
        + water_over_air * 1.001
    )
    denominator = 0.999640 + 1e-6 * co2 + water_over_air
    return numerator / denominator


def depo_from_king_factor(king):
    """Molecular linear depolarisation ratio from the King factor."""
    return (6 * king - 6) / (7 * king + 3)


def humidity_conversion(specific_humidity):
    """Water-vapour to air pressure ratio from specific humidity [kg kg-1]."""
    return 1 / (18 / 29 * (1 / specific_humidity - 1) + 1)


def molecular_depo(specific_humidity, wavelength=0.91055, co2=425):
    """Molecular depolarisation ratio (wavelength in um, CO2 in ppmv)."""
    return depo_from_king_factor(
        king_factor(wavelength, co2, humidity_conversion(specific_humidity))
    )


# --------------------------------------------------------------------------
# Klett inversion
# --------------------------------------------------------------------------
def backward(beta, beta_mol, lidar_ratio, zref, z):
    """Backward Klett inversion from the reference height ``zref`` downwards.

    ``beta`` must be normalised so that it equals ``beta_mol`` at ``zref``.
    Returns the particle backscatter coefficient below ``zref``.

    Note: the boundary condition is written into a view of ``beta``, so the
    caller's array is modified at ``zref`` (kept as in the original analysis).
    """
    beta = beta.sel(range=slice(None, zref))[::-1]
    beta_mol = beta_mol.sel(range=slice(None, zref))[::-1]
    z = z.sel(range=slice(None, zref))[::-1]
    beta[0] = beta_mol[0]  # boundary condition after normalisation
    zb = beta * np.exp(
        2
        * cumulative_trapezoid(
            (lidar_ratio - MOLECULAR_LIDAR_RATIO) * beta_mol, z, initial=0
        )
    )
    nb = (beta[0] / beta_mol[0]).values + 2 * cumulative_trapezoid(
        lidar_ratio * zb, z, initial=0
    )
    beta_aerosol = zb / nb - beta_mol
    return beta_aerosol[::-1]


def forward(beta, beta_mol, lidar_ratio, c, z):
    """Forward Klett inversion of a calibrated profile (calibration constant c)."""
    zb = beta * np.exp(
        -2
        * cumulative_trapezoid(
            (lidar_ratio - MOLECULAR_LIDAR_RATIO) * beta_mol, z, initial=0
        )
    )
    nb = c - 2 * cumulative_trapezoid(lidar_ratio * zb, z, initial=0)
    return zb / nb - beta_mol


def forward_sigma(beta, beta_mol, lidar_ratio, c, z, sigma_beta):
    """Uncertainty of :func:`forward`.

    Central differences for the signal (+-sigma_beta), the calibration
    constant (+-10 %) and the lidar ratio (+-10 sr), added in quadrature.
    """
    term_signal = (
        forward(beta + sigma_beta, beta_mol, lidar_ratio, c, z)
        - forward(beta - sigma_beta, beta_mol, lidar_ratio, c, z)
    ) / 2
    term_calibration = (
        forward(beta, beta_mol, lidar_ratio, c * 0.9, z)
        - forward(beta, beta_mol, lidar_ratio, c * 1.1, z)
    ) / 2
    term_lidar_ratio = (
        forward(beta, beta_mol, lidar_ratio + 10, c, z)
        - forward(beta, beta_mol, lidar_ratio - 10, c, z)
    ) / 2
    return np.sqrt(term_signal**2 + term_calibration**2 + term_lidar_ratio**2)


# --------------------------------------------------------------------------
# Particle depolarisation ratio
# --------------------------------------------------------------------------
def backscatter_ratio(beta_aerosol, beta_mol):
    """Backscatter ratio (beta_aerosol + beta_mol) / beta_mol."""
    return (beta_aerosol + beta_mol) / beta_mol


def depo_aerosol(depo_volume, depo_mol, beta_ratio):
    """Particle linear depolarisation ratio.

    Parameters
    ----------
    depo_volume : array-like
        Volume depolarisation ratio.
    depo_mol : array-like
        Molecular depolarisation ratio.
    beta_ratio : array-like
        Backscatter ratio.
    """
    term1 = (1 + depo_mol) * depo_volume * beta_ratio - (1 + depo_volume) * depo_mol
    term2 = (1 + depo_mol) * beta_ratio - (1 + depo_volume)
    return term1 / term2


def depo_aerosol_sigma(
    depo_volume, depo_mol, beta_ratio, sigma_depo_volume, sigma_beta_p, beta_mol
):
    """Uncertainty of :func:`depo_aerosol` (error propagation).

    Parameters
    ----------
    depo_volume, depo_mol, beta_ratio : array-like
        As in :func:`depo_aerosol`.
    sigma_depo_volume : array-like
        Uncertainty of the volume depolarisation ratio.
    sigma_beta_p : array-like
        Uncertainty of the particle backscatter coefficient.
    beta_mol : array-like
        Molecular backscatter coefficient.
    """
    denominator = ((1 + depo_mol) * beta_ratio - (1 + depo_volume)) ** 2
    term1 = (1 + depo_mol) ** 2 * beta_ratio * (beta_ratio - 1) / denominator
    term2 = (1 + depo_mol) * (1 + depo_volume) * (depo_mol - depo_volume) / denominator
    return np.sqrt(
        (term1 * sigma_depo_volume) ** 2 + (term2 * sigma_beta_p / beta_mol) ** 2
    )

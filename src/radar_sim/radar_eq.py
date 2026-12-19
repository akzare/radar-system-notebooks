"""Radar equation, noise, resolution and ambiguity formulas, with explicit units.

All functions take SI units (Hz, s, m, m/s, W) unless a name ends in ``_db``. Velocity is
positive when the target is *approaching* (positive Doppler shift).
"""

from __future__ import annotations

import numpy as np

C = 299_792_458.0  # speed of light (m/s)
K_B = 1.380649e-23  # Boltzmann constant (J/K)
T0 = 290.0  # standard noise temperature (K)


def db(x):
    """10 log10 of a power ratio."""
    return 10.0 * np.log10(x)


def from_db(x_db):
    """Power ratio from decibels."""
    return 10.0 ** (np.asarray(x_db, dtype=float) / 10.0)


def wavelength(fc_hz: float) -> float:
    return C / fc_hz


def thermal_noise_power(bandwidth_hz: float, noise_figure_db: float = 0.0, temperature_k: float = T0) -> float:
    """Receiver noise power k T B F in watts. Proportional to the bandwidth (-174 dBm/Hz at 290 K)."""
    if bandwidth_hz <= 0:
        raise ValueError("bandwidth_hz must be positive")
    return K_B * temperature_k * bandwidth_hz * from_db(noise_figure_db)


def radar_snr(pt_w, gain_tx_db, gain_rx_db, fc_hz, rcs_m2, range_m, bandwidth_hz, noise_figure_db=0.0, losses_db=0.0, n_integrated=1, temperature_k=T0):
    """Single-target SNR (linear) from the radar equation.

    SNR = n * Pt Gt Gr lambda^2 sigma / ((4 pi)^3 R^4 k T B F L), where n pulses are integrated coherently.
    """
    lam = wavelength(fc_hz)
    signal = pt_w * from_db(gain_tx_db) * from_db(gain_rx_db) * lam**2 * rcs_m2 * n_integrated
    denom = (4 * np.pi) ** 3 * np.asarray(range_m, dtype=float) ** 4 * thermal_noise_power(bandwidth_hz, noise_figure_db, temperature_k) * from_db(losses_db)
    return signal / denom


def max_range(pt_w, gain_tx_db, gain_rx_db, fc_hz, rcs_m2, snr_min_db, bandwidth_hz, noise_figure_db=0.0, losses_db=0.0, n_integrated=1, temperature_k=T0):
    """Range (m) at which the SNR falls to snr_min_db: the inverse of radar_snr."""
    snr_at_1m = radar_snr(pt_w, gain_tx_db, gain_rx_db, fc_hz, rcs_m2, 1.0, bandwidth_hz, noise_figure_db, losses_db, n_integrated, temperature_k)
    return float((snr_at_1m / from_db(snr_min_db)) ** 0.25)


def range_resolution(bandwidth_hz: float) -> float:
    """c / (2 B), the range resolution of a pulse-compressed waveform of bandwidth B."""
    return C / (2.0 * bandwidth_hz)


def velocity_resolution(fc_hz: float, cpi_s: float) -> float:
    """lambda / (2 T_cpi)."""
    return wavelength(fc_hz) / (2.0 * cpi_s)


def unambiguous_range(prf_hz: float) -> float:
    return C / (2.0 * prf_hz)


def unambiguous_velocity(fc_hz: float, prf_hz: float) -> float:
    """Largest |velocity| that does not alias: lambda * PRF / 4 (the Doppler span is +/- PRF/2)."""
    return wavelength(fc_hz) * prf_hz / 4.0


def doppler_shift(velocity_mps, fc_hz: float):
    """2 v fc / c (positive for an approaching target)."""
    return 2.0 * np.asarray(velocity_mps, dtype=float) * fc_hz / C


def fmcw_beat_frequency(range_m, bandwidth_hz: float, chirp_s: float):
    """Beat frequency 2 R B / (c T) of a stationary target in a linear FMCW chirp."""
    return 2.0 * np.asarray(range_m, dtype=float) * bandwidth_hz / (C * chirp_s)


def fmcw_range(beat_hz, bandwidth_hz: float, chirp_s: float):
    return np.asarray(beat_hz, dtype=float) * C * chirp_s / (2.0 * bandwidth_hz)


def ula_beamwidth_deg(n_elements: int, spacing_wavelengths: float = 0.5, steer_deg: float = 0.0) -> float:
    """Approximate half-power beamwidth of a uniformly weighted line array: 0.886 / (N d cos(theta)) radians."""
    if n_elements < 2:
        raise ValueError("need at least two elements")
    return float(np.degrees(0.886 / (n_elements * spacing_wavelengths * np.cos(np.radians(steer_deg)))))

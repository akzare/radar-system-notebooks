"""Radar equation, noise, resolution and ambiguity formulas, with explicit units.

All functions take SI units (Hz, s, m, m/s, W) unless a name ends in ``_db``. Velocity is
positive when the target is *approaching* (positive Doppler shift).
"""

from __future__ import annotations

import numpy as np

# Physical constants, in SI units.
C = 299_792_458.0  # speed of light (m/s)
K_B = 1.380649e-23  # Boltzmann constant (J/K)
T0 = 290.0  # standard noise temperature (K)


def db(x):
    """10 log10 of a power ratio.

    Parameters
    ----------
    x : float or array
        Linear power ratio (not an amplitude ratio).

    Returns
    -------
    The ratio in dB.
    """
    # Power ratios use 10 log10; amplitude ratios would need 20 log10.
    return 10.0 * np.log10(x)


def from_db(x_db):
    """Power ratio from decibels: 10^(x_db / 10).

    Parameters
    ----------
    x_db : float or array
        Ratio in dB.

    Returns
    -------
    The linear power ratio, as a float array.
    """
    # Inverse of db(); converting to a float array lets it accept lists too.
    return 10.0 ** (np.asarray(x_db, dtype=float) / 10.0)


def wavelength(fc_hz: float) -> float:
    """Free-space wavelength lambda = c / fc, in metres, of a carrier at fc_hz (Hz)."""
    # lambda = c / f.
    return C / fc_hz


def thermal_noise_power(bandwidth_hz: float, noise_figure_db: float = 0.0, temperature_k: float = T0) -> float:
    """Receiver noise power k T B F in watts. Proportional to the bandwidth (-174 dBm/Hz at 290 K).

    Parameters
    ----------
    bandwidth_hz : float
        Noise bandwidth B (Hz), > 0.
    noise_figure_db : float
        Receiver noise figure F (dB).
    temperature_k : float
        Reference temperature T (K); 290 K by default.
    """
    # A zero or negative bandwidth has no physical meaning.
    if bandwidth_hz <= 0:
        raise ValueError("bandwidth_hz must be positive")
    # k T B is the thermal noise power in B; the noise figure F scales it up.
    return K_B * temperature_k * bandwidth_hz * from_db(noise_figure_db)


def radar_snr(pt_w, gain_tx_db, gain_rx_db, fc_hz, rcs_m2, range_m, bandwidth_hz, noise_figure_db=0.0, losses_db=0.0, n_integrated=1, temperature_k=T0):
    """Single-target SNR (linear) from the radar equation.

    SNR = n * Pt Gt Gr lambda^2 sigma / ((4 pi)^3 R^4 k T B F L), where n pulses are integrated coherently.

    Parameters
    ----------
    pt_w : float
        Peak transmit power Pt (W).
    gain_tx_db, gain_rx_db : float
        Transmit and receive antenna gains Gt, Gr (dB).
    fc_hz : float
        Carrier frequency (Hz).
    rcs_m2 : float
        Radar cross section sigma (m^2).
    range_m : float or array
        Target range R (m).
    bandwidth_hz : float
        Receiver noise bandwidth B (Hz).
    noise_figure_db, losses_db : float
        Noise figure F and system losses L (dB).
    n_integrated : int
        Number of pulses integrated coherently (an SNR gain of n).
    temperature_k : float
        Noise temperature T (K).
    """
    # Carrier wavelength (m), which sets the effective aperture of the receive antenna.
    lam = wavelength(fc_hz)
    # Numerator: received signal energy terms, times the coherent integration gain n.
    signal = pt_w * from_db(gain_tx_db) * from_db(gain_rx_db) * lam**2 * rcs_m2 * n_integrated
    # Denominator: (4 pi)^3 R^4 spreading loss, receiver noise power k T B F, and losses L.
    denom = (4 * np.pi) ** 3 * np.asarray(range_m, dtype=float) ** 4 * thermal_noise_power(bandwidth_hz, noise_figure_db, temperature_k) * from_db(losses_db)
    # The linear SNR (not dB).
    return signal / denom


def max_range(pt_w, gain_tx_db, gain_rx_db, fc_hz, rcs_m2, snr_min_db, bandwidth_hz, noise_figure_db=0.0, losses_db=0.0, n_integrated=1, temperature_k=T0):
    """Range (m) at which the SNR falls to snr_min_db: the inverse of radar_snr.

    The arguments are those of radar_snr, with the required SNR snr_min_db (dB) in place of the range.
    """
    # SNR at a reference range of 1 m; the SNR then falls as R^-4.
    snr_at_1m = radar_snr(pt_w, gain_tx_db, gain_rx_db, fc_hz, rcs_m2, 1.0, bandwidth_hz, noise_figure_db, losses_db, n_integrated, temperature_k)
    # Solve SNR(1 m) / R^4 = SNR_min for R: the fourth root of the ratio.
    return float((snr_at_1m / from_db(snr_min_db)) ** 0.25)


def range_resolution(bandwidth_hz: float) -> float:
    """c / (2 B), the range resolution (m) of a pulse-compressed waveform of bandwidth B (Hz)."""
    # The factor 2 is the two-way path: a delay difference 1/B maps to c / (2 B) in range.
    return C / (2.0 * bandwidth_hz)


def velocity_resolution(fc_hz: float, cpi_s: float) -> float:
    """lambda / (2 T_cpi): the velocity resolution (m/s) of a coherent interval of cpi_s seconds at fc_hz."""
    # Doppler resolution is 1 / T_cpi; the two-way Doppler fd = 2 v / lambda turns it into lambda / (2 T).
    return wavelength(fc_hz) / (2.0 * cpi_s)


def unambiguous_range(prf_hz: float) -> float:
    """c / (2 PRF): the largest range (m) whose echo returns before the next pulse, for a PRF in Hz."""
    # One pulse interval 1 / PRF of two-way travel time corresponds to c / (2 PRF) of range.
    return C / (2.0 * prf_hz)


def unambiguous_velocity(fc_hz: float, prf_hz: float) -> float:
    """Largest |velocity| that does not alias: lambda * PRF / 4 (the Doppler span is +/- PRF/2).

    Parameters
    ----------
    fc_hz : float
        Carrier frequency (Hz).
    prf_hz : float
        Pulse repetition frequency (Hz).

    Returns
    -------
    The velocity limit (m/s).
    """
    # |fd| <= PRF / 2 with fd = 2 v / lambda gives |v| <= lambda PRF / 4.
    return wavelength(fc_hz) * prf_hz / 4.0


def doppler_shift(velocity_mps, fc_hz: float):
    """2 v fc / c (positive for an approaching target).

    Parameters
    ----------
    velocity_mps : float or array
        Radial velocity (m/s), positive when approaching.
    fc_hz : float
        Carrier frequency (Hz).

    Returns
    -------
    The two-way Doppler shift (Hz).
    """
    # Two-way Doppler: the path length changes at 2 v, so fd = 2 v / lambda = 2 v fc / c.
    return 2.0 * np.asarray(velocity_mps, dtype=float) * fc_hz / C


def fmcw_beat_frequency(range_m, bandwidth_hz: float, chirp_s: float):
    """Beat frequency 2 R B / (c T) of a stationary target in a linear FMCW chirp.

    Parameters
    ----------
    range_m : float or array
        Target range R (m).
    bandwidth_hz : float
        Chirp sweep bandwidth B (Hz).
    chirp_s : float
        Chirp duration T (s).

    Returns
    -------
    The beat frequency (Hz).
    """
    # The echo is delayed by 2 R / c; times the sweep rate B / T this is the beat frequency.
    return 2.0 * np.asarray(range_m, dtype=float) * bandwidth_hz / (C * chirp_s)


def fmcw_range(beat_hz, bandwidth_hz: float, chirp_s: float):
    """Range (m) of a stationary target from its FMCW beat frequency (Hz): the inverse of fmcw_beat_frequency."""
    # R = f_beat c T / (2 B), solving the beat-frequency formula for R.
    return np.asarray(beat_hz, dtype=float) * C * chirp_s / (2.0 * bandwidth_hz)


def ula_beamwidth_deg(n_elements: int, spacing_wavelengths: float = 0.5, steer_deg: float = 0.0) -> float:
    """Approximate half-power beamwidth of a uniformly weighted line array: 0.886 / (N d cos(theta)) radians.

    Parameters
    ----------
    n_elements : int
        Number of elements N, at least 2.
    spacing_wavelengths : float
        Element spacing d, in wavelengths.
    steer_deg : float
        Steering angle theta from broadside (degrees); the beam widens as 1 / cos(theta).

    Returns
    -------
    The beamwidth in degrees.
    """
    # One element has no beam to speak of; the approximation needs an array.
    if n_elements < 2:
        raise ValueError("need at least two elements")
    # 0.886 / (N d) radians at broadside (the uniform-aperture half-power width), widened by 1 / cos(theta).
    return float(np.degrees(0.886 / (n_elements * spacing_wavelengths * np.cos(np.radians(steer_deg)))))

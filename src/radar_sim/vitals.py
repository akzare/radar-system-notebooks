"""Contactless vital-sign sensing: chest displacement from radar phase and breathing-rate estimation.

A target at range R + x(t) returns a phase 4 pi (R + x(t)) / lambda, so chest displacement x(t) maps to phase.
At 60 GHz (lambda = 5 mm) a 5 mm breathing amplitude already swings the phase by 4 pi, so the phase must be
unwrapped. The achievable rate resolution is limited by the observation time (1 / T Hz), so estimating a
rate from a short record needs interpolation around the spectral peak.
"""

from __future__ import annotations

import numpy as np
from scipy import signal

from .radar_eq import wavelength


def displacement_to_phase(x_m, fc_hz: float):
    return 4.0 * np.pi * np.asarray(x_m, dtype=float) / wavelength(fc_hz)


def phase_to_displacement(phase_rad, fc_hz: float):
    return np.asarray(phase_rad, dtype=float) * wavelength(fc_hz) / (4.0 * np.pi)


def simulate_vital_signs(fs_hz: float, duration_s: float, fc_hz: float, breath_hz: float, breath_amp_m: float, heart_hz: float = 0.0,
                         heart_amp_m: float = 0.0, range_m: float = 0.5, noise_sigma: float = 0.0, rng=None) -> np.ndarray:
    """Complex slow-time sample of the target's range bin: exp(j 4 pi (R + x(t)) / lambda) + complex Gaussian noise.

    noise_sigma is the standard deviation of each of the real and imaginary parts (unit signal amplitude).
    """
    n = int(round(fs_hz * duration_s))
    t = np.arange(n) / fs_hz
    x = breath_amp_m * np.sin(2 * np.pi * breath_hz * t)
    if heart_hz > 0:
        x = x + heart_amp_m * np.sin(2 * np.pi * heart_hz * t)
    s = np.exp(1j * displacement_to_phase(range_m + x, fc_hz))
    if noise_sigma > 0:
        rng = rng if rng is not None else np.random.default_rng(0)
        s = s + noise_sigma * (rng.normal(size=n) + 1j * rng.normal(size=n))
    return s


def demodulate_displacement(s, fc_hz: float) -> np.ndarray:
    """Chest displacement (m, up to a constant) from the unwrapped phase of the slow-time signal."""
    return phase_to_displacement(np.unwrap(np.angle(np.asarray(s, dtype=complex))), fc_hz)


def estimate_rate_hz(x, fs_hz: float, band=(0.1, 0.6), zero_pad: int = 16, method: str = "fft") -> float:
    """Dominant frequency (Hz) of x inside band.

    method="fft": Hann-windowed, zero-padded FFT with parabolic interpolation of the peak.
    method="welch": Welch's method with one segment length of the record (coarse; the peak lands on a bin).
    """
    x = signal.detrend(np.asarray(x, dtype=float))
    if method == "welch":
        f, p = signal.welch(x, fs=fs_hz, nperseg=min(1024, x.size))
    elif method == "fft":
        n_fft = int(2 ** np.ceil(np.log2(x.size * zero_pad)))
        spec = np.abs(np.fft.rfft(x * np.hanning(x.size), n=n_fft)) ** 2
        f, p = np.fft.rfftfreq(n_fft, d=1.0 / fs_hz), spec
    else:
        raise ValueError('method must be "fft" or "welch"')
    sel = np.flatnonzero((f >= band[0]) & (f <= band[1]))
    if sel.size == 0:
        raise ValueError("no frequency bin inside the band")
    k = sel[int(np.argmax(p[sel]))]
    if method == "fft" and 0 < k < p.size - 1:
        a, b, c = np.log(np.maximum(p[k - 1 : k + 2], 1e-300))
        offset = 0.5 * (a - c) / (a - 2 * b + c)
        return float(f[k] + offset * (f[1] - f[0]))
    return float(f[k])


def bpm(rate_hz: float) -> float:
    return 60.0 * rate_hz

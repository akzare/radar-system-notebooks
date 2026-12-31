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
    """Two-way carrier phase (rad) of a range or displacement: 4 pi x / lambda.

    Parameters
    ----------
    x_m : float or array
        Range or displacement (m).
    fc_hz : float
        Carrier frequency (Hz).
    """
    # The echo travels the distance twice, so one metre of range is 2 / lambda carrier cycles.
    return 4.0 * np.pi * np.asarray(x_m, dtype=float) / wavelength(fc_hz)


def phase_to_displacement(phase_rad, fc_hz: float):
    """Inverse of displacement_to_phase: lambda phase / (4 pi), in metres.

    Parameters
    ----------
    phase_rad : float or array
        Two-way carrier phase (rad), unwrapped.
    fc_hz : float
        Carrier frequency (Hz).
    """
    # One full cycle of two-way phase is half a wavelength of displacement.
    return np.asarray(phase_rad, dtype=float) * wavelength(fc_hz) / (4.0 * np.pi)


def simulate_vital_signs(fs_hz: float, duration_s: float, fc_hz: float, breath_hz: float, breath_amp_m: float, heart_hz: float = 0.0,
                         heart_amp_m: float = 0.0, range_m: float = 0.5, noise_sigma: float = 0.0, rng=None) -> np.ndarray:
    """Complex slow-time sample of the target's range bin: exp(j 4 pi (R + x(t)) / lambda) + complex Gaussian noise.

    noise_sigma is the standard deviation of each of the real and imaginary parts (unit signal amplitude).

    Parameters
    ----------
    fs_hz : float
        Slow-time sample rate (Hz).
    duration_s : float
        Record length (s).
    fc_hz : float
        Carrier frequency (Hz).
    breath_hz, breath_amp_m : float
        Breathing rate (Hz) and chest amplitude (m).
    heart_hz, heart_amp_m : float
        Heartbeat rate (Hz; 0 = none) and amplitude (m).
    range_m : float
        Mean range R (m).
    noise_sigma : float
        Noise standard deviation per real and per imaginary part.
    rng : numpy.random.Generator, optional
        Noise generator; a fixed seed (0) when omitted.
    """
    # Number of samples and their times (s).
    n = int(round(fs_hz * duration_s))
    t = np.arange(n) / fs_hz
    # Sinusoidal breathing displacement (m).
    x = breath_amp_m * np.sin(2 * np.pi * breath_hz * t)
    # Optional heartbeat on top.
    if heart_hz > 0:
        x = x + heart_amp_m * np.sin(2 * np.pi * heart_hz * t)
    # Unit-amplitude echo whose phase follows the range.
    s = np.exp(1j * displacement_to_phase(range_m + x, fc_hz))
    # White complex Gaussian noise: noise_sigma per real and per imaginary part.
    if noise_sigma > 0:
        rng = rng if rng is not None else np.random.default_rng(0)
        s = s + noise_sigma * (rng.normal(size=n) + 1j * rng.normal(size=n))
    return s


def demodulate_displacement(s, fc_hz: float) -> np.ndarray:
    """Chest displacement (m, up to a constant) from the unwrapped phase of the slow-time signal.

    Parameters
    ----------
    s : array
        Complex slow-time samples of the target's range bin.
    fc_hz : float
        Carrier frequency (Hz).
    """
    # Phase of every sample, unwrapped to remove the 2 pi jumps, then scaled to metres.
    return phase_to_displacement(np.unwrap(np.angle(np.asarray(s, dtype=complex))), fc_hz)


def estimate_rate_hz(x, fs_hz: float, band=(0.1, 0.6), zero_pad: int = 16, method: str = "fft") -> float:
    """Dominant frequency (Hz) of x inside band.

    method="fft": Hann-windowed, zero-padded FFT with parabolic interpolation of the peak.
    method="welch": Welch's method with segments of min(1024, len(x)) samples (coarse; the peak lands on a bin
    of spacing fs / segment length, and is not interpolated).

    Parameters
    ----------
    x : array
        Real signal, for example the demodulated displacement.
    fs_hz : float
        Sample rate (Hz).
    band : (float, float)
        Search band (Hz), inclusive.
    zero_pad : int
        FFT length factor for method="fft" (rounded up to a power of two).
    method : str
        "fft" or "welch".
    """
    # Remove the mean and a linear trend, which would otherwise dominate the low frequencies.
    x = signal.detrend(np.asarray(x, dtype=float))
    if method == "welch":
        # Averaged periodogram with segments of up to 1024 samples.
        f, p = signal.welch(x, fs=fs_hz, nperseg=min(1024, x.size))
    elif method == "fft":
        # Zero-padded FFT length: a power of two at least zero_pad times the record.
        n_fft = int(2 ** np.ceil(np.log2(x.size * zero_pad)))
        # Power spectrum of the Hann-windowed record.
        spec = np.abs(np.fft.rfft(x * np.hanning(x.size), n=n_fft)) ** 2
        f, p = np.fft.rfftfreq(n_fft, d=1.0 / fs_hz), spec
    else:
        raise ValueError('method must be "fft" or "welch"')
    # Bins inside the search band.
    sel = np.flatnonzero((f >= band[0]) & (f <= band[1]))
    if sel.size == 0:
        raise ValueError("no frequency bin inside the band")
    # Strongest bin in the band.
    k = sel[int(np.argmax(p[sel]))]
    # Parabola through the log powers of the peak and its two neighbours; its vertex refines the peak.
    if method == "fft" and 0 < k < p.size - 1:
        a, b, c = np.log(np.maximum(p[k - 1 : k + 2], 1e-300))
        # Vertex offset in bins, in [-0.5, 0.5] for a true local maximum.
        offset = 0.5 * (a - c) / (a - 2 * b + c)
        return float(f[k] + offset * (f[1] - f[0]))
    return float(f[k])


def bpm(rate_hz: float) -> float:
    """Rate in breaths (or beats) per minute from a rate in Hz.

    Parameters
    ----------
    rate_hz : float
        Rate (Hz).
    """
    # 60 seconds per minute.
    return 60.0 * rate_hz

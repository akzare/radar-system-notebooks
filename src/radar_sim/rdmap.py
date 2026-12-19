"""Pulse-Doppler processing: echo simulation, range compression, Doppler FFT, clutter cancellers.

Data layout: ``data[pulse, fast_time_sample]`` (slow time along axis 0). A target at range R moving
at radial velocity v (positive = approaching) produces, for pulse p,

    echo_p[n] = a * tx[n - d] * exp(j 2 pi fd p / PRF) * exp(-j 4 pi R / lambda),

with two-way delay d = round(2 R fs / c) samples and Doppler fd = 2 v fc / c. Range migration during
the CPI (the target moving between range cells) is ignored; ``range_migration_cells`` reports whether
that is acceptable.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import signal

from .radar_eq import C, doppler_shift, wavelength
from .waveforms import pulse_compress


@dataclass(frozen=True)
class PulseDopplerConfig:
    fc_hz: float  # carrier frequency
    fs_hz: float  # complex baseband sample rate
    prf_hz: float  # pulse repetition frequency
    n_pulses: int  # pulses in the coherent processing interval
    n_fast: int  # fast-time samples recorded per pulse (must cover the longest delay plus the pulse)


@dataclass(frozen=True)
class Target:
    range_m: float
    velocity_mps: float  # positive = approaching
    amplitude: float = 1.0  # linear voltage amplitude of the echo (before noise)


def range_migration_cells(cfg: PulseDopplerConfig, velocity_mps: float) -> float:
    """Range-cell migration over the CPI in cells of size c / (2 fs): |v| * T_cpi / (c / (2 fs))."""
    return abs(velocity_mps) * (cfg.n_pulses / cfg.prf_hz) / (C / (2.0 * cfg.fs_hz))


def simulate_pulse_doppler(cfg: PulseDopplerConfig, tx, targets, noise_sigma: float = 0.0, rng=None, clutter=None) -> np.ndarray:
    """Fast-time x slow-time complex data of point targets (and optional clutter) in complex Gaussian noise.

    noise_sigma is the standard deviation of each of the real and imaginary parts, so the complex
    noise power per sample is 2 noise_sigma^2. clutter: optional array of the same shape, added as is.
    """
    tx = np.asarray(tx)
    lam = wavelength(cfg.fc_hz)
    data = np.zeros((cfg.n_pulses, cfg.n_fast), dtype=complex)
    p = np.arange(cfg.n_pulses)
    for tg in targets:
        delay = int(round(2.0 * tg.range_m * cfg.fs_hz / C))
        if delay < 0 or delay >= cfg.n_fast:
            raise ValueError(f"target at {tg.range_m} m is outside the recorded window")
        n = min(tx.size, cfg.n_fast - delay)
        doppler = np.exp(1j * 2 * np.pi * doppler_shift(tg.velocity_mps, cfg.fc_hz) * p / cfg.prf_hz)
        data[:, delay : delay + n] += tg.amplitude * np.exp(-1j * 4 * np.pi * tg.range_m / lam) * doppler[:, None] * tx[None, :n]
    if clutter is not None:
        data = data + clutter
    if noise_sigma > 0:
        rng = rng if rng is not None else np.random.default_rng(0)
        data = data + noise_sigma * (rng.normal(size=data.shape) + 1j * rng.normal(size=data.shape))
    return data


def range_axis(n_fast: int, fs_hz: float) -> np.ndarray:
    """Range (m) of each compressed fast-time sample: k c / (2 fs)."""
    return np.arange(n_fast) * C / (2.0 * fs_hz)


def velocity_axis(n_pulses: int, prf_hz: float, fc_hz: float) -> np.ndarray:
    """Radial velocity (m/s) of each Doppler bin after fftshift (positive = approaching)."""
    fd = np.fft.fftshift(np.fft.fftfreq(n_pulses, d=1.0 / prf_hz))
    return fd * wavelength(fc_hz) / 2.0


def range_doppler_map(data, tx, doppler_window: str | None = "hann") -> np.ndarray:
    """Complex range-Doppler map, shape (n_pulses, n_fast): range compression per pulse, then an FFT over slow time."""
    compressed = pulse_compress(np.asarray(data), tx)
    if doppler_window is not None:
        compressed = compressed * signal.get_window(doppler_window, compressed.shape[0])[:, None]
    return np.fft.fftshift(np.fft.fft(compressed, axis=0), axes=0)


def find_peaks_2d(power, n_peaks: int, exclude=(2, 2)):
    """Positions (row, col) of the n strongest peaks, suppressing a +/- exclude neighbourhood around each."""
    work = np.array(power, dtype=float)
    peaks = []
    for _ in range(n_peaks):
        r, c = np.unravel_index(np.argmax(work), work.shape)
        peaks.append((int(r), int(c)))
        work[max(r - exclude[0], 0) : r + exclude[0] + 1, max(c - exclude[1], 0) : c + exclude[1] + 1] = -np.inf
    return peaks


# ---------------------------------------------------------------- clutter and cancellers


def gaussian_clutter(n_pulses: int, n_fast: int, power: float, velocity_spread_mps: float, fc_hz: float, prf_hz: float, rng=None) -> np.ndarray:
    """Zero-mean clutter whose slow-time spectrum is Gaussian around zero Doppler (std = velocity_spread * 2 / lambda).

    Independent in fast time (each range cell has its own realization); complex Gaussian with the given
    total power per sample.
    """
    rng = rng if rng is not None else np.random.default_rng(0)
    white = (rng.normal(size=(n_pulses, n_fast)) + 1j * rng.normal(size=(n_pulses, n_fast))) / np.sqrt(2.0)
    fd = np.fft.fftfreq(n_pulses, d=1.0 / prf_hz)
    sigma_f = 2.0 * velocity_spread_mps / wavelength(fc_hz)
    shape = np.exp(-0.5 * (fd / sigma_f) ** 2) if sigma_f > 0 else (fd == 0).astype(float)
    shaped = np.fft.ifft(np.fft.fft(white, axis=0) * np.sqrt(shape)[:, None], axis=0)
    shaped *= np.sqrt(power / np.mean(np.abs(shaped) ** 2))
    return shaped


def pulse_canceller(data, order: int = 1, axis: int = 0) -> np.ndarray:
    """MTI canceller of the given order (repeated first differences along slow time); output is order samples shorter."""
    if order < 1:
        raise ValueError("order must be >= 1")
    return np.diff(np.asarray(data), n=order, axis=axis)


def canceller_gain(velocity_mps, prf_hz: float, fc_hz: float, order: int = 1):
    """Magnitude response |2 sin(pi fd / PRF)|^order of an order-N pulse canceller at the given velocities."""
    fd = doppler_shift(velocity_mps, fc_hz)
    return np.abs(2.0 * np.sin(np.pi * fd / prf_hz)) ** order


def blind_speeds(fc_hz: float, prf_hz: float, count: int = 3) -> np.ndarray:
    """Velocities at which a pulse canceller (or any PRF-sampled Doppler filter) blanks a target: k lambda PRF / 2."""
    return np.arange(1, count + 1) * wavelength(fc_hz) * prf_hz / 2.0


def nlms_predictor_cancel(x, order: int = 8, mu: float = 0.5, eps: float = 1e-9):
    """Single-channel adaptive clutter canceller: predict x[n] from the previous `order` samples with NLMS.

    Returns (residual, weights). The residual removes everything *predictable* from the past; a
    stationary narrowband target is predictable too, so it is cancelled along with the clutter
    (see notebook 3), unlike a fixed canceller with a null only at zero Doppler.
    """
    x = np.asarray(x, dtype=complex)
    if not 0.0 < mu < 2.0:
        raise ValueError("mu must satisfy 0 < mu < 2")
    w = np.zeros(order, dtype=complex)
    residual = np.zeros_like(x)
    for n in range(order, x.size):
        u = x[n - order : n][::-1]
        e = x[n] - np.vdot(w, u)
        w = w + mu * np.conj(e) * u / (eps + np.vdot(u, u).real)
        residual[n] = e
    residual[:order] = x[:order]
    return residual, w

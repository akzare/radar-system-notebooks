"""Pulse-compression waveforms and matched filtering.

Convention: ``pulse_compress(rx, tx)[k]`` is the correlation of the received samples with the
transmitted waveform at a delay of k samples, so a target at two-way delay k / fs shows up at
index k. (The common mistake is to correlate with a *time-reversed* conjugate waveform: that
convolves the echo with the chirp and spreads it instead of compressing it.)
"""

from __future__ import annotations

import numpy as np
from scipy import signal


def lfm_chirp(bandwidth_hz: float, duration_s: float, fs_hz: float, centered: bool = True) -> np.ndarray:
    """Complex baseband linear FM pulse sweeping bandwidth_hz over duration_s.

    centered=True sweeps -B/2 .. +B/2, otherwise 0 .. B. A complex baseband signal needs
    fs >= B; a smaller fs aliases the sweep, and the "range resolution" c / (2 B) is then not
    achieved, so this raises ValueError.
    """
    if bandwidth_hz <= 0 or duration_s <= 0 or fs_hz <= 0:
        raise ValueError("bandwidth_hz, duration_s and fs_hz must be positive")
    if fs_hz < bandwidth_hz:
        raise ValueError(f"fs ({fs_hz:g} Hz) must be at least the bandwidth ({bandwidth_hz:g} Hz) for complex baseband sampling")
    n = int(round(duration_s * fs_hz))
    t = np.arange(n) / fs_hz
    f0 = -bandwidth_hz / 2.0 if centered else 0.0
    rate = bandwidth_hz / duration_s
    return np.exp(1j * 2 * np.pi * (f0 * t + 0.5 * rate * t**2))


def matched_filter_taps(tx) -> np.ndarray:
    """FIR taps conj(tx[::-1]) for use with a *convolution* (np.convolve / fftconvolve)."""
    return np.conj(np.asarray(tx)[::-1])


def pulse_compress(rx, tx) -> np.ndarray:
    """Matched-filter output aligned to delay: out[k] = sum_n rx[n + k] conj(tx[n]); same length as rx.

    rx may be one record (1-D) or a stack of records (rows are compressed independently).
    """
    rx = np.asarray(rx)
    tx = np.asarray(tx)
    if tx.size > rx.shape[-1]:
        raise ValueError("received record is shorter than the transmitted waveform")
    pad = np.zeros(rx.shape[:-1] + (tx.size - 1,), dtype=np.result_type(rx.dtype, tx.dtype))
    padded = np.concatenate([rx, pad], axis=-1)
    if rx.ndim == 1:
        return signal.correlate(padded, tx, mode="valid", method="fft")
    return np.stack([signal.correlate(row, tx, mode="valid", method="fft") for row in padded])


def width_3db(x) -> int:
    """Number of contiguous samples around the peak within 3 dB of it (amplitude >= peak / sqrt 2)."""
    a = np.abs(np.asarray(x))
    peak = int(np.argmax(a))
    level = a[peak] / np.sqrt(2.0)
    lo = peak
    while lo > 0 and a[lo - 1] >= level:
        lo -= 1
    hi = peak
    while hi < a.size - 1 and a[hi + 1] >= level:
        hi += 1
    return hi - lo + 1


def mainlobe_halfwidth(x) -> int:
    """Samples from the peak to the first null (first local minimum on the right): the main lobe's half-width."""
    a = np.abs(np.asarray(x))
    k = int(np.argmax(a))
    j = k
    while j < a.size - 1 and a[j + 1] < a[j]:
        j += 1
    return j - k


def peak_sidelobe_db(x, mainlobe_halfwidth: int) -> float:
    """Highest sidelobe in dB relative to the peak, ignoring +/- mainlobe_halfwidth samples around it."""
    a = np.abs(np.asarray(x))
    peak = int(np.argmax(a))
    mask = np.ones(a.size, dtype=bool)
    mask[max(peak - mainlobe_halfwidth, 0) : peak + mainlobe_halfwidth + 1] = False
    return float(20 * np.log10(a[mask].max() / a[peak]))


def windowed_chirp(tx, window: str = "taylor", **kwargs) -> np.ndarray:
    """Chirp multiplied by an amplitude window (lowers range sidelobes, widens the main lobe)."""
    n = len(tx)
    if window == "taylor":
        w = signal.windows.taylor(n, nbar=kwargs.get("nbar", 4), sll=kwargs.get("sll", 35))
    else:
        w = signal.get_window(window, n)
    return np.asarray(tx) * w

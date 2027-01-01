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

    Parameters
    ----------
    bandwidth_hz : float
        Swept bandwidth B (Hz).
    duration_s : float
        Pulse length T (s).
    fs_hz : float
        Complex sample rate (Hz), at least B.
    centered : bool
        Sweep symmetric around zero frequency (True) or from 0 to B (False).

    Returns
    -------
    The unit-amplitude complex pulse, round(T fs) samples long.
    """
    # Every physical quantity must be positive.
    if bandwidth_hz <= 0 or duration_s <= 0 or fs_hz <= 0:
        raise ValueError("bandwidth_hz, duration_s and fs_hz must be positive")
    # Complex sampling covers a band of width fs, so the sweep must fit into it.
    if fs_hz < bandwidth_hz:
        raise ValueError(f"fs ({fs_hz:g} Hz) must be at least the bandwidth ({bandwidth_hz:g} Hz) for complex baseband sampling")
    # Number of samples in the pulse.
    n = int(round(duration_s * fs_hz))
    # Sample times (s), starting at 0.
    t = np.arange(n) / fs_hz
    # Start frequency (Hz): -B/2 for a centered sweep, 0 otherwise.
    f0 = -bandwidth_hz / 2.0 if centered else 0.0
    # Sweep rate (Hz/s): the instantaneous frequency is f0 + rate t.
    rate = bandwidth_hz / duration_s
    # Phase = 2 pi times the integral of the instantaneous frequency: f0 t + rate t^2 / 2.
    return np.exp(1j * 2 * np.pi * (f0 * t + 0.5 * rate * t**2))


def matched_filter_taps(tx) -> np.ndarray:
    """FIR taps conj(tx[::-1]) for use with a *convolution* (np.convolve / fftconvolve).

    Parameters
    ----------
    tx : array
        Transmitted waveform samples.

    Returns
    -------
    The time-reversed conjugate of tx. Convolving with it equals correlating with tx.
    """
    # Reverse in time and conjugate: convolution with these taps is a correlation with tx.
    return np.conj(np.asarray(tx)[::-1])


def pulse_compress(rx, tx) -> np.ndarray:
    """Matched-filter output aligned to delay: out[k] = sum_n rx[n + k] conj(tx[n]); same length as rx.

    rx may be one record (1-D) or a stack of records (rows are compressed independently).

    Parameters
    ----------
    rx : array
        Received samples, shape (n,) or (records, n).
    tx : array
        Transmitted waveform, at most n samples long.

    Returns
    -------
    The compressed record(s), the same shape as rx; index k is a two-way delay of k samples.
    """
    # Work on arrays, whatever the caller passed.
    rx = np.asarray(rx)
    tx = np.asarray(tx)
    # A correlation over a record shorter than the pulse has no valid output.
    if tx.size > rx.shape[-1]:
        raise ValueError("received record is shorter than the transmitted waveform")
    # Zeros after each record (len(tx) - 1 samples), so that echoes near the end still correlate.
    pad = np.zeros(rx.shape[:-1] + (tx.size - 1,), dtype=np.result_type(rx.dtype, tx.dtype))
    # Each record followed by its padding.
    padded = np.concatenate([rx, pad], axis=-1)
    # One record: the "valid" correlation gives exactly len(rx) outputs, one per delay.
    # scipy.signal.correlate conjugates its second argument, which makes it a matched filter.
    if rx.ndim == 1:
        return signal.correlate(padded, tx, mode="valid", method="fft")
    # A stack of records: compress each row in the same way.
    return np.stack([signal.correlate(row, tx, mode="valid", method="fft") for row in padded])


def width_3db(x) -> int:
    """Number of contiguous samples around the peak within 3 dB of it (amplitude >= peak / sqrt 2).

    Parameters
    ----------
    x : array
        Real or complex samples; their magnitudes are used.

    Returns
    -------
    The width in samples, counting the peak itself.
    """
    # Magnitudes of the samples.
    a = np.abs(np.asarray(x))
    # Index of the largest magnitude.
    peak = int(np.argmax(a))
    # Half power is 1/sqrt(2) in amplitude.
    level = a[peak] / np.sqrt(2.0)
    # Walk left while the neighbor is still at or above the level.
    lo = peak
    while lo > 0 and a[lo - 1] >= level:
        lo -= 1
    # Walk right in the same way.
    hi = peak
    while hi < a.size - 1 and a[hi + 1] >= level:
        hi += 1
    # Inclusive count of samples from lo to hi.
    return hi - lo + 1


def mainlobe_halfwidth(x) -> int:
    """Samples from the peak to the first null (first local minimum on the right): the main lobe's half-width.

    Parameters
    ----------
    x : array
        Real or complex samples; their magnitudes are used.

    Returns
    -------
    The distance in samples from the peak to the first local minimum on its right.
    """
    # Magnitudes of the samples.
    a = np.abs(np.asarray(x))
    # Index of the peak.
    k = int(np.argmax(a))
    # Move right while the magnitude keeps falling; stop at the first local minimum.
    j = k
    while j < a.size - 1 and a[j + 1] < a[j]:
        j += 1
    # Half-width in samples.
    return j - k


def peak_sidelobe_db(x, mainlobe_halfwidth: int) -> float:
    """Highest sidelobe in dB relative to the peak, ignoring +/- mainlobe_halfwidth samples around it.

    Parameters
    ----------
    x : array
        Real or complex samples; their magnitudes are used.
    mainlobe_halfwidth : int
        Samples on each side of the peak that belong to the main lobe.

    Returns
    -------
    The peak sidelobe level in dB (negative when the sidelobes are lower than the peak). ValueError if the
    main lobe covers every sample, so that no sidelobe is left (audit B6).
    """
    # Magnitudes of the samples.
    a = np.abs(np.asarray(x))
    # Index of the peak.
    peak = int(np.argmax(a))
    # Mask that keeps every sample outside the main lobe.
    mask = np.ones(a.size, dtype=bool)
    mask[max(peak - mainlobe_halfwidth, 0) : peak + mainlobe_halfwidth + 1] = False
    # No sample outside the main lobe: there is no sidelobe to measure (audit B6).
    if not mask.any():
        raise ValueError(f"mainlobe_halfwidth = {mainlobe_halfwidth} covers all {a.size} samples, so no sidelobe is left")
    # Largest remaining magnitude relative to the peak, in dB of amplitude (20 log10).
    return float(20 * np.log10(a[mask].max() / a[peak]))


def windowed_chirp(tx, window: str = "taylor", **kwargs) -> np.ndarray:
    """Chirp multiplied by an amplitude window (lowers range sidelobes, widens the main lobe).

    Parameters
    ----------
    tx : array
        The pulse to taper.
    window : str
        "taylor" (with optional nbar and sll keyword arguments), or any name scipy.signal.get_window knows.

    Returns
    -------
    The tapered pulse, the same length as tx.
    """
    # Window length equals the pulse length.
    n = len(tx)
    # Taylor window: nbar near-in sidelobes held at sll dB below the peak (defaults 4 and 35 dB).
    if window == "taylor":
        w = signal.windows.taylor(n, nbar=kwargs.get("nbar", 4), sll=kwargs.get("sll", 35))
    # Any other window by name.
    else:
        w = signal.get_window(window, n)
    # Amplitude taper applied sample by sample.
    return np.asarray(tx) * w

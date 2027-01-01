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
    """Settings of one coherent processing interval (CPI), in SI units."""

    fc_hz: float  # carrier frequency
    fs_hz: float  # complex baseband sample rate
    prf_hz: float  # pulse repetition frequency
    n_pulses: int  # pulses in the coherent processing interval
    n_fast: int  # fast-time samples recorded per pulse (must cover the longest delay plus the pulse)


@dataclass(frozen=True)
class Target:
    """A point target: range (m), radial velocity (m/s, positive approaching) and echo amplitude."""

    range_m: float
    velocity_mps: float  # positive = approaching
    amplitude: float = 1.0  # linear voltage amplitude of the echo (before noise)


def range_migration_cells(cfg: PulseDopplerConfig, velocity_mps: float) -> float:
    """Range-cell migration over the CPI in cells of size c / (2 fs): |v| * T_cpi / (c / (2 fs)).

    Parameters
    ----------
    cfg : PulseDopplerConfig
        The CPI settings.
    velocity_mps : float
        Radial velocity (m/s).

    Returns
    -------
    How many range cells the target moves during the CPI; well below 1 means migration can be ignored.
    """
    # Distance moved in one CPI (|v| times n_pulses / PRF), divided by the range-cell size c / (2 fs).
    return abs(velocity_mps) * (cfg.n_pulses / cfg.prf_hz) / (C / (2.0 * cfg.fs_hz))


def simulate_pulse_doppler(cfg: PulseDopplerConfig, tx, targets, noise_sigma: float = 0.0, rng=None, clutter=None) -> np.ndarray:
    """Fast-time x slow-time complex data of point targets (and optional clutter) in complex Gaussian noise.

    noise_sigma is the standard deviation of each of the real and imaginary parts, so the complex
    noise power per sample is 2 noise_sigma^2. clutter: optional array of the same shape, added as is.

    Parameters
    ----------
    cfg : PulseDopplerConfig
        The CPI settings.
    tx : array
        Transmitted pulse samples at cfg.fs_hz.
    targets : iterable of Target
        Point targets; each must lie inside the recorded window.
    noise_sigma : float
        Noise standard deviation per real and per imaginary part.
    rng : numpy.random.Generator, optional
        Noise generator; a fixed seed (0) when omitted.
    clutter : array, optional
        Clutter of shape (n_pulses, n_fast), added before the noise.

    Returns
    -------
    Complex data of shape (n_pulses, n_fast).
    """
    # The pulse as an array.
    tx = np.asarray(tx)
    # Carrier wavelength (m), for the range phase.
    lam = wavelength(cfg.fc_hz)
    # Empty data cube: one row per pulse, one column per fast-time sample.
    data = np.zeros((cfg.n_pulses, cfg.n_fast), dtype=complex)
    # Pulse index p = 0 .. n_pulses - 1 (slow time).
    p = np.arange(cfg.n_pulses)
    for tg in targets:
        # Two-way delay in whole samples: 2 R / c seconds times fs.
        delay = int(round(2.0 * tg.range_m * cfg.fs_hz / C))
        # The echo must start inside the recorded window.
        if delay < 0 or delay >= cfg.n_fast:
            raise ValueError(f"target at {tg.range_m} m is outside the recorded window")
        # Echo samples that fit before the window ends (the pulse may be cut at the far edge).
        n = min(tx.size, cfg.n_fast - delay)
        # Next two lines: the pulse-to-pulse Doppler phase exp(j 2 pi fd p / PRF), then the echo
        # added at its delay, scaled by its amplitude and the fixed two-way range phase exp(-j 4 pi R / lambda).
        doppler = np.exp(1j * 2 * np.pi * doppler_shift(tg.velocity_mps, cfg.fc_hz) * p / cfg.prf_hz)
        data[:, delay : delay + n] += tg.amplitude * np.exp(-1j * 4 * np.pi * tg.range_m / lam) * doppler[:, None] * tx[None, :n]
    # Clutter, if given, is added unchanged.
    if clutter is not None:
        data = data + clutter
    # White complex Gaussian noise: noise_sigma per real and per imaginary part.
    if noise_sigma > 0:
        rng = rng if rng is not None else np.random.default_rng(0)
        data = data + noise_sigma * (rng.normal(size=data.shape) + 1j * rng.normal(size=data.shape))
    return data


def range_axis(n_fast: int, fs_hz: float) -> np.ndarray:
    """Range (m) of each compressed fast-time sample: k c / (2 fs).

    Parameters
    ----------
    n_fast : int
        Number of fast-time samples.
    fs_hz : float
        Sample rate (Hz).
    """
    # Sample k is a two-way delay of k / fs seconds, which is a range of k c / (2 fs).
    return np.arange(n_fast) * C / (2.0 * fs_hz)


def velocity_axis(n_pulses: int, prf_hz: float, fc_hz: float) -> np.ndarray:
    """Radial velocity (m/s) of each Doppler bin after fftshift (positive = approaching).

    Parameters
    ----------
    n_pulses : int
        Number of pulses (Doppler bins).
    prf_hz : float
        Pulse repetition frequency (Hz).
    fc_hz : float
        Carrier frequency (Hz).
    """
    # Doppler frequency of each FFT bin (Hz), reordered from -PRF/2 to +PRF/2 as the map is.
    fd = np.fft.fftshift(np.fft.fftfreq(n_pulses, d=1.0 / prf_hz))
    # v = fd lambda / 2, the inverse of the two-way Doppler formula.
    return fd * wavelength(fc_hz) / 2.0


def range_doppler_map(data, tx, doppler_window: str | None = "hann") -> np.ndarray:
    """Complex range-Doppler map, shape (n_pulses, n_fast): range compression per pulse, then an FFT over slow time.

    Parameters
    ----------
    data : array
        Raw data of shape (n_pulses, n_fast).
    tx : array
        Transmitted pulse, for the matched filter.
    doppler_window : str or None
        Slow-time taper name (scipy.signal.get_window), or None for no taper.

    Returns
    -------
    The complex map: rows are Doppler bins (zero Doppler in the middle), columns are range samples.
    """
    # Matched filter along fast time, pulse by pulse.
    compressed = pulse_compress(np.asarray(data), tx)
    # Optional slow-time taper to lower the Doppler sidelobes.
    if doppler_window is not None:
        compressed = compressed * signal.get_window(doppler_window, compressed.shape[0])[:, None]
    # FFT over pulses, shifted so that zero Doppler sits in the middle row.
    return np.fft.fftshift(np.fft.fft(compressed, axis=0), axes=0)


def find_peaks_2d(power, n_peaks: int, exclude=(2, 2)):
    """Positions (row, col) of the n strongest peaks, suppressing a +/- exclude neighbourhood around each.

    Parameters
    ----------
    power : 2-D array
        A real map, for example |range-Doppler map|^2.
    n_peaks : int
        Largest number of peaks to return.
    exclude : (int, int)
        Rows and columns blanked on each side of every peak found.

    Returns
    -------
    A list of (row, col) tuples, strongest first. It is shorter than n_peaks when the blanking has covered
    the whole map first (audit B3), rather than repeating cell (0, 0).
    """
    # A float copy, so that blanking does not touch the caller's array.
    work = np.array(power, dtype=float)
    peaks = []
    for _ in range(n_peaks):
        # The strongest remaining cell.
        r, c = np.unravel_index(np.argmax(work), work.shape)
        # Every cell is blanked (minus infinity): no peak is left, so stop (audit B3).
        if work[r, c] == -np.inf:
            break
        peaks.append((int(r), int(c)))
        # Blank its neighbourhood so the next pass finds a different peak.
        work[max(r - exclude[0], 0) : r + exclude[0] + 1, max(c - exclude[1], 0) : c + exclude[1] + 1] = -np.inf
    return peaks


# ---------------------------------------------------------------- clutter and cancellers


def gaussian_clutter(n_pulses: int, n_fast: int, power: float, velocity_spread_mps: float, fc_hz: float, prf_hz: float, rng=None) -> np.ndarray:
    """Zero-mean clutter whose slow-time spectrum is Gaussian around zero Doppler (std = velocity_spread * 2 / lambda).

    Independent in fast time (each range cell has its own realization); complex Gaussian with the given
    total power per sample.

    Parameters
    ----------
    n_pulses, n_fast : int
        Shape of the data cube.
    power : float
        Mean power per sample (linear).
    velocity_spread_mps : float
        Standard deviation of the clutter velocity (m/s); 0 gives a pure zero-Doppler line.
    fc_hz, prf_hz : float
        Carrier frequency and PRF (Hz).
    rng : numpy.random.Generator, optional
        Generator; a fixed seed (0) when omitted.
    """
    # Generator: the caller's, or a fixed seed for reproducibility.
    rng = rng if rng is not None else np.random.default_rng(0)
    # Unit-power white complex Gaussian noise, one realization per range cell.
    white = (rng.normal(size=(n_pulses, n_fast)) + 1j * rng.normal(size=(n_pulses, n_fast))) / np.sqrt(2.0)
    # Doppler frequency of each slow-time FFT bin (Hz), in FFT order.
    fd = np.fft.fftfreq(n_pulses, d=1.0 / prf_hz)
    # Doppler spread (Hz) from the velocity spread: fd = 2 v / lambda.
    sigma_f = 2.0 * velocity_spread_mps / wavelength(fc_hz)
    # Gaussian power spectrum around zero Doppler; with no spread, only the zero-Doppler bin.
    shape = np.exp(-0.5 * (fd / sigma_f) ** 2) if sigma_f > 0 else (fd == 0).astype(float)
    # Color the noise in slow time: multiply its spectrum by the square root of the power spectrum.
    shaped = np.fft.ifft(np.fft.fft(white, axis=0) * np.sqrt(shape)[:, None], axis=0)
    # Scale so that the mean power per sample is exactly `power`.
    shaped *= np.sqrt(power / np.mean(np.abs(shaped) ** 2))
    return shaped


def pulse_canceller(data, order: int = 1, axis: int = 0) -> np.ndarray:
    """MTI canceller of the given order (repeated first differences along slow time); output is order samples shorter.

    Parameters
    ----------
    data : array
        Data with slow time along `axis`.
    order : int
        Number of differences, at least 1 (1: two-pulse canceller, 2: three-pulse canceller).
    axis : int
        Slow-time axis.
    """
    # A canceller needs at least one difference.
    if order < 1:
        raise ValueError("order must be >= 1")
    # Repeated first differences: binomial weights (1, -1), (1, -2, 1), ...
    return np.diff(np.asarray(data), n=order, axis=axis)


def canceller_gain(velocity_mps, prf_hz: float, fc_hz: float, order: int = 1):
    """Magnitude response |2 sin(pi fd / PRF)|^order of an order-N pulse canceller at the given velocities.

    Parameters
    ----------
    velocity_mps : float or array
        Radial velocities (m/s).
    prf_hz, fc_hz : float
        PRF and carrier frequency (Hz).
    order : int
        Canceller order.

    Returns
    -------
    The linear amplitude gain (2 at the best velocity of a first-order canceller).
    """
    # Doppler shift of each velocity (Hz).
    fd = doppler_shift(velocity_mps, fc_hz)
    # One difference has gain |1 - exp(-j 2 pi fd / PRF)| = |2 sin(pi fd / PRF)|; order N raises it to N.
    return np.abs(2.0 * np.sin(np.pi * fd / prf_hz)) ** order


def blind_speeds(fc_hz: float, prf_hz: float, count: int = 3) -> np.ndarray:
    """Velocities at which a pulse canceller (or any PRF-sampled Doppler filter) blanks a target: k lambda PRF / 2.

    Parameters
    ----------
    fc_hz, prf_hz : float
        Carrier frequency and PRF (Hz).
    count : int
        Number of blind speeds to return, k = 1 .. count.

    Returns
    -------
    The blind speeds (m/s).
    """
    # fd = k PRF aliases to zero Doppler; with v = fd lambda / 2 that is k lambda PRF / 2.
    return np.arange(1, count + 1) * wavelength(fc_hz) * prf_hz / 2.0


def nlms_predictor_cancel(x, order: int = 8, mu: float = 0.5, eps: float = 1e-9):
    """Single-channel adaptive clutter canceller: predict x[n] from the previous `order` samples with NLMS.

    Returns (residual, weights). The residual removes everything *predictable* from the past; a
    stationary narrowband target is predictable too, so it is cancelled along with the clutter
    (see notebook 3), unlike a fixed canceller with a null only at zero Doppler.

    Parameters
    ----------
    x : array
        Complex slow-time samples of one range cell.
    order : int
        Number of past samples used for the prediction.
    mu : float
        NLMS step size, 0 < mu < 2.
    eps : float
        Regularizer that keeps the normalization finite for a zero input.
    """
    # Complex samples, so that the weights and the error are complex too.
    x = np.asarray(x, dtype=complex)
    # NLMS converges in the mean only for 0 < mu < 2.
    if not 0.0 < mu < 2.0:
        raise ValueError("mu must satisfy 0 < mu < 2")
    # Prediction weights, starting at zero.
    w = np.zeros(order, dtype=complex)
    # Prediction error, one value per input sample.
    residual = np.zeros_like(x)
    for n in range(order, x.size):
        # The `order` previous samples, newest first.
        u = x[n - order : n][::-1]
        # Error between the sample and its prediction w^H u.
        e = x[n] - np.vdot(w, u)
        # NLMS update: a step along u, normalized by the input power ||u||^2.
        w = w + mu * np.conj(e) * u / (eps + np.vdot(u, u).real)
        # Store the error: this is the canceller output.
        residual[n] = e
    # The first `order` samples have no full history; they are passed through unchanged.
    residual[:order] = x[:order]
    return residual, w

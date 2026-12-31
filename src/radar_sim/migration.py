"""Range migration and motion compensation for long coherent integration.

When a target moves by more than a fraction of a range cell during the coherent processing interval (CPI), two
things go wrong with plain pulse-Doppler processing (range compression, then an FFT across pulses):

* *envelope migration*: the target's echo moves from range cell to range cell, so a Doppler FFT at any single
  cell integrates only the few pulses for which the target is in that cell;
* *Doppler spreading*: acceleration adds a quadratic phase across pulses, which smears the Doppler peak.

A phase correction alone cannot fix the first problem (the energy is in the wrong cell, not just in the wrong phase).
This module provides a simulator with true per-pulse motion and four compensation methods, all acting on
*range-compressed* data ``compressed[pulse, range_cell]``:

* ``velocity_compensate`` / ``rft_map``: align the range profiles along a hypothesized motion law and remove its phase,
  then integrate (the Radon-Fourier idea: a search over velocity that is not limited to the PRF-unambiguous range);
* ``keystone_transform``: rescale slow time per range frequency so that linear range walk is removed *without knowing
  the velocity* (valid for velocities inside the unambiguous range);
* acceleration terms in ``velocity_compensate``;
* ``autofocus``: parametric search for the velocity and acceleration that maximize the integrated peak.

Conventions: velocity and acceleration are positive towards the radar, so the range at time t is
r(t) = r0 - v t - a t^2 / 2 and the Doppler shift is +2 v fc / c (as in ``radar_sim.rdmap``).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .radar_eq import C, wavelength
from .rdmap import PulseDopplerConfig
from .waveforms import pulse_compress


@dataclass(frozen=True)
class MovingTarget:
    """A point target with constant radial acceleration: range at pulse 0 (m), velocity (m/s), acceleration (m/s^2)."""

    range_m: float  # range at pulse 0
    velocity_mps: float  # radial velocity, positive = approaching
    acceleration_mps2: float = 0.0  # radial acceleration, positive = towards the radar
    amplitude: float = 1.0


def range_walk_cells(velocity_mps: float, cpi_s: float, fs_hz: float, acceleration_mps2: float = 0.0) -> float:
    """Total range migration over the CPI in range cells of size c / (2 fs): |v T + a T^2 / 2| / cell.

    Parameters
    ----------
    velocity_mps : float
        Radial velocity (m/s).
    cpi_s : float
        CPI length T (s).
    fs_hz : float
        Sample rate (Hz), which sets the cell size.
    acceleration_mps2 : float
        Radial acceleration (m/s^2).
    """
    # Distance closed during the CPI, divided by the range-cell size.
    return abs(velocity_mps * cpi_s + 0.5 * acceleration_mps2 * cpi_s**2) / (C / (2.0 * fs_hz))


def target_range(target: MovingTarget, t_s) -> np.ndarray:
    """Range at the given times: r0 - v t - a t^2 / 2.

    Parameters
    ----------
    target : MovingTarget
        The target.
    t_s : float or array
        Times since pulse 0 (s).
    """
    # Times as a float array.
    t = np.asarray(t_s, dtype=float)
    # Positive velocity and acceleration both shorten the range.
    return target.range_m - target.velocity_mps * t - 0.5 * target.acceleration_mps2 * t**2


def simulate_moving_targets(cfg: PulseDopplerConfig, tx, targets, noise_sigma: float = 0.0, rng=None) -> np.ndarray:
    """Fast-time x slow-time echoes of targets whose range changes pulse by pulse (fractional delays, exact carrier phase).

    Each pulse gets the transmitted waveform delayed by 2 r(t_p) / c through a linear phase in the frequency domain,
    multiplied by exp(-j 4 pi r(t_p) / lambda), so Doppler and range migration both follow from the motion itself.
    Requires the echoes to stay inside the recorded window (cfg.n_fast samples) with margin for the pulse length.

    Parameters
    ----------
    cfg : PulseDopplerConfig
        The CPI settings.
    tx : array
        Transmitted pulse.
    targets : iterable of MovingTarget
        The targets.
    noise_sigma : float
        Noise standard deviation per real and per imaginary part.
    rng : numpy.random.Generator, optional
        Noise generator; a fixed seed (0) when omitted.
    """
    # The pulse as an array, and the record length.
    tx = np.asarray(tx)
    n_fast = cfg.n_fast
    # Spectrum of the zero-padded pulse, used for fractional delays.
    spectrum = np.fft.fft(np.concatenate([tx, np.zeros(n_fast - tx.size, dtype=complex)]))
    freq = np.fft.fftfreq(n_fast)  # cycles per sample
    # Time of each pulse (s).
    t_pulse = np.arange(cfg.n_pulses) / cfg.prf_hz
    # Carrier wavelength (m).
    lam = wavelength(cfg.fc_hz)
    data = np.zeros((cfg.n_pulses, n_fast), dtype=complex)
    for tg in targets:
        # Range at every pulse (m), and the matching two-way delay in (fractional) samples.
        r_p = target_range(tg, t_pulse)
        delay_samples = 2.0 * r_p * cfg.fs_hz / C
        # The frequency-domain delay is circular, so the echo must not wrap around the window.
        if delay_samples.min() < 0 or delay_samples.max() + tx.size >= n_fast:
            raise ValueError("a target leaves the recorded range window during the CPI; enlarge n_fast")
        # Delay the pulse by delay_samples: a linear phase exp(-j 2 pi f tau) in the frequency domain.
        shifted = np.fft.ifft(spectrum[None, :] * np.exp(-1j * 2 * np.pi * freq[None, :] * delay_samples[:, None]), axis=1)
        # Carrier phase exp(-j 4 pi r / lambda) of each pulse: it carries the Doppler of the motion.
        data += tg.amplitude * np.exp(-1j * 4 * np.pi * r_p / lam)[:, None] * shifted
    # White complex Gaussian noise: noise_sigma per real and per imaginary part.
    if noise_sigma > 0:
        rng = rng if rng is not None else np.random.default_rng(0)
        data = data + noise_sigma * (rng.normal(size=data.shape) + 1j * rng.normal(size=data.shape))
    return data


def range_compress(data, tx) -> np.ndarray:
    """Matched-filter every pulse (index k of the output is a delay of k samples).

    Parameters
    ----------
    data : array
        Raw data (n_pulses, n_fast).
    tx : array
        Transmitted pulse.
    """
    # The same matched filter as radar_sim.waveforms.pulse_compress, row by row.
    return pulse_compress(np.asarray(data), tx)


def align_ranges(compressed, shift_cells) -> np.ndarray:
    """out[p, k] = compressed[p, k + shift_cells[p]] with fractional shifts through the frequency domain (circular in range).

    Parameters
    ----------
    compressed : array
        Range-compressed data (n_pulses, n_range).
    shift_cells : float or array
        Shift of each pulse, in (fractional) range cells.
    """
    # Data as an array, and one shift per pulse.
    c = np.asarray(compressed)
    shift = np.broadcast_to(np.asarray(shift_cells, dtype=float), (c.shape[0],))
    # Range frequency of each FFT bin (cycles per cell).
    freq = np.fft.fftfreq(c.shape[1])
    # A linear phase exp(+j 2 pi f s) advances each row by s cells.
    return np.fft.ifft(np.fft.fft(c, axis=1) * np.exp(1j * 2 * np.pi * freq[None, :] * shift[:, None]), axis=1)


def motion_offsets_m(cfg: PulseDopplerConfig, velocity_mps: float, acceleration_mps2: float = 0.0) -> np.ndarray:
    """Range *decrease* of a target with the given motion at each pulse: v t + a t^2 / 2.

    Parameters
    ----------
    cfg : PulseDopplerConfig
        The CPI settings (pulse times).
    velocity_mps, acceleration_mps2 : float
        Hypothesized motion (m/s, m/s^2), positive towards the radar.
    """
    # Time of each pulse (s).
    t = np.arange(cfg.n_pulses) / cfg.prf_hz
    # Distance closed since pulse 0 (m).
    return velocity_mps * t + 0.5 * acceleration_mps2 * t**2


def velocity_compensate(compressed, cfg: PulseDopplerConfig, velocity_mps: float, acceleration_mps2: float = 0.0, align: bool = True, remove_phase: bool = True) -> np.ndarray:
    """Undo a hypothesized motion law: shift every pulse's range profile back to pulse 0 and remove the carrier phase of the motion.

    align=False applies only the phase correction (the "Doppler-based compensation" of the original text); it does not
    fix range-cell migration. After full compensation a target that really moves this way is a constant
    (coherent) return across pulses at its pulse-0 range cell.

    Parameters
    ----------
    compressed : array
        Range-compressed data (n_pulses, n_range).
    cfg : PulseDopplerConfig
        The CPI settings.
    velocity_mps, acceleration_mps2 : float
        Hypothesized motion.
    align : bool
        Shift the range profiles (fixes envelope migration).
    remove_phase : bool
        Remove the motion's carrier phase (fixes the Doppler phase).
    """
    delta = motion_offsets_m(cfg, velocity_mps, acceleration_mps2)  # metres the target has closed by pulse p
    out = np.asarray(compressed)
    # The echo of pulse p sits delta closer; shift it back by delta, in cells of c / (2 fs).
    if align:
        out = align_ranges(out, -delta * 2.0 * cfg.fs_hz / C)
    # The motion added the phase +4 pi delta / lambda; multiply by its conjugate.
    if remove_phase:
        out = out * np.exp(-1j * 4 * np.pi * delta / wavelength(cfg.fc_hz))[:, None]
    return out


def coherent_sum(aligned, window: str | None = None) -> np.ndarray:
    """Sum over pulses (optionally windowed): the coherent integration of motion-compensated data, shape (n_range,).

    Parameters
    ----------
    aligned : array
        Compensated data (n_pulses, n_range).
    window : str, optional
        Slow-time taper name for scipy.signal.get_window.
    """
    # scipy.signal is needed only here.
    from scipy import signal

    a = np.asarray(aligned)
    # Uniform weights, or a taper across the pulses.
    w = np.ones(a.shape[0]) if window is None else signal.get_window(window, a.shape[0])
    # Weighted sum over pulses for every range cell.
    return (a * w[:, None]).sum(axis=0)


def rft_map(compressed, cfg: PulseDopplerConfig, velocities, acceleration_mps2: float = 0.0, window: str | None = None) -> np.ndarray:
    """Radon-Fourier style map, shape (n_velocities, n_range): the coherent sum of the data compensated for each trial velocity.

    Unlike a Doppler FFT, the trial velocities are not limited to the PRF-unambiguous interval, and every cell is
    integrated along its own migration line.

    Parameters
    ----------
    compressed : array
        Range-compressed data.
    cfg : PulseDopplerConfig
        The CPI settings.
    velocities : array
        Trial velocities (m/s).
    acceleration_mps2 : float
        Acceleration assumed for every trial (m/s^2).
    window : str, optional
        Slow-time taper.
    """
    # One row per trial velocity: compensate, then integrate coherently.
    return np.stack([coherent_sum(velocity_compensate(compressed, cfg, v, acceleration_mps2), window) for v in np.asarray(velocities, dtype=float)])


def _lagrange_columns(f, pos, order: int = 6):
    """Evaluate f[:, k] at fractional row positions pos[:, k] with local Lagrange interpolation (edge samples are clamped).

    Parameters
    ----------
    f : array
        Samples (m, k); each column is interpolated separately.
    pos : array
        Fractional row positions (m, k).
    order : int
        Number of interpolation nodes (an even number centres them on the position).
    """
    m, k = f.shape
    half = order // 2
    # First node of each stencil: `half` nodes at or below the position, the rest above.
    base = np.floor(pos).astype(int) - (half - 1)
    nodes = base[..., None] + np.arange(order)  # (m, k, order) node indices
    # Lagrange basis weights: the product over i != j of (pos - x_i) / (x_j - x_i).
    weights = np.ones(nodes.shape)
    for j in range(order):
        for i in range(order):
            if i != j:
                weights[..., j] *= (pos - nodes[..., i]) / (nodes[..., j] - nodes[..., i])
    # Nodes outside the data repeat the edge samples.
    idx = np.clip(nodes, 0, m - 1)
    # Column index of every node, for fancy indexing.
    cols = np.arange(k)[None, :, None]
    # Weighted sum of the node samples.
    return np.sum(f[idx, cols] * weights, axis=-1)


def estimate_doppler_hint(compressed) -> float:
    """Coarse normalized Doppler (cycles per pulse, in (-0.5, 0.5]) of the strongest slow-time frequency summed over all range cells.

    Parameters
    ----------
    compressed : array
        Range-compressed data (n_pulses, n_range).
    """
    c = np.asarray(compressed)
    m = c.shape[0]
    # An 8-times zero-padded slow-time FFT, for a finer frequency grid.
    n_fft = 8 * m
    # Energy at each slow-time frequency, summed over range cells.
    energy = (np.abs(np.fft.fft(c, n=n_fft, axis=0)) ** 2).sum(axis=1)
    # Frequency of each bin (cycles per pulse).
    freq = np.fft.fftfreq(n_fft)
    # The strongest one.
    return float(freq[int(np.argmax(energy))])


def keystone_transform(compressed, cfg: PulseDopplerConfig, order: int = 6, chunk: int = 128, doppler_hint=None) -> np.ndarray:
    """Keystone transform of range-compressed data: removes *linear* range walk without knowing the velocity.

    In the range-frequency domain a target at r(t) = r0 - v t contributes the phase -4 pi (fc + f) r(t) / c, which couples
    the range frequency f with slow time t. Resampling slow time per frequency as t = tau * fc / (fc + f) turns the
    velocity-dependent phase into -4 pi fc v tau / c: the coupling disappears, and a Doppler FFT over tau then
    integrates the target coherently (at its range in the middle of the CPI, because the scaling is about the CPI centre).

    The resampling uses local Lagrange interpolation. A fast-rotating slow-time signal (a high Doppler) would be interpolated badly, so
    the data are first demodulated by a coarse Doppler (``doppler_hint`` in cycles per pulse; None estimates it from the data,
    0.0 disables it) and the phase is restored afterwards. Valid for velocities inside the unambiguous interval; otherwise a
    Doppler ambiguity number must be searched as well (``rft_map`` handles any velocity directly).

    Parameters
    ----------
    compressed : array
        Range-compressed data (n_pulses, n_range).
    cfg : PulseDopplerConfig
        The CPI settings (carrier and sample rate).
    order : int
        Lagrange interpolation order.
    chunk : int
        Range frequencies processed per block (limits memory).
    doppler_hint : float, optional
        Coarse Doppler to demodulate (cycles per pulse).
    """
    c = np.asarray(compressed)
    m, n = c.shape
    # Coarse Doppler: estimated from the data, or the caller's.
    nu0 = estimate_doppler_hint(c) if doppler_hint is None else float(doppler_hint)
    # Range FFT of every pulse, demodulated in slow time by the coarse Doppler.
    spec = np.fft.fft(c, axis=1) * np.exp(-1j * 2 * np.pi * nu0 * np.arange(m))[:, None]
    # Range frequency of each bin (Hz).
    f_hz = np.fft.fftfreq(n) * cfg.fs_hz
    scale = cfg.fc_hz / (cfg.fc_hz + f_hz)  # slow-time scale per range frequency
    # The scaling is about the middle of the CPI, so the centre pulse stays in place.
    centre = (m - 1) / 2.0
    out = np.empty_like(spec)
    rows = np.arange(m)[:, None]
    for start in range(0, n, chunk):
        # One block of range frequencies.
        sl = slice(start, min(start + chunk, n))
        # Original slow-time position that feeds each new pulse index, per frequency.
        pos = centre + (rows - centre) * scale[None, sl]
        # Next line: interpolate at those positions, then restore the coarse Doppler at the same positions.
        out[:, sl] = _lagrange_columns(spec[:, sl], pos, order) * np.exp(1j * 2 * np.pi * nu0 * pos)
    # Back to range cells.
    return np.fft.ifft(out, axis=1)


def motion_search_steps(cfg: PulseDopplerConfig):
    """Grid steps (velocity m/s, acceleration m/s^2) that keep the residual motion phase below pi/2 at the end of the CPI.

    A velocity error dv leaves a phase 4 pi dv T / lambda, an acceleration error da leaves 2 pi da T^2 / lambda, so
    dv = lambda / (8 T) and da = lambda / (4 T^2).

    Parameters
    ----------
    cfg : PulseDopplerConfig
        The CPI settings.
    """
    # CPI length T (s) and wavelength (m).
    t = cfg.n_pulses / cfg.prf_hz
    lam = wavelength(cfg.fc_hz)
    # Steps for which the residual phase at the end of the CPI is pi/2.
    return lam / (8.0 * t), lam / (4.0 * t**2)


def autofocus(compressed, cfg: PulseDopplerConfig, velocities, accelerations=(0.0,), half_window_cells: int = 40):
    """Parametric autofocus: the (velocity, acceleration) pair that maximizes the motion-compensated coherent peak.

    Stage 1 finds the strongest return over the (coarse) velocity grid with zero acceleration, a full-range RFT. Stage 2 searches
    the acceleration grid and a velocity grid of spacing ``motion_search_steps`` around the stage 1 estimate, at that range
    cell. The coarse grid must be fine enough for the stage 1 peak to be detectable (a few times ``motion_search_steps``
    at most). Returns (velocity, acceleration, range_cell, peak_amplitude).

    Parameters
    ----------
    compressed : array
        Range-compressed data.
    cfg : PulseDopplerConfig
        The CPI settings.
    velocities : array
        Coarse velocity grid (m/s).
    accelerations : array
        Acceleration grid (m/s^2).
    half_window_cells : int
        Range cells kept on each side of the stage 1 peak for stage 2.
    """
    c = np.asarray(compressed)
    vel = np.asarray(velocities, dtype=float)
    # Stage 1: a full-range RFT map over the coarse velocities; its strongest cell.
    stage1 = np.abs(rft_map(c, cfg, vel))
    iv, ik = np.unravel_index(np.argmax(stage1), stage1.shape)
    # A range window around that cell, for a cheaper stage 2.
    lo = max(ik - half_window_cells, 0)
    hi = min(ik + half_window_cells + 1, c.shape[1])
    window = c[:, lo:hi]
    # Fine velocity step from the CPI.
    dv, _ = motion_search_steps(cfg)
    # Coarse step: the smallest spacing of the coarse grid (1 m/s for a single velocity).
    coarse = float(np.min(np.diff(np.sort(vel)))) if len(vel) > 1 else 1.0
    # Fine points needed on each side to cover one coarse step.
    n_side = int(np.ceil(coarse / dv))
    if n_side > 200:
        raise ValueError(f"the coarse velocity step ({coarse:g} m/s) is more than 200 times the CPI-limited search step ({dv:g} m/s): use a finer coarse grid")
    # Fine velocity grid around the stage 1 estimate.
    fine_v = vel[iv] + dv * np.arange(-n_side, n_side + 1)
    # Best so far: (peak, velocity, acceleration, range cell).
    best = (-1.0, vel[iv], 0.0, ik)
    for a in np.asarray(accelerations, dtype=float):
        for v in fine_v:
            # Peak of the compensated, integrated window.
            peak = np.abs(coherent_sum(velocity_compensate(window, cfg, v, a))).max()
            if peak > best[0]:
                best = (peak, float(v), float(a), int(ik))
    return best[1], best[2], best[3], best[0]

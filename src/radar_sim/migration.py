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
    range_m: float  # range at pulse 0
    velocity_mps: float  # radial velocity, positive = approaching
    acceleration_mps2: float = 0.0  # radial acceleration, positive = towards the radar
    amplitude: float = 1.0


def range_walk_cells(velocity_mps: float, cpi_s: float, fs_hz: float, acceleration_mps2: float = 0.0) -> float:
    """Total range migration over the CPI in range cells of size c / (2 fs): |v T + a T^2 / 2| / cell."""
    return abs(velocity_mps * cpi_s + 0.5 * acceleration_mps2 * cpi_s**2) / (C / (2.0 * fs_hz))


def target_range(target: MovingTarget, t_s) -> np.ndarray:
    """Range at the given times: r0 - v t - a t^2 / 2."""
    t = np.asarray(t_s, dtype=float)
    return target.range_m - target.velocity_mps * t - 0.5 * target.acceleration_mps2 * t**2


def simulate_moving_targets(cfg: PulseDopplerConfig, tx, targets, noise_sigma: float = 0.0, rng=None) -> np.ndarray:
    """Fast-time x slow-time echoes of targets whose range changes pulse by pulse (fractional delays, exact carrier phase).

    Each pulse gets the transmitted waveform delayed by 2 r(t_p) / c through a linear phase in the frequency domain,
    multiplied by exp(-j 4 pi r(t_p) / lambda), so Doppler and range migration both follow from the motion itself.
    Requires the echoes to stay inside the recorded window (cfg.n_fast samples) with margin for the pulse length.
    """
    tx = np.asarray(tx)
    n_fast = cfg.n_fast
    spectrum = np.fft.fft(np.concatenate([tx, np.zeros(n_fast - tx.size, dtype=complex)]))
    freq = np.fft.fftfreq(n_fast)  # cycles per sample
    t_pulse = np.arange(cfg.n_pulses) / cfg.prf_hz
    lam = wavelength(cfg.fc_hz)
    data = np.zeros((cfg.n_pulses, n_fast), dtype=complex)
    for tg in targets:
        r_p = target_range(tg, t_pulse)
        delay_samples = 2.0 * r_p * cfg.fs_hz / C
        if delay_samples.min() < 0 or delay_samples.max() + tx.size >= n_fast:
            raise ValueError("a target leaves the recorded range window during the CPI; enlarge n_fast")
        shifted = np.fft.ifft(spectrum[None, :] * np.exp(-1j * 2 * np.pi * freq[None, :] * delay_samples[:, None]), axis=1)
        data += tg.amplitude * np.exp(-1j * 4 * np.pi * r_p / lam)[:, None] * shifted
    if noise_sigma > 0:
        rng = rng if rng is not None else np.random.default_rng(0)
        data = data + noise_sigma * (rng.normal(size=data.shape) + 1j * rng.normal(size=data.shape))
    return data


def range_compress(data, tx) -> np.ndarray:
    """Matched-filter every pulse (index k of the output is a delay of k samples)."""
    return pulse_compress(np.asarray(data), tx)


def align_ranges(compressed, shift_cells) -> np.ndarray:
    """out[p, k] = compressed[p, k + shift_cells[p]] with fractional shifts through the frequency domain (circular in range)."""
    c = np.asarray(compressed)
    shift = np.broadcast_to(np.asarray(shift_cells, dtype=float), (c.shape[0],))
    freq = np.fft.fftfreq(c.shape[1])
    return np.fft.ifft(np.fft.fft(c, axis=1) * np.exp(1j * 2 * np.pi * freq[None, :] * shift[:, None]), axis=1)


def motion_offsets_m(cfg: PulseDopplerConfig, velocity_mps: float, acceleration_mps2: float = 0.0) -> np.ndarray:
    """Range *decrease* of a target with the given motion at each pulse: v t + a t^2 / 2."""
    t = np.arange(cfg.n_pulses) / cfg.prf_hz
    return velocity_mps * t + 0.5 * acceleration_mps2 * t**2


def velocity_compensate(compressed, cfg: PulseDopplerConfig, velocity_mps: float, acceleration_mps2: float = 0.0, align: bool = True, remove_phase: bool = True) -> np.ndarray:
    """Undo a hypothesized motion law: shift every pulse's range profile back to pulse 0 and remove the carrier phase of the motion.

    align=False applies only the phase correction (the "Doppler-based compensation" of the original text); it does not
    fix range-cell migration. After full compensation a target that really moves this way is a constant
    (coherent) return across pulses at its pulse-0 range cell.
    """
    delta = motion_offsets_m(cfg, velocity_mps, acceleration_mps2)  # metres the target has closed by pulse p
    out = np.asarray(compressed)
    if align:
        out = align_ranges(out, -delta * 2.0 * cfg.fs_hz / C)
    if remove_phase:
        out = out * np.exp(-1j * 4 * np.pi * delta / wavelength(cfg.fc_hz))[:, None]
    return out


def coherent_sum(aligned, window: str | None = None) -> np.ndarray:
    """Sum over pulses (optionally windowed): the coherent integration of motion-compensated data, shape (n_range,)."""
    from scipy import signal

    a = np.asarray(aligned)
    w = np.ones(a.shape[0]) if window is None else signal.get_window(window, a.shape[0])
    return (a * w[:, None]).sum(axis=0)


def rft_map(compressed, cfg: PulseDopplerConfig, velocities, acceleration_mps2: float = 0.0, window: str | None = None) -> np.ndarray:
    """Radon-Fourier style map, shape (n_velocities, n_range): the coherent sum of the data compensated for each trial velocity.

    Unlike a Doppler FFT, the trial velocities are not limited to the PRF-unambiguous interval, and every cell is
    integrated along its own migration line.
    """
    return np.stack([coherent_sum(velocity_compensate(compressed, cfg, v, acceleration_mps2), window) for v in np.asarray(velocities, dtype=float)])


def _lagrange_columns(f, pos, order: int = 6):
    """Evaluate f[:, k] at fractional row positions pos[:, k] with local Lagrange interpolation (edge samples are clamped)."""
    m, k = f.shape
    half = order // 2
    base = np.floor(pos).astype(int) - (half - 1)
    nodes = base[..., None] + np.arange(order)  # (m, k, order) node indices
    weights = np.ones(nodes.shape)
    for j in range(order):
        for i in range(order):
            if i != j:
                weights[..., j] *= (pos - nodes[..., i]) / (nodes[..., j] - nodes[..., i])
    idx = np.clip(nodes, 0, m - 1)
    cols = np.arange(k)[None, :, None]
    return np.sum(f[idx, cols] * weights, axis=-1)


def estimate_doppler_hint(compressed) -> float:
    """Coarse normalized Doppler (cycles per pulse, in (-0.5, 0.5]) of the strongest slow-time frequency summed over all range cells."""
    c = np.asarray(compressed)
    m = c.shape[0]
    n_fft = 8 * m
    energy = (np.abs(np.fft.fft(c, n=n_fft, axis=0)) ** 2).sum(axis=1)
    freq = np.fft.fftfreq(n_fft)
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
    """
    c = np.asarray(compressed)
    m, n = c.shape
    nu0 = estimate_doppler_hint(c) if doppler_hint is None else float(doppler_hint)
    spec = np.fft.fft(c, axis=1) * np.exp(-1j * 2 * np.pi * nu0 * np.arange(m))[:, None]
    f_hz = np.fft.fftfreq(n) * cfg.fs_hz
    scale = cfg.fc_hz / (cfg.fc_hz + f_hz)  # slow-time scale per range frequency
    centre = (m - 1) / 2.0
    out = np.empty_like(spec)
    rows = np.arange(m)[:, None]
    for start in range(0, n, chunk):
        sl = slice(start, min(start + chunk, n))
        pos = centre + (rows - centre) * scale[None, sl]
        out[:, sl] = _lagrange_columns(spec[:, sl], pos, order) * np.exp(1j * 2 * np.pi * nu0 * pos)
    return np.fft.ifft(out, axis=1)


def motion_search_steps(cfg: PulseDopplerConfig):
    """Grid steps (velocity m/s, acceleration m/s^2) that keep the residual motion phase below pi/2 at the end of the CPI.

    A velocity error dv leaves a phase 4 pi dv T / lambda, an acceleration error da leaves 2 pi da T^2 / lambda, so
    dv = lambda / (8 T) and da = lambda / (4 T^2).
    """
    t = cfg.n_pulses / cfg.prf_hz
    lam = wavelength(cfg.fc_hz)
    return lam / (8.0 * t), lam / (4.0 * t**2)


def autofocus(compressed, cfg: PulseDopplerConfig, velocities, accelerations=(0.0,), half_window_cells: int = 40):
    """Parametric autofocus: the (velocity, acceleration) pair that maximizes the motion-compensated coherent peak.

    Stage 1 finds the strongest return over the (coarse) velocity grid with zero acceleration, a full-range RFT. Stage 2 searches
    the acceleration grid and a velocity grid of spacing ``motion_search_steps`` around the stage 1 estimate, at that range
    cell. The coarse grid must be fine enough for the stage 1 peak to be detectable (a few times ``motion_search_steps``
    at most). Returns (velocity, acceleration, range_cell, peak_amplitude).
    """
    c = np.asarray(compressed)
    vel = np.asarray(velocities, dtype=float)
    stage1 = np.abs(rft_map(c, cfg, vel))
    iv, ik = np.unravel_index(np.argmax(stage1), stage1.shape)
    lo = max(ik - half_window_cells, 0)
    hi = min(ik + half_window_cells + 1, c.shape[1])
    window = c[:, lo:hi]
    dv, _ = motion_search_steps(cfg)
    coarse = float(np.min(np.diff(np.sort(vel)))) if len(vel) > 1 else 1.0
    n_side = int(np.ceil(coarse / dv))
    if n_side > 200:
        raise ValueError(f"the coarse velocity step ({coarse:g} m/s) is more than 200 times the CPI-limited search step ({dv:g} m/s): use a finer coarse grid")
    fine_v = vel[iv] + dv * np.arange(-n_side, n_side + 1)
    best = (-1.0, vel[iv], 0.0, ik)
    for a in np.asarray(accelerations, dtype=float):
        for v in fine_v:
            peak = np.abs(coherent_sum(velocity_compensate(window, cfg, v, a))).max()
            if peak > best[0]:
                best = (peak, float(v), float(a), int(ik))
    return best[1], best[2], best[3], best[0]

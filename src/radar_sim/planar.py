"""Uniform rectangular (planar) arrays: steering, weights, patterns and two-dimensional DOA.

Coordinates ("azimuth over elevation"): the array lies in the x-y plane with its normal along z. A direction
(az, el) has direction cosines

    u = sin(az) cos(el)   (along the x axis of the array),      v = sin(el)   (along the y axis).

Element (ix, iy) sits at (ix dx, iy dy) with spacings in wavelengths, and the steering vector is

    a[ix, iy] = exp(+j 2 pi (dx ix u + dy iy v)),    flattened ix-major (index = ix * ny + iy).

Weights w respond with w^H a; delay-and-sum weights a(az0, el0) / (nx ny) peak at +(az0, el0). The same sign
convention as the linear array in ``radar_sim.array`` is used, so a one-row planar array reduces to a ULA.
Grating lobes appear in (u, v) space at multiples of 1 / dx and 1 / dy from the main lobe.
"""

from __future__ import annotations

import numpy as np
from scipy import signal


def direction_cosines(az_deg, el_deg):
    """(u, v) = (sin az cos el, sin el)."""
    az, el = np.radians(np.asarray(az_deg, dtype=float)), np.radians(np.asarray(el_deg, dtype=float))
    return np.sin(az) * np.cos(el), np.sin(el)


def azel_from_direction_cosines(u, v):
    """Inverse of direction_cosines for u^2 + v^2 <= 1 (visible region); returns (az_deg, el_deg)."""
    u, v = np.asarray(u, dtype=float), np.asarray(v, dtype=float)
    if np.any(u**2 + v**2 > 1.0 + 1e-12):
        raise ValueError("(u, v) outside the visible region u^2 + v^2 <= 1")
    el = np.arcsin(np.clip(v, -1.0, 1.0))
    c = np.cos(el)
    az = np.arcsin(np.clip(np.divide(u, c, out=np.zeros_like(c), where=c > 1e-12), -1.0, 1.0))
    return np.degrees(az), np.degrees(el)


def _axis_factors(n, spacing, cos_value):
    return np.exp(1j * 2 * np.pi * spacing * np.arange(n)[:, None] * np.atleast_1d(cos_value)[None, :])


def planar_steering_matrix(nx: int, ny: int, dx: float, dy: float, az_deg, el_deg) -> np.ndarray:
    """Steering vectors as columns, shape (nx * ny, m) for m directions (ix-major element order)."""
    u, v = direction_cosines(np.atleast_1d(az_deg), np.atleast_1d(el_deg))
    ax, ay = _axis_factors(nx, dx, u), _axis_factors(ny, dy, v)
    return (ax[:, None, :] * ay[None, :, :]).reshape(nx * ny, -1)


def planar_steering_vector(nx: int, ny: int, dx: float, dy: float, az_deg: float, el_deg: float) -> np.ndarray:
    return planar_steering_matrix(nx, ny, dx, dy, az_deg, el_deg)[:, 0]


def planar_weights(nx: int, ny: int, dx: float, dy: float, az0_deg: float, el0_deg: float, window=None) -> np.ndarray:
    """Delay-and-sum weights a(az0, el0) / (nx ny), optionally tapered separably.

    window: None, a window name used along both axes, or a pair (name_x, name_y); "taylor" gives a 4-term, -35 dB Taylor taper.
    """
    w = planar_steering_vector(nx, ny, dx, dy, az0_deg, el0_deg) / (nx * ny)
    if window is not None:
        names = (window, window) if isinstance(window, str) else window
        taper = []
        for name, n in zip(names, (nx, ny)):
            taper.append(np.ones(n) if name is None else (signal.windows.taylor(n, nbar=4, sll=35) if name == "taylor" else signal.get_window(name, n)))
        w = w * np.outer(taper[0], taper[1]).ravel()
    return w


def planar_response(weights, nx: int, ny: int, dx: float, dy: float, az_deg, el_deg) -> np.ndarray:
    """Complex response w^H a(az, el) at the given directions (arrays of equal shape), evaluated through the separable structure."""
    az, el = np.broadcast_arrays(np.asarray(az_deg, dtype=float), np.asarray(el_deg, dtype=float))
    u, v = direction_cosines(az.ravel(), el.ravel())
    w = np.asarray(weights).reshape(nx, ny)
    ax, ay = _axis_factors(nx, dx, u), _axis_factors(ny, dy, v)
    resp = np.einsum("ij,im,jm->m", np.conj(w), ax, ay)
    return resp.reshape(az.shape)


def planar_pattern_db(weights, nx: int, ny: int, dx: float, dy: float, az_deg, el_deg) -> np.ndarray:
    """Power pattern in dB, normalized to its maximum over the evaluated directions."""
    p = np.abs(planar_response(weights, nx, ny, dx, dy, az_deg, el_deg)) ** 2
    return 10 * np.log10(np.maximum(p / p.max(), 1e-30))


def planar_array_factor(nx: int, ny: int, d: float, az0_deg: float, el0_deg: float, az_deg, el_deg) -> np.ndarray:
    """Normalized magnitude |AF| of a uniformly weighted planar array with equal spacing d (wavelengths) steered to (az0, el0).

    The interface of the original notebook's function (its second, working definition), implemented with
    ``planar_response``; the maximum over the grid is 1.
    """
    af = np.abs(planar_response(planar_weights(nx, ny, d, d, az0_deg, el0_deg), nx, ny, d, d, az_deg, el_deg))
    return af / af.max()


def array_gain_db(weights) -> float:
    """Gain against white noise in the look direction, |sum w|^2 / sum |w|^2, in dB (N for uniform weights of N elements) when steered with unit-modulus phases removed.

    Evaluated for the weights as given: use it on the *phase-aligned* amplitude taper (np.abs(weights)) to compare tapers.
    """
    w = np.abs(np.asarray(weights))
    return float(10 * np.log10(w.sum() ** 2 / np.sum(w**2)))


def simulate_planar_snapshots(nx: int, ny: int, dx: float, dy: float, az_deg, el_deg, source_power, noise_power: float, n_snapshots: int, rng=None) -> np.ndarray:
    """Snapshots (nx * ny, n_snapshots) of independent complex Gaussian sources plus white noise."""
    rng = rng if rng is not None else np.random.default_rng(0)
    az, el = np.atleast_1d(az_deg), np.atleast_1d(el_deg)
    a = planar_steering_matrix(nx, ny, dx, dy, az, el)
    p = np.broadcast_to(np.asarray(source_power, dtype=float), az.shape)
    s = np.sqrt(p)[:, None] * (rng.normal(size=(az.size, n_snapshots)) + 1j * rng.normal(size=(az.size, n_snapshots))) / np.sqrt(2)
    n = np.sqrt(noise_power / 2) * (rng.normal(size=(nx * ny, n_snapshots)) + 1j * rng.normal(size=(nx * ny, n_snapshots)))
    return a @ s + n


def planar_music_spectrum(r, nx: int, ny: int, dx: float, dy: float, az_grid_deg, el_grid_deg, n_sources: int) -> np.ndarray:
    """Two-dimensional MUSIC pseudo-spectrum, shape (len(el_grid), len(az_grid))."""
    n = r.shape[0]
    if not 1 <= n_sources < n:
        raise ValueError("n_sources must be between 1 and nx * ny - 1")
    _, vecs = np.linalg.eigh(r)
    noise = vecs[:, : n - n_sources]
    az, el = np.meshgrid(np.asarray(az_grid_deg, dtype=float), np.asarray(el_grid_deg, dtype=float))
    a = planar_steering_matrix(nx, ny, dx, dy, az.ravel(), el.ravel())
    proj = noise.conj().T @ a
    return (1.0 / np.maximum(np.sum(np.abs(proj) ** 2, axis=0), 1e-18)).reshape(az.shape)


def pick_peaks_2d(spectrum, az_grid_deg, el_grid_deg, n_peaks: int, exclude=(2, 2)):
    """(az, el) of the n strongest peaks of a 2-D spectrum, suppressing a +/- exclude neighbourhood (in grid cells) around each."""
    work = np.array(spectrum, dtype=float)
    out = []
    for _ in range(n_peaks):
        i, j = np.unravel_index(np.argmax(work), work.shape)
        out.append((float(np.asarray(az_grid_deg)[j]), float(np.asarray(el_grid_deg)[i])))
        work[max(i - exclude[0], 0) : i + exclude[0] + 1, max(j - exclude[1], 0) : j + exclude[1] + 1] = -np.inf
    return out

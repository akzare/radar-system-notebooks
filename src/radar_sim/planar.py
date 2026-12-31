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
    """(u, v) = (sin az cos el, sin el).

    Parameters
    ----------
    az_deg, el_deg : float or array
        Azimuth and elevation (degrees).
    """
    # Angles in radians.
    az, el = np.radians(np.asarray(az_deg, dtype=float)), np.radians(np.asarray(el_deg, dtype=float))
    # u along the array's x axis, v along its y axis.
    return np.sin(az) * np.cos(el), np.sin(el)


def azel_from_direction_cosines(u, v):
    """Inverse of direction_cosines for u^2 + v^2 <= 1 (visible region); returns (az_deg, el_deg).

    Parameters
    ----------
    u, v : float or array
        Direction cosines inside the unit circle.

    Returns
    -------
    (az_deg, el_deg), with the azimuth in the front half-space (-90 to +90 degrees).
    """
    # Direction cosines as float arrays.
    u, v = np.asarray(u, dtype=float), np.asarray(v, dtype=float)
    # Outside the unit circle no real direction exists (an invisible region).
    if np.any(u**2 + v**2 > 1.0 + 1e-12):
        raise ValueError("(u, v) outside the visible region u^2 + v^2 <= 1")
    # v = sin(el); clipping guards against rounding just past +/-1.
    el = np.arcsin(np.clip(v, -1.0, 1.0))
    # cos(el), needed to undo the u = sin(az) cos(el) scaling.
    c = np.cos(el)
    # sin(az) = u / cos(el); at the zenith (cos(el) = 0) the azimuth is undefined and set to 0.
    az = np.arcsin(np.clip(np.divide(u, c, out=np.zeros_like(c), where=c > 1e-12), -1.0, 1.0))
    return np.degrees(az), np.degrees(el)


def _axis_factors(n, spacing, cos_value):
    """Phase factors exp(j 2 pi spacing i cos_value) of one axis, shape (n, m) for m direction cosines.

    spacing is in wavelengths; cos_value is u (x axis) or v (y axis).
    """
    # One row per element index i, one column per direction cosine.
    return np.exp(1j * 2 * np.pi * spacing * np.arange(n)[:, None] * np.atleast_1d(cos_value)[None, :])


def planar_steering_matrix(nx: int, ny: int, dx: float, dy: float, az_deg, el_deg) -> np.ndarray:
    """Steering vectors as columns, shape (nx * ny, m) for m directions (ix-major element order).

    Parameters
    ----------
    nx, ny : int
        Elements along x and y.
    dx, dy : float
        Spacings along x and y, in wavelengths.
    az_deg, el_deg : float or array
        Directions (degrees), equal lengths.
    """
    # Direction cosines of every direction.
    u, v = direction_cosines(np.atleast_1d(az_deg), np.atleast_1d(el_deg))
    # The steering vector separates into an x factor and a y factor.
    ax, ay = _axis_factors(nx, dx, u), _axis_factors(ny, dy, v)
    # Outer product per direction, flattened with ix as the slow index.
    return (ax[:, None, :] * ay[None, :, :]).reshape(nx * ny, -1)


def planar_steering_vector(nx: int, ny: int, dx: float, dy: float, az_deg: float, el_deg: float) -> np.ndarray:
    """Steering vector (nx * ny,) of one direction (degrees); spacings dx, dy in wavelengths."""
    # The single column of the steering matrix.
    return planar_steering_matrix(nx, ny, dx, dy, az_deg, el_deg)[:, 0]


def planar_weights(nx: int, ny: int, dx: float, dy: float, az0_deg: float, el0_deg: float, window=None) -> np.ndarray:
    """Delay-and-sum weights a(az0, el0) / (nx ny), optionally tapered separably.

    window: None, a window name used along both axes, or a pair (name_x, name_y); "taylor" gives a 4-term, -35 dB Taylor taper.

    Parameters
    ----------
    nx, ny : int
        Elements along x and y.
    dx, dy : float
        Spacings, in wavelengths.
    az0_deg, el0_deg : float
        Look direction (degrees).
    window : None, str or (str or None, str or None)
        Amplitude taper per axis.
    """
    # Phase-aligned weights for the look direction, normalized so that the response there is 1.
    w = planar_steering_vector(nx, ny, dx, dy, az0_deg, el0_deg) / (nx * ny)
    if window is not None:
        # One name for both axes, or one name per axis.
        names = (window, window) if isinstance(window, str) else window
        taper = []
        for name, n in zip(names, (nx, ny)):
            # No taper (ones), a Taylor taper, or any window scipy knows by name.
            taper.append(np.ones(n) if name is None else (signal.windows.taylor(n, nbar=4, sll=35) if name == "taylor" else signal.get_window(name, n)))
        # Separable taper: the outer product of the two axis tapers, flattened ix-major.
        w = w * np.outer(taper[0], taper[1]).ravel()
    return w


def planar_response(weights, nx: int, ny: int, dx: float, dy: float, az_deg, el_deg) -> np.ndarray:
    """Complex response w^H a(az, el) at the given directions (arrays of equal shape), evaluated through the separable structure.

    Parameters
    ----------
    weights : array
        Weights (nx * ny,), ix-major.
    nx, ny, dx, dy :
        Array size and spacings (wavelengths).
    az_deg, el_deg : array
        Directions (degrees), broadcast to a common shape.

    Returns
    -------
    The response, with the shape of the direction arrays.
    """
    # Bring the direction arrays to one shape.
    az, el = np.broadcast_arrays(np.asarray(az_deg, dtype=float), np.asarray(el_deg, dtype=float))
    # Direction cosines of every direction.
    u, v = direction_cosines(az.ravel(), el.ravel())
    # Weights as an nx x ny grid.
    w = np.asarray(weights).reshape(nx, ny)
    # Axis phase factors.
    ax, ay = _axis_factors(nx, dx, u), _axis_factors(ny, dy, v)
    # sum_ij conj(w_ij) ax_i ay_j for each direction, without forming the full steering matrix.
    resp = np.einsum("ij,im,jm->m", np.conj(w), ax, ay)
    return resp.reshape(az.shape)


def planar_pattern_db(weights, nx: int, ny: int, dx: float, dy: float, az_deg, el_deg) -> np.ndarray:
    """Power pattern in dB, normalized to its maximum over the evaluated directions.

    Parameters as in planar_response.
    """
    # Power response.
    p = np.abs(planar_response(weights, nx, ny, dx, dy, az_deg, el_deg)) ** 2
    # Normalize to the maximum and convert to dB; the floor keeps exact nulls finite.
    return 10 * np.log10(np.maximum(p / p.max(), 1e-30))


def planar_array_factor(nx: int, ny: int, d: float, az0_deg: float, el0_deg: float, az_deg, el_deg) -> np.ndarray:
    """Normalized magnitude |AF| of a uniformly weighted planar array with equal spacing d (wavelengths) steered to (az0, el0).

    The interface of the original notebook's function (its second, working definition), implemented with
    ``planar_response``; the maximum over the grid is 1.
    """
    # Magnitude of the response of uniform delay-and-sum weights.
    af = np.abs(planar_response(planar_weights(nx, ny, d, d, az0_deg, el0_deg), nx, ny, d, d, az_deg, el_deg))
    # Normalized to the largest value on the evaluated grid.
    return af / af.max()


def array_gain_db(weights) -> float:
    """Array gain against white noise in the look direction, |sum |w||^2 / sum |w|^2, in dB.

    The magnitudes of the weights are used, so the result is the gain of the amplitude taper with its phases
    aligned to the look direction: N (in dB) for uniform weights on N elements, less for a taper.

    Parameters
    ----------
    weights : array
        Complex or real weights; only their magnitudes matter.
    """
    # Amplitude taper only: the steering phases are assumed aligned.
    w = np.abs(np.asarray(weights))
    # Coherent signal gain over incoherent noise gain.
    return float(10 * np.log10(w.sum() ** 2 / np.sum(w**2)))


def simulate_planar_snapshots(nx: int, ny: int, dx: float, dy: float, az_deg, el_deg, source_power, noise_power: float, n_snapshots: int, rng=None) -> np.ndarray:
    """Snapshots (nx * ny, n_snapshots) of independent complex Gaussian sources plus white noise.

    Parameters
    ----------
    nx, ny, dx, dy :
        Array size and spacings (wavelengths).
    az_deg, el_deg : float or array
        Source directions (degrees).
    source_power : float or array
        Power of each source (linear).
    noise_power : float
        Noise power per element (linear).
    n_snapshots : int
        Number of snapshots.
    rng : numpy.random.Generator, optional
        Generator; a fixed seed (0) when omitted.
    """
    # Generator: the caller's, or a fixed seed.
    rng = rng if rng is not None else np.random.default_rng(0)
    # Source directions as 1-D arrays.
    az, el = np.atleast_1d(az_deg), np.atleast_1d(el_deg)
    # Steering matrix: one column per source.
    a = planar_steering_matrix(nx, ny, dx, dy, az, el)
    # One power per source.
    p = np.broadcast_to(np.asarray(source_power, dtype=float), az.shape)
    # Independent complex Gaussian source signals, scaled to their powers.
    s = np.sqrt(p)[:, None] * (rng.normal(size=(az.size, n_snapshots)) + 1j * rng.normal(size=(az.size, n_snapshots))) / np.sqrt(2)
    # White complex Gaussian noise of power noise_power per element.
    n = np.sqrt(noise_power / 2) * (rng.normal(size=(nx * ny, n_snapshots)) + 1j * rng.normal(size=(nx * ny, n_snapshots)))
    # Snapshots X = A S + N.
    return a @ s + n


def planar_music_spectrum(r, nx: int, ny: int, dx: float, dy: float, az_grid_deg, el_grid_deg, n_sources: int) -> np.ndarray:
    """Two-dimensional MUSIC pseudo-spectrum, shape (len(el_grid), len(az_grid)).

    Parameters
    ----------
    r : array
        Covariance (nx * ny square).
    nx, ny, dx, dy :
        Array size and spacings (wavelengths).
    az_grid_deg, el_grid_deg : array
        Search grids (degrees).
    n_sources : int
        Number of sources.
    """
    # Number of elements.
    n = r.shape[0]
    # The noise subspace needs at least one dimension.
    if not 1 <= n_sources < n:
        raise ValueError("n_sources must be between 1 and nx * ny - 1")
    # Eigenvectors in ascending order of eigenvalue.
    _, vecs = np.linalg.eigh(r)
    # Noise subspace: the eigenvectors of the smallest eigenvalues.
    noise = vecs[:, : n - n_sources]
    # All grid directions (rows: elevation, columns: azimuth).
    az, el = np.meshgrid(np.asarray(az_grid_deg, dtype=float), np.asarray(el_grid_deg, dtype=float))
    # Steering vectors of every grid direction.
    a = planar_steering_matrix(nx, ny, dx, dy, az.ravel(), el.ravel())
    # Projection onto the noise subspace.
    proj = noise.conj().T @ a
    # 1 / ||E_n^H a||^2 on the grid; the floor avoids division by zero.
    return (1.0 / np.maximum(np.sum(np.abs(proj) ** 2, axis=0), 1e-18)).reshape(az.shape)


def pick_peaks_2d(spectrum, az_grid_deg, el_grid_deg, n_peaks: int, exclude=(2, 2)):
    """(az, el) of the n strongest peaks of a 2-D spectrum, suppressing a +/- exclude neighbourhood (in grid cells) around each.

    Parameters
    ----------
    spectrum : 2-D array
        Spectrum on the grid, shape (len(el_grid), len(az_grid)).
    az_grid_deg, el_grid_deg : array
        The grids (degrees).
    n_peaks : int
        Number of peaks.
    exclude : (int, int)
        Cells blanked on each side, as (elevation rows, azimuth columns).
    """
    # A float copy that can be blanked.
    work = np.array(spectrum, dtype=float)
    out = []
    for _ in range(n_peaks):
        # Strongest remaining cell: row i is elevation, column j is azimuth.
        i, j = np.unravel_index(np.argmax(work), work.shape)
        out.append((float(np.asarray(az_grid_deg)[j]), float(np.asarray(el_grid_deg)[i])))
        # Blank its neighbourhood before the next search.
        work[max(i - exclude[0], 0) : i + exclude[0] + 1, max(j - exclude[1], 0) : j + exclude[1] + 1] = -np.inf
    return out

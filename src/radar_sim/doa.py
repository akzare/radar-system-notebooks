"""Direction-of-arrival estimators for Track D: multi-source spectrum peaks and deterministic maximum likelihood.

Both search the whole field of view, -90 to +90 degrees, on a global coarse grid and then refine locally
(plan sections 4.2 and 4.3). Two rules from the audit (docs/RADAR_SIM_AUDIT.md) hold for every estimate:

* B4: a peak on an end of the grid is found. When the steering vectors at -90 and +90 degrees are equal
  (an ideal array with half-wavelength spacing), the two ends are the same direction: they count as one
  grid point, whose neighbourhood spans both ends.
* B5: no estimate leaves [-90, +90] degrees; local grids are clipped to the field of view.

A third rule, from the D2 audit (docs/TRACK_D_D2_AUDIT.md), holds for the spectrum search:

* C1: a refined spectrum peak is a local maximum of its local window, never an open edge of the window on
  the slope of a higher neighbouring peak.

Angles are in degrees. An array model is any object with ``n_elements`` and ``steering(theta_deg)``, such as
``radar_sim.array_model.ArrayModel``.
"""

from __future__ import annotations

import numpy as np


def _check_count(n_sources: int, n_elements: int, maximum: int) -> None:
    """Raise ValueError unless 1 <= n_sources <= maximum and n_sources < n_elements (bool rejected)."""
    if isinstance(n_sources, bool) or not isinstance(n_sources, (int, np.integer)) or not 1 <= n_sources <= min(maximum, n_elements - 1):
        raise ValueError(f"n_sources must be an integer from 1 to {min(maximum, n_elements - 1)}")


def _check_grid(coarse_step_deg: float, fine_halfwidth_deg: float, fine_step_deg: float) -> None:
    """Raise ValueError unless the grid settings are finite, positive and consistent."""
    for name, value in (("coarse_step_deg", coarse_step_deg), ("fine_halfwidth_deg", fine_halfwidth_deg), ("fine_step_deg", fine_step_deg)):
        if isinstance(value, bool) or not np.isfinite(value) or value <= 0:
            raise ValueError(f"{name} must be a finite number > 0")
    # The fine grid must be finer than its own window.
    if fine_step_deg >= fine_halfwidth_deg:
        raise ValueError("fine_step_deg must be smaller than fine_halfwidth_deg")


def coarse_grid(step_deg: float) -> np.ndarray:
    """Global grid from -90 to +90 degrees, both ends included, with a step as close as possible to step_deg.

    Parameters
    ----------
    step_deg : float
        Requested step (degrees).
    """
    # linspace puts both ends exactly on -90 and +90.
    return np.linspace(-90.0, 90.0, int(round(180.0 / step_deg)) + 1)


def ends_coincide(model) -> bool:
    """True when the model's steering vectors at -90 and +90 degrees are equal, so both are one direction.

    Parameters
    ----------
    model : ArrayModel or compatible
        The array model.
    """
    # The two endfire steering vectors.
    a = model.steering(np.array([-90.0, 90.0]))
    # Equal to rounding: an ideal array with half-wavelength spacing gives exp(-j pi k) = exp(+j pi k).
    return bool(np.allclose(a[:, 0], a[:, 1], rtol=0.0, atol=1e-9))


def local_grid(center_deg: float, halfwidth_deg: float, step_deg: float, wrap: bool) -> np.ndarray:
    """Fine grid around center_deg, inside [-90, +90] (B5); with wrap, the part beyond an end continues at the other end (B4).

    Parameters
    ----------
    center_deg : float
        Centre of the window (degrees).
    halfwidth_deg, step_deg : float
        Half-width and step of the window (degrees).
    wrap : bool
        True when -90 and +90 degrees are the same direction.
    """
    # The plain window; it is clipped to the field of view at the end.
    parts = [np.arange(center_deg - halfwidth_deg, center_deg + halfwidth_deg + step_deg / 2, step_deg)]
    if wrap:
        # Overshoot beyond +90 continues just above -90 ...
        over = center_deg + halfwidth_deg - 90.0
        if over > 0:
            parts.append(np.arange(-90.0, -90.0 + over + step_deg / 2, step_deg))
        # ... and overshoot below -90 continues just below +90.
        under = -90.0 - (center_deg - halfwidth_deg)
        if under > 0:
            parts.append(np.arange(90.0 - under, 90.0 + step_deg / 2, step_deg))
    # Points beyond an end move onto it, so every point lies inside the field of view (B5).
    out = np.concatenate(parts)
    return np.clip(out, -90.0, 90.0)


def grid_peaks(values, wrap: bool) -> np.ndarray:
    """Indices of the local maxima of values on a grid from -90 to +90, the ends included (B4), highest first.

    A point is a peak if it is above its left neighbour and not below its right one. Without wrap, a grid end
    has only one neighbour. With wrap, the last point (+90) is the same direction as the first (-90), so it
    is dropped and the grid is treated as a circle.

    Parameters
    ----------
    values : array
        Spectrum or criterion values on the grid.
    wrap : bool
        True when -90 and +90 degrees are the same direction.
    """
    v = np.asarray(values, dtype=float)
    if wrap:
        # One point for the two ends; neighbours around the circle.
        v = v[:-1]
        left, right = np.roll(v, 1), np.roll(v, -1)
    else:
        # The ends see minus infinity outside the grid, so a maximum on an end counts.
        left = np.concatenate([[-np.inf], v[:-1]])
        right = np.concatenate([v[1:], [-np.inf]])
    idx = np.flatnonzero((v > left) & (v >= right))
    # Highest first.
    return idx[np.argsort(v[idx])[::-1]]


def window_peak(center_deg: float, fine, values, wrap: bool) -> float:
    """Refined angle (degrees) of a coarse peak from the values on its local window (audit C1).

    The estimate is the window's largest value, unless that lies on an open edge of the window: an edge
    beyond which the spectrum continues (both edges with wrap; without wrap, every edge except an end of the
    field of view). A largest value there is on the slope of a higher neighbouring peak, not on this peak, so
    the highest local maximum inside the window is taken instead, or the coarse peak if the window holds none.
    Along the window, a point is a local maximum if it is above the point before it and not below the point
    after it, as in grid_peaks.

    Parameters
    ----------
    center_deg : float
        The coarse peak, the centre of the window (degrees).
    fine : array
        The window's angles, as local_grid gives them (degrees).
    values : array
        The spectrum on fine.
    wrap : bool
        True when -90 and +90 degrees are the same direction.
    """
    # The window's angles and spectrum values as float arrays.
    fine = np.asarray(fine, dtype=float)
    v = np.asarray(values, dtype=float)
    # The window's largest value (first occurrence): the estimate unless it is on an open edge.
    j = int(np.argmax(v))
    # Signed distance of each point from the centre along the window (degrees); with wrap it is measured
    # around the joined ends, so the points beyond an end follow on from the other end.
    offset = fine - center_deg
    if wrap:
        offset = (offset + 90.0) % 180.0 - 90.0
    # The points in their order along the window; stable, so the clipped copies of an end keep their order.
    order = np.argsort(offset, kind="stable")
    # An edge is closed only on an end of the field of view without wrap, where nothing lies beyond it.
    low_open = wrap or fine[order[0]] > -90.0
    high_open = wrap or fine[order[-1]] < 90.0
    # Not on an open edge: the largest value is this window's peak, the same estimate as before the fix.
    if not ((low_open and j == order[0]) or (high_open and j == order[-1])):
        return float(fine[j])
    # The largest value is on an open edge: look for local maxima inside the window. Beyond an open edge the
    # spectrum is unknown, so an open edge is never one (plus infinity outside); beyond a closed edge there is
    # nothing (minus infinity outside), as in grid_peaks.
    w = v[order]
    left = np.concatenate([[np.inf if low_open else -np.inf], w[:-1]])
    right = np.concatenate([w[1:], [np.inf if high_open else -np.inf]])
    # Positions along the window that are above the point before and not below the point after.
    peaks = np.flatnonzero((w > left) & (w >= right))
    # None inside the window: keep the coarse peak.
    if peaks.size == 0:
        return float(center_deg)
    # The highest of them (the first along the window if two are equal).
    return float(fine[order[peaks[int(np.argmax(w[peaks]))]]])


def spectrum_doa(spectrum, n_sources: int, model, coarse_step_deg: float = 0.2, fine_halfwidth_deg: float = 0.5, fine_step_deg: float = 0.005) -> np.ndarray:
    """Angles (degrees, sorted) of the n_sources highest peaks of a spatial spectrum, each refined locally.

    The spectrum is evaluated on a global grid from -90 to +90 degrees; its n_sources highest local maxima
    (grid ends included, B4) are refined on a fine grid around each, clipped to the field of view (B5), to
    a local maximum of that window (C1, window_peak). Fewer angles are returned if the spectrum has fewer
    peaks.

    Parameters
    ----------
    spectrum : callable
        Maps an array of angles (degrees) to spectrum values, for example
        ``lambda ang: array.music_spectrum(r, 0.5, ang, 2, model=model)``.
    n_sources : int
        Number of peaks wanted, at least 1.
    model : ArrayModel or compatible
        The array model the spectrum uses; it decides whether -90 and +90 are one direction.
    coarse_step_deg : float
        Step of the global grid (degrees).
    fine_halfwidth_deg, fine_step_deg : float
        Half-width and step of each local grid (degrees).
    """
    if isinstance(n_sources, bool) or not isinstance(n_sources, (int, np.integer)) or n_sources < 1:
        raise ValueError("n_sources must be an integer >= 1")
    _check_grid(coarse_step_deg, fine_halfwidth_deg, fine_step_deg)
    wrap = ends_coincide(model)
    # Global search.
    coarse = coarse_grid(coarse_step_deg)
    peaks = grid_peaks(spectrum(coarse), wrap)[:n_sources]
    out = []
    for i in peaks:
        # Local refinement around each coarse peak, to a local maximum of its window (audit C1).
        fine = local_grid(coarse[i], fine_halfwidth_deg, fine_step_deg, wrap)
        out.append(window_peak(coarse[i], fine, spectrum(fine), wrap))
    return np.sort(np.array(out, dtype=float))


def ml_criterion(r, model, angles_deg) -> float:
    """Deterministic maximum-likelihood criterion tr(P_A R) for the given angles (larger is better).

    P_A = A (A^H A)^-1 A^H projects onto the steering vectors A = [a(theta_1) ... a(theta_K)].

    Parameters
    ----------
    r : array
        Sample covariance (n x n).
    model : ArrayModel or compatible
        The array model.
    angles_deg : array
        The K angles (degrees).
    """
    # Steering matrix, one column per angle.
    a = model.steering(np.atleast_1d(np.asarray(angles_deg, dtype=float)))
    # tr(P_A R) = tr((A^H A)^-1 A^H R A), without forming the projector.
    return float(np.real(np.trace(np.linalg.solve(a.conj().T @ a, a.conj().T @ r @ a))))


def _add_one(r, a_fixed, a_grid) -> np.ndarray:
    """Criterion tr(P_[B a] R) for the fixed columns B and each candidate column a of a_grid, shape (m,).

    Uses P_[B a] = P_B + P_B_perp a a^H P_B_perp / (a^H P_B_perp a), so that
    tr(P_[B a] R) = tr(P_B R) + a^H P_perp R P_perp a / (a^H P_perp a). A candidate that lies in the span
    of B (for example a repeated angle) gets minus infinity.

    Parameters
    ----------
    r : array
        Sample covariance (n x n).
    a_fixed : array
        Fixed steering vectors B, shape (n, k), k >= 0.
    a_grid : array
        Candidate steering vectors, shape (n, m).
    """
    n = r.shape[0]
    if a_fixed.shape[1] == 0:
        # No fixed columns: P_perp = I and tr(P_B R) = 0.
        perp = np.eye(n)
        base = 0.0
    else:
        # Projector onto the fixed columns, and its complement.
        proj = a_fixed @ np.linalg.solve(a_fixed.conj().T @ a_fixed, a_fixed.conj().T)
        perp = np.eye(n) - proj
        base = float(np.real(np.trace(proj @ r)))
    # Candidates projected onto the complement of B.
    b = perp @ a_grid
    # Numerator a^H P_perp R P_perp a and denominator a^H P_perp a, for every candidate.
    num = np.real(np.einsum("im,ij,jm->m", b.conj(), r, b))
    den = np.real(np.einsum("im,im->m", b.conj(), b))
    # A candidate (almost) inside the span of B adds no new direction.
    norm = np.real(np.einsum("im,im->m", a_grid.conj(), a_grid))
    ok = den > 1e-10 * norm
    out = np.full(a_grid.shape[1], -np.inf)
    out[ok] = base + num[ok] / den[ok]
    return out


def _pair_criterion(r, a_grid) -> np.ndarray:
    """tr(P_A R) for every pair (i, j) of grid columns, shape (m, m); minus infinity for i >= j or a singular pair.

    For A = [a_i, a_j] with Gram matrix G = A^H A and Q = A^H R A:
    tr(G^-1 Q) = (g_jj q_ii + g_ii q_jj - 2 Re(g_ij q_ji)) / (g_ii g_jj - |g_ij|^2).

    Parameters
    ----------
    r : array
        Sample covariance (n x n).
    a_grid : array
        Steering vectors of the grid, shape (n, m).
    """
    # Gram and covariance matrices of all grid columns.
    g = a_grid.conj().T @ a_grid
    q = a_grid.conj().T @ r @ a_grid
    gd = np.real(np.diag(g))
    qd = np.real(np.diag(q))
    # Determinant of each 2 x 2 Gram matrix.
    det = gd[:, None] * gd[None, :] - np.abs(g) ** 2
    num = gd[None, :] * qd[:, None] + gd[:, None] * qd[None, :] - 2.0 * np.real(g * q.T)
    out = np.full(g.shape, -np.inf)
    # Only i < j, and only pairs that span two dimensions.
    upper = np.triu(np.ones(g.shape, dtype=bool), 1)
    ok = upper & (det > 1e-10 * gd[:, None] * gd[None, :])
    out[ok] = num[ok] / det[ok]
    return out


def ml_doa(r, model, n_sources: int, coarse_step_deg: float = 0.5, fine_halfwidth_deg: float = 0.5, fine_step_deg: float = 0.005, max_iterations: int = 20) -> np.ndarray:
    """Deterministic maximum-likelihood DOA for 1 to 3 sources (known count): maximize tr(P_A R), angles sorted.

    Search: a global coarse grid from -90 to +90 degrees, both ends included (one point for both when they
    are the same direction). One source: every grid point.
    Two sources: every pair of grid points. Three sources: alternating projection on the grid (each angle
    in turn over the whole grid, the others held) until no angle moves. Then local refinement, one angle at
    a time on a fine grid around it (clipped to the field of view, B5; across the two ends when they are one
    direction, B4), repeated until no angle moves by more than half a fine step.

    Parameters
    ----------
    r : array
        Sample covariance (n x n).
    model : ArrayModel or compatible
        The array model (ideal, true or calibrated).
    n_sources : int
        Number of sources, 1 to 3.
    coarse_step_deg : float
        Step of the global grid (degrees).
    fine_halfwidth_deg, fine_step_deg : float
        Half-width and step of the local grids (degrees).
    max_iterations : int
        Largest number of passes for each alternating stage.
    """
    r = np.asarray(r)
    n = r.shape[0]
    if model.n_elements != n:
        raise ValueError(f"the array model has {model.n_elements} elements, the data {n}")
    _check_count(n_sources, n, 3)
    _check_grid(coarse_step_deg, fine_halfwidth_deg, fine_step_deg)
    if isinstance(max_iterations, bool) or not isinstance(max_iterations, (int, np.integer)) or max_iterations < 1:
        raise ValueError("max_iterations must be an integer >= 1")
    # Whether -90 and +90 degrees are one direction (B4), for the local grids.
    wrap = bool(ends_coincide(model))
    # Steering vectors of the global grid.
    grid = coarse_grid(coarse_step_deg)
    # When the two ends are one direction they are one grid point: keep -90 only (as grid_peaks does).
    if wrap:
        grid = grid[:-1]
    a_grid = model.steering(grid)
    if n_sources == 1:
        # One source: the criterion of each grid point; the global maximum (ends included).
        angles = [grid[int(np.argmax(_add_one(r, a_grid[:, :0], a_grid)))]]
    elif n_sources == 2:
        # Two sources: exhaustive search over all pairs.
        i, j = np.unravel_index(int(np.argmax(_pair_criterion(r, a_grid))), (grid.size, grid.size))
        angles = [grid[i], grid[j]]
    else:
        # Three sources: grow the set one angle at a time, each the best addition to the others.
        angles = []
        for _ in range(3):
            fixed = model.steering(np.array(angles)) if angles else a_grid[:, :0]
            angles.append(grid[int(np.argmax(_add_one(r, fixed, a_grid)))])
        # Then alternating projection over the whole grid until no angle moves.
        for _ in range(max_iterations):
            moved = False
            for k in range(3):
                others = [a for i, a in enumerate(angles) if i != k]
                best = grid[int(np.argmax(_add_one(r, model.steering(np.array(others)), a_grid)))]
                if best != angles[k]:
                    angles[k], moved = best, True
            if not moved:
                break
    # Local refinement, one angle at a time, the others held.
    for _ in range(max_iterations):
        moved = False
        for k in range(n_sources):
            others = [a for i, a in enumerate(angles) if i != k]
            fixed = model.steering(np.array(others)) if others else a_grid[:, :0]
            fine = local_grid(angles[k], fine_halfwidth_deg, fine_step_deg, wrap)
            best = fine[int(np.argmax(_add_one(r, fixed, model.steering(fine))))]
            if abs(best - angles[k]) > fine_step_deg / 2:
                moved = True
            angles[k] = best
        if not moved:
            break
    return np.sort(np.array(angles, dtype=float))

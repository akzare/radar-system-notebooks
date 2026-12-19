"""Uniform linear array (ULA): steering, patterns, beamformers, DOA estimators and the Cramer-Rao bound.

Convention: element k sits at x = k d along the array axis, a plane wave arriving from angle theta
(measured from broadside, positive towards +x) has steering vector

    a(theta)[k] = exp(+j 2 pi (d / lambda) k sin(theta)),

and the response of weights w is w^H a(theta). With w = a(theta0) / N the pattern peaks at +theta0.
(Using the same sign in the weights and in the steering vector instead steers to -theta0.)
"""

from __future__ import annotations

import numpy as np
from scipy import signal


def steering_vector(n: int, spacing_wavelengths: float, theta_deg) -> np.ndarray:
    """Steering vector(s): shape (n,) for a scalar angle, (n, m) for m angles."""
    theta = np.radians(np.atleast_1d(np.asarray(theta_deg, dtype=float)))
    k = np.arange(n)[:, None]
    a = np.exp(1j * 2 * np.pi * spacing_wavelengths * k * np.sin(theta)[None, :])
    return a[:, 0] if np.ndim(theta_deg) == 0 else a


def conventional_weights(n: int, spacing_wavelengths: float, theta0_deg: float, window: str | None = None) -> np.ndarray:
    """Delay-and-sum weights a(theta0) / N, optionally tapered by a window (lower sidelobes, wider beam)."""
    w = steering_vector(n, spacing_wavelengths, theta0_deg) / n
    if window is not None:
        w = w * signal.get_window(window, n)
    return w


def array_response(weights, spacing_wavelengths: float, angles_deg) -> np.ndarray:
    """Complex response w^H a(theta) over a set of angles."""
    w = np.asarray(weights)
    return np.conj(w) @ steering_vector(len(w), spacing_wavelengths, angles_deg)


def pattern_db(weights, spacing_wavelengths: float, angles_deg) -> np.ndarray:
    """Power pattern in dB, normalized to its maximum."""
    p = np.abs(array_response(weights, spacing_wavelengths, angles_deg)) ** 2
    return 10 * np.log10(np.maximum(p / p.max(), 1e-30))


def half_power_beamwidth_deg(angles_deg, pattern_db_values) -> float:
    """Width (deg) of the main lobe at -3 dB, by linear interpolation of the pattern around its peak."""
    angles = np.asarray(angles_deg, dtype=float)
    p = np.asarray(pattern_db_values, dtype=float)
    k = int(np.argmax(p))
    level = p[k] - 3.0103

    def crossing(step):
        i = k
        while 0 <= i + step < p.size and p[i + step] > level:
            i += step
        j = i + step
        if not 0 <= j < p.size:
            return angles[i]
        t = (level - p[i]) / (p[j] - p[i])
        return angles[i] + t * (angles[j] - angles[i])

    return float(abs(crossing(+1) - crossing(-1)))


def sample_covariance(snapshots) -> np.ndarray:
    """R = X X^H / K for snapshots of shape (n_elements, n_snapshots)."""
    x = np.asarray(snapshots)
    return x @ x.conj().T / x.shape[1]


def forward_backward(r) -> np.ndarray:
    """Forward-backward averaged covariance 0.5 (R + J R* J); decorrelates coherent sources only together with spatial smoothing."""
    r = np.asarray(r)
    j = np.eye(r.shape[0])[::-1]
    return 0.5 * (r + j @ r.conj() @ j)


def spatial_smoothing(r, subarray: int) -> np.ndarray:
    """Average of the covariances of all contiguous subarrays of the given size (restores rank for coherent sources)."""
    r = np.asarray(r)
    n = r.shape[0]
    if not 1 <= subarray <= n:
        raise ValueError("subarray must be between 1 and the number of elements")
    count = n - subarray + 1
    return sum(r[i : i + subarray, i : i + subarray] for i in range(count)) / count


def bartlett_spectrum(r, spacing_wavelengths: float, angles_deg) -> np.ndarray:
    """Conventional (Bartlett) spatial spectrum a^H R a / N^2."""
    n = r.shape[0]
    a = steering_vector(n, spacing_wavelengths, angles_deg)
    return np.real(np.einsum("im,ij,jm->m", a.conj(), r, a)) / n**2


def mvdr_spectrum(r, spacing_wavelengths: float, angles_deg, loading: float = 0.0) -> np.ndarray:
    """Capon (MVDR) spatial spectrum 1 / (a^H R^-1 a), with optional diagonal loading (relative to trace / N)."""
    n = r.shape[0]
    rl = r + loading * np.trace(r).real / n * np.eye(n)
    a = steering_vector(n, spacing_wavelengths, angles_deg)
    sol = np.linalg.solve(rl, a)
    return 1.0 / np.real(np.einsum("im,im->m", a.conj(), sol))


def music_spectrum(r, spacing_wavelengths: float, angles_deg, n_sources: int) -> np.ndarray:
    """MUSIC pseudo-spectrum 1 / ||E_n^H a||^2 using the n - n_sources smallest-eigenvalue eigenvectors."""
    n = r.shape[0]
    if not 1 <= n_sources < n:
        raise ValueError("n_sources must be between 1 and n_elements - 1")
    _, vecs = np.linalg.eigh(r)
    noise = vecs[:, : n - n_sources]
    a = steering_vector(n, spacing_wavelengths, angles_deg)
    proj = noise.conj().T @ a
    return 1.0 / np.maximum(np.sum(np.abs(proj) ** 2, axis=0), 1e-18)


def mvdr_weights(r, a, loading: float = 0.0) -> np.ndarray:
    """Minimum-variance distortionless-response weights R^-1 a / (a^H R^-1 a)."""
    n = r.shape[0]
    rl = r + loading * np.trace(r).real / n * np.eye(n)
    sol = np.linalg.solve(rl, a)
    return sol / (a.conj() @ sol)


def pick_peaks(spectrum, angles_deg, n_peaks: int) -> np.ndarray:
    """Angles of the n_peaks highest local maxima, sorted by angle (fewer if there are not enough peaks)."""
    idx, _ = signal.find_peaks(np.asarray(spectrum))
    idx = idx[np.argsort(np.asarray(spectrum)[idx])[::-1][:n_peaks]]
    return np.sort(np.asarray(angles_deg)[idx])


def simulate_snapshots(n: int, spacing_wavelengths: float, angles_deg, source_power, noise_power: float, n_snapshots: int, rng=None, coherent: bool = False) -> np.ndarray:
    """Snapshots (n_elements, n_snapshots): complex Gaussian sources at the given angles plus white noise.

    source_power: per-source power (scalar or array). coherent=True makes every source a scaled copy of the
    first one (fully correlated), which defeats MUSIC / MVDR without smoothing.
    """
    rng = rng if rng is not None else np.random.default_rng(0)
    angles = np.atleast_1d(np.asarray(angles_deg, dtype=float))
    p = np.broadcast_to(np.asarray(source_power, dtype=float), angles.shape)
    a = steering_vector(n, spacing_wavelengths, angles)
    base = (rng.normal(size=(angles.size, n_snapshots)) + 1j * rng.normal(size=(angles.size, n_snapshots))) / np.sqrt(2)
    s = np.sqrt(p)[:, None] * (np.repeat(base[:1], angles.size, axis=0) if coherent else base)
    noise = np.sqrt(noise_power / 2) * (rng.normal(size=(n, n_snapshots)) + 1j * rng.normal(size=(n, n_snapshots)))
    return a @ s + noise


def stochastic_crb(n: int, spacing_wavelengths: float, angles_deg, source_power, noise_power: float, n_snapshots: int) -> np.ndarray:
    """Stochastic (unconditional) Cramer-Rao bound on the DOA estimates, in rad^2 (Stoica and Nehorai, 1989).

    CRB = sigma^2 / (2 K) * { Re[ (D^H P_A^perp D) .* (P A^H R^-1 A P)^T ] }^-1 for K snapshots of
    Gaussian sources with covariance P = diag(source_power); D holds da/dtheta.
    """
    angles = np.atleast_1d(np.asarray(angles_deg, dtype=float))
    th = np.radians(angles)
    p = np.diag(np.broadcast_to(np.asarray(source_power, dtype=float), angles.shape))
    a = steering_vector(n, spacing_wavelengths, angles)
    k = np.arange(n)[:, None]
    d = 1j * 2 * np.pi * spacing_wavelengths * k * np.cos(th)[None, :] * a
    r = a @ p @ a.conj().T + noise_power * np.eye(n)
    proj_perp = np.eye(n) - a @ np.linalg.solve(a.conj().T @ a, a.conj().T)
    h = d.conj().T @ proj_perp @ d
    g = p @ a.conj().T @ np.linalg.solve(r, a) @ p
    fisher = np.real(h * g.T)
    return np.diag(noise_power / (2.0 * n_snapshots) * np.linalg.inv(fisher))


def music_doa_single(r, spacing_wavelengths: float, coarse_step_deg: float = 0.2, fine_halfwidth_deg: float = 0.5, fine_step_deg: float = 0.005) -> float:
    """Single-source MUSIC angle estimate (deg) with a global coarse search followed by a fine local search.

    Searching the whole field of view (-90 .. +90) keeps gross errors (outliers) possible, which is what
    produces MUSIC's threshold effect at low SNR; the fine step removes grid quantization at high SNR.
    """
    coarse = np.arange(-90.0, 90.0 + coarse_step_deg / 2, coarse_step_deg)
    peak = coarse[int(np.argmax(music_spectrum(r, spacing_wavelengths, coarse, 1)))]
    fine = np.arange(peak - fine_halfwidth_deg, peak + fine_halfwidth_deg + fine_step_deg / 2, fine_step_deg)
    return float(fine[int(np.argmax(music_spectrum(r, spacing_wavelengths, fine, 1)))])

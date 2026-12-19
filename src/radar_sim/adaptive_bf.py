"""Adaptive beamformers that learn their weights sample by sample: LMS / NLMS, Frost's constrained LMS and RLS.

Snapshots are the columns of x (shape (n_elements, n_samples)); the beamformer output is y = w^H x.

* ``lms_beamformer``: reference-signal (MMSE) LMS or NLMS. It needs a desired signal d (a known training
  waveform), minimizes E|d - w^H x|^2 and converges to the Wiener solution R^-1 p.
* ``frost_beamformer``: Frost's linearly constrained LMS. It needs no reference: it minimizes the output power
  subject to w^H a = 1 (distortionless towards a), a stochastic version of MVDR; the constraint holds exactly at every step.
* ``rls_beamformer``: recursive least squares with exponential forgetting; its convergence does not depend on
  the eigenvalue spread of the data, unlike LMS.

LMS convergence is governed by the eigenvalues of the input covariance: the mode of eigenvalue lambda_k relaxes
with time constant 1 / (mu lambda_k). A strong jammer (a huge eigenvalue) forces a small step, which then leaves
the weak modes (the signal and the noise) learning extremely slowly (``lms_mode_time_constants``).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class AdaptiveResult:
    weights: np.ndarray  # final weights
    output: np.ndarray  # y[n] = w[n]^H x[n] with the weights in force *before* the update at sample n
    error: np.ndarray  # d[n] - y[n] (zeros where no reference exists, i.e. for the Frost beamformer)
    weight_history: np.ndarray | None  # shape (n_samples, n_elements): weights after each update


def _check(x):
    x = np.asarray(x, dtype=complex)
    if x.ndim != 2:
        raise ValueError("x must be 2-D: (n_elements, n_samples)")
    return x


def lms_beamformer(x, d, mu: float, normalized: bool = True, eps: float = 1e-6, w0=None, track_weights: bool = False) -> AdaptiveResult:
    """Reference-signal LMS (normalized = False) or NLMS (normalized = True) beamformer.

    Update: w <- w + mu e* x for LMS, w <- w + mu e* x / (eps + ||x||^2) for NLMS, with e = d - w^H x.
    NLMS is stable for 0 < mu < 2; LMS for 0 < mu < 2 / tr(R).
    """
    x = _check(x)
    d = np.asarray(d, dtype=complex)
    n_el, n = x.shape
    if d.shape != (n,):
        raise ValueError("d must have one value per snapshot")
    if mu <= 0 or (normalized and mu >= 2.0):
        raise ValueError("mu must be positive, and below 2 for the normalized algorithm")
    w = np.zeros(n_el, dtype=complex) if w0 is None else np.asarray(w0, dtype=complex).copy()
    out = np.empty(n, dtype=complex)
    err = np.empty(n, dtype=complex)
    hist = np.empty((n, n_el), dtype=complex) if track_weights else None
    for k in range(n):
        xk = x[:, k]
        y = np.vdot(w, xk)
        e = d[k] - y
        step = mu * np.conj(e) / (eps + np.vdot(xk, xk).real) if normalized else mu * np.conj(e)
        w = w + step * xk
        out[k], err[k] = y, e
        if track_weights:
            hist[k] = w
    return AdaptiveResult(w, out, err, hist)


def frost_beamformer(x, a, mu: float, normalized: bool = True, eps: float = 1e-6, track_weights: bool = False) -> AdaptiveResult:
    """Frost's constrained LMS: minimize the output power subject to w^H a = 1, with no reference signal.

    Update: w <- P (w - mu y* x) + f, with P = I - a a^H / (a^H a) and f = a / (a^H a); the weights start at f.
    With normalized = True the step is divided by eps + ||x||^2. The constraint holds to machine precision at every step.
    """
    x = _check(x)
    a = np.asarray(a, dtype=complex)
    n_el, n = x.shape
    if a.shape != (n_el,):
        raise ValueError("a must have one entry per element")
    if mu <= 0:
        raise ValueError("mu must be positive")
    aa = np.vdot(a, a).real
    f = a / aa
    proj = np.eye(n_el) - np.outer(a, np.conj(a)) / aa
    w = f.copy()
    out = np.empty(n, dtype=complex)
    hist = np.empty((n, n_el), dtype=complex) if track_weights else None
    for k in range(n):
        xk = x[:, k]
        y = np.vdot(w, xk)
        step = mu * np.conj(y) / (eps + np.vdot(xk, xk).real) if normalized else mu * np.conj(y)
        w = proj @ (w - step * xk) + f
        out[k] = y
        if track_weights:
            hist[k] = w
    return AdaptiveResult(w, out, np.zeros(n, dtype=complex), hist)


def rls_beamformer(x, d, forgetting: float = 0.999, delta: float = 1e-2, track_weights: bool = False) -> AdaptiveResult:
    """Recursive least squares: w minimizes sum_k forgetting^(n-k) |d_k - w^H x_k|^2 (plus a decaying regularizer delta^-1 ... initialization).

    P starts at I / delta; a small delta means a weak prior. forgetting = 1 gives the ordinary growing-window least squares.
    """
    x = _check(x)
    d = np.asarray(d, dtype=complex)
    n_el, n = x.shape
    if d.shape != (n,):
        raise ValueError("d must have one value per snapshot")
    if not 0.0 < forgetting <= 1.0 or delta <= 0:
        raise ValueError("require 0 < forgetting <= 1 and delta > 0")
    w = np.zeros(n_el, dtype=complex)
    p = np.eye(n_el, dtype=complex) / delta
    out = np.empty(n, dtype=complex)
    err = np.empty(n, dtype=complex)
    hist = np.empty((n, n_el), dtype=complex) if track_weights else None
    for k in range(n):
        xk = x[:, k]
        px = p @ xk
        gain = px / (forgetting + np.vdot(xk, px).real)
        y = np.vdot(w, xk)
        e = d[k] - y
        w = w + gain * np.conj(e)
        p = (p - np.outer(gain, np.conj(xk) @ p)) / forgetting
        out[k], err[k] = y, e
        if track_weights:
            hist[k] = w
    return AdaptiveResult(w, out, err, hist)


def wiener_weights(r, p) -> np.ndarray:
    """Wiener solution R^-1 p, with R = E[x x^H] and p = E[x d*]; the limit of LMS / RLS for stationary data."""
    return np.linalg.solve(np.asarray(r), np.asarray(p))


def output_sinr_db(w, a_signal, r_interference_noise, signal_power: float) -> float:
    """Output SINR (dB): signal_power |w^H a|^2 / (w^H R_in w), with R_in the covariance of interference plus noise (no signal)."""
    w = np.asarray(w)
    num = signal_power * np.abs(np.vdot(w, a_signal)) ** 2
    den = np.real(np.vdot(w, np.asarray(r_interference_noise) @ w))
    return float(10 * np.log10(num / den))


def lms_mode_time_constants(r, mu: float) -> np.ndarray:
    """Time constants (samples) 1 / (mu lambda_k) of the weight-error modes of plain LMS with step mu, sorted by eigenvalue (largest eigenvalue first)."""
    lam = np.sort(np.linalg.eigvalsh(np.asarray(r)))[::-1]
    return 1.0 / (mu * np.maximum(lam, 1e-300))


def misadjustment_lms(r, mu: float) -> float:
    """Small-step approximation of the excess-MSE ratio of plain LMS: mu tr(R) / 2."""
    return float(mu * np.real(np.trace(np.asarray(r))) / 2.0)


def simulate_reference_scenario(n_elements: int, spacing_wavelengths: float, angles_deg, powers, noise_power: float, n_snapshots: int, rng=None):
    """Snapshots x (n_elements, n_snapshots) and the first source's waveform d (the training reference).

    Sources are independent unit-variance complex Gaussian waveforms scaled to the given powers; angles_deg[0] is the wanted
    signal and the reference is its (noise-free) waveform at the array's first element.
    """
    from .array import steering_vector

    rng = rng if rng is not None else np.random.default_rng(0)
    angles = np.atleast_1d(angles_deg)
    p = np.broadcast_to(np.asarray(powers, dtype=float), angles.shape)
    a = steering_vector(n_elements, spacing_wavelengths, angles)
    s = np.sqrt(p)[:, None] * (rng.normal(size=(angles.size, n_snapshots)) + 1j * rng.normal(size=(angles.size, n_snapshots))) / np.sqrt(2)
    noise = np.sqrt(noise_power / 2) * (rng.normal(size=(n_elements, n_snapshots)) + 1j * rng.normal(size=(n_elements, n_snapshots)))
    return a @ s + noise, s[0].copy()

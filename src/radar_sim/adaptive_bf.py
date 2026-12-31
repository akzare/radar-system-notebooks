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
    """Outcome of an adaptive beamformer run: final weights, output, error and (optionally) the weight history."""

    weights: np.ndarray  # final weights
    output: np.ndarray  # y[n] = w[n]^H x[n] with the weights in force *before* the update at sample n
    error: np.ndarray  # d[n] - y[n] (zeros where no reference exists, i.e. for the Frost beamformer)
    weight_history: np.ndarray | None  # shape (n_samples, n_elements): weights after each update


def _check(x):
    """Snapshots as a complex 2-D array (n_elements, n_samples); raises ValueError for any other shape."""
    # Complex, so that every beamformer works in complex arithmetic.
    x = np.asarray(x, dtype=complex)
    # One row per element, one column per snapshot.
    if x.ndim != 2:
        raise ValueError("x must be 2-D: (n_elements, n_samples)")
    return x


def lms_beamformer(x, d, mu: float, normalized: bool = True, eps: float = 1e-6, w0=None, track_weights: bool = False) -> AdaptiveResult:
    """Reference-signal LMS (normalized = False) or NLMS (normalized = True) beamformer.

    Update: w <- w + mu e* x for LMS, w <- w + mu e* x / (eps + ||x||^2) for NLMS, with e = d - w^H x.
    NLMS is stable for 0 < mu < 2; LMS for 0 < mu < 2 / tr(R).

    Parameters
    ----------
    x : array
        Snapshots (n_elements, n_samples).
    d : array
        Desired (reference) signal, one value per snapshot.
    mu : float
        Step size.
    normalized : bool
        Use NLMS (step divided by the input power).
    eps : float
        Regularizer of the NLMS normalization.
    w0 : array, optional
        Initial weights; zeros when omitted.
    track_weights : bool
        Keep the weights after every update.
    """
    # Snapshots and reference as complex arrays.
    x = _check(x)
    d = np.asarray(d, dtype=complex)
    n_el, n = x.shape
    # One reference sample per snapshot.
    if d.shape != (n,):
        raise ValueError("d must have one value per snapshot")
    # Positive step; NLMS also needs mu < 2 to be stable.
    if mu <= 0 or (normalized and mu >= 2.0):
        raise ValueError("mu must be positive, and below 2 for the normalized algorithm")
    # Initial weights: zeros, or a copy of the caller's (so the caller's array is not modified).
    w = np.zeros(n_el, dtype=complex) if w0 is None else np.asarray(w0, dtype=complex).copy()
    # Output, error and optional weight history, one entry per snapshot.
    out = np.empty(n, dtype=complex)
    err = np.empty(n, dtype=complex)
    hist = np.empty((n, n_el), dtype=complex) if track_weights else None
    for k in range(n):
        # Current snapshot.
        xk = x[:, k]
        # Output with the weights in force before this update: y = w^H x.
        y = np.vdot(w, xk)
        # Error against the reference.
        e = d[k] - y
        # Step: mu e*, divided by the input power for NLMS.
        step = mu * np.conj(e) / (eps + np.vdot(xk, xk).real) if normalized else mu * np.conj(e)
        # Stochastic-gradient update along the snapshot.
        w = w + step * xk
        out[k], err[k] = y, e
        if track_weights:
            hist[k] = w
    return AdaptiveResult(w, out, err, hist)


def frost_beamformer(x, a, mu: float, normalized: bool = True, eps: float = 1e-6, track_weights: bool = False) -> AdaptiveResult:
    """Frost's constrained LMS: minimize the output power subject to w^H a = 1, with no reference signal.

    Update: w <- P (w - mu y* x) + f, with P = I - a a^H / (a^H a) and f = a / (a^H a); the weights start at f.
    With normalized = True the step is divided by eps + ||x||^2. The constraint holds to machine precision at every step.

    Parameters
    ----------
    x : array
        Snapshots (n_elements, n_samples).
    a : array
        Steering vector of the look direction (n_elements,).
    mu : float
        Step size, > 0.
    normalized : bool
        Divide the step by the input power.
    eps : float
        Regularizer of the normalization.
    track_weights : bool
        Keep the weights after every update.
    """
    # Snapshots and constraint vector as complex arrays.
    x = _check(x)
    a = np.asarray(a, dtype=complex)
    n_el, n = x.shape
    # One constraint entry per element.
    if a.shape != (n_el,):
        raise ValueError("a must have one entry per element")
    if mu <= 0:
        raise ValueError("mu must be positive")
    # a^H a, a real number.
    aa = np.vdot(a, a).real
    # f = a / (a^H a): the minimum-norm weights that satisfy w^H a = 1.
    f = a / aa
    # Projector onto the complement of a: steps inside it never change w^H a.
    proj = np.eye(n_el) - np.outer(a, np.conj(a)) / aa
    # Start on the constraint.
    w = f.copy()
    out = np.empty(n, dtype=complex)
    hist = np.empty((n, n_el), dtype=complex) if track_weights else None
    for k in range(n):
        # Current snapshot and output.
        xk = x[:, k]
        y = np.vdot(w, xk)
        # Gradient step on the output power |y|^2, normalized for the NLMS form.
        step = mu * np.conj(y) / (eps + np.vdot(xk, xk).real) if normalized else mu * np.conj(y)
        # Project the stepped weights back and add f, so that w^H a = 1 exactly.
        w = proj @ (w - step * xk) + f
        out[k] = y
        if track_weights:
            hist[k] = w
    # No reference exists, so the error is reported as zeros.
    return AdaptiveResult(w, out, np.zeros(n, dtype=complex), hist)


def rls_beamformer(x, d, forgetting: float = 0.999, delta: float = 1e-2, track_weights: bool = False) -> AdaptiveResult:
    """Recursive least squares: w minimizes sum_k forgetting^(n-k) |d_k - w^H x_k|^2 plus forgetting^n delta ||w||^2.

    The last term comes from the initialization P = I / delta, so a small delta means a weak prior.
    forgetting = 1 gives the ordinary growing-window least squares.

    Parameters
    ----------
    x : array
        Snapshots (n_elements, n_samples).
    d : array
        Desired (reference) signal, one value per snapshot.
    forgetting : float
        Exponential forgetting factor, 0 < forgetting <= 1.
    delta : float
        Initialization constant, > 0.
    track_weights : bool
        Keep the weights after every update.
    """
    # Snapshots and reference as complex arrays.
    x = _check(x)
    d = np.asarray(d, dtype=complex)
    n_el, n = x.shape
    if d.shape != (n,):
        raise ValueError("d must have one value per snapshot")
    if not 0.0 < forgetting <= 1.0 or delta <= 0:
        raise ValueError("require 0 < forgetting <= 1 and delta > 0")
    # Weights start at zero; P (the inverse correlation estimate) starts at I / delta.
    w = np.zeros(n_el, dtype=complex)
    p = np.eye(n_el, dtype=complex) / delta
    out = np.empty(n, dtype=complex)
    err = np.empty(n, dtype=complex)
    hist = np.empty((n, n_el), dtype=complex) if track_weights else None
    for k in range(n):
        # Current snapshot.
        xk = x[:, k]
        # P x, used twice below.
        px = p @ xk
        # Gain vector k = P x / (forgetting + x^H P x).
        gain = px / (forgetting + np.vdot(xk, px).real)
        # A-priori output and error, with the weights before this update.
        y = np.vdot(w, xk)
        e = d[k] - y
        # Weight update along the gain vector.
        w = w + gain * np.conj(e)
        # Riccati update of P: remove the new snapshot's direction, then divide by the forgetting factor.
        p = (p - np.outer(gain, np.conj(xk) @ p)) / forgetting
        out[k], err[k] = y, e
        if track_weights:
            hist[k] = w
    return AdaptiveResult(w, out, err, hist)


def wiener_weights(r, p) -> np.ndarray:
    """Wiener solution R^-1 p, with R = E[x x^H] and p = E[x d*]; the limit of LMS / RLS for stationary data.

    Parameters
    ----------
    r : array
        Input covariance (n x n).
    p : array
        Cross-correlation vector E[x d*] (n,).
    """
    # Solve R w = p rather than inverting R.
    return np.linalg.solve(np.asarray(r), np.asarray(p))


def output_sinr_db(w, a_signal, r_interference_noise, signal_power: float) -> float:
    """Output SINR (dB): signal_power |w^H a|^2 / (w^H R_in w), with R_in the covariance of interference plus noise (no signal).

    Parameters
    ----------
    w : array
        Weights.
    a_signal : array
        Steering vector of the wanted signal.
    r_interference_noise : array
        Covariance of interference plus noise.
    signal_power : float
        Power of the wanted signal (linear).
    """
    # Weights as an array.
    w = np.asarray(w)
    # Wanted-signal power at the output.
    num = signal_power * np.abs(np.vdot(w, a_signal)) ** 2
    # Interference-plus-noise power at the output.
    den = np.real(np.vdot(w, np.asarray(r_interference_noise) @ w))
    return float(10 * np.log10(num / den))


def lms_mode_time_constants(r, mu: float) -> np.ndarray:
    """Time constants (samples) 1 / (mu lambda_k) of the weight-error modes of plain LMS with step mu, sorted by eigenvalue (largest eigenvalue first).

    Parameters
    ----------
    r : array
        Input covariance.
    mu : float
        LMS step size.
    """
    # Eigenvalues of R, largest first.
    lam = np.sort(np.linalg.eigvalsh(np.asarray(r)))[::-1]
    # Mode k decays as (1 - mu lambda_k)^n, so its time constant is about 1 / (mu lambda_k) samples.
    return 1.0 / (mu * np.maximum(lam, 1e-300))


def misadjustment_lms(r, mu: float) -> float:
    """Small-step approximation of the excess-MSE ratio of plain LMS: mu tr(R) / 2.

    Parameters
    ----------
    r : array
        Input covariance.
    mu : float
        LMS step size (update w <- w + mu e* x).
    """
    # Excess mean-square error over the Wiener minimum, for a small step (Haykin's result for this update form).
    return float(mu * np.real(np.trace(np.asarray(r))) / 2.0)


def simulate_reference_scenario(n_elements: int, spacing_wavelengths: float, angles_deg, powers, noise_power: float, n_snapshots: int, rng=None):
    """Snapshots x (n_elements, n_snapshots) and the first source's waveform d (the training reference).

    Sources are independent unit-variance complex Gaussian waveforms scaled to the given powers; angles_deg[0] is the wanted
    signal and the reference is its (noise-free) waveform at the array's first element.

    Parameters
    ----------
    n_elements : int
        Number of elements of the line array.
    spacing_wavelengths : float
        Element spacing, in wavelengths.
    angles_deg : array
        Source angles (degrees); the first is the wanted signal.
    powers : float or array
        Source powers (linear).
    noise_power : float
        Noise power per element (linear).
    n_snapshots : int
        Number of snapshots.
    rng : numpy.random.Generator, optional
        Generator; a fixed seed (0) when omitted.
    """
    # Imported here to keep the module importable on its own.
    from .array import steering_vector

    # Generator: the caller's, or a fixed seed.
    rng = rng if rng is not None else np.random.default_rng(0)
    # Source angles and powers as arrays.
    angles = np.atleast_1d(angles_deg)
    p = np.broadcast_to(np.asarray(powers, dtype=float), angles.shape)
    # Steering matrix of the line array.
    a = steering_vector(n_elements, spacing_wavelengths, angles)
    # Independent complex Gaussian waveforms, scaled to their powers.
    s = np.sqrt(p)[:, None] * (rng.normal(size=(angles.size, n_snapshots)) + 1j * rng.normal(size=(angles.size, n_snapshots))) / np.sqrt(2)
    # White complex Gaussian noise.
    noise = np.sqrt(noise_power / 2) * (rng.normal(size=(n_elements, n_snapshots)) + 1j * rng.normal(size=(n_elements, n_snapshots)))
    # Snapshots, and the wanted waveform (element 0 has steering phase 1, so it is the reference there).
    return a @ s + noise, s[0].copy()

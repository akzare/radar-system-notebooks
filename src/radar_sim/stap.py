"""Space-time adaptive processing (STAP) for a side-looking airborne radar (Ward's model).

An N-element ULA and M pulses give a space-time snapshot of N*M samples. A clutter patch at
normalized spatial frequency nu_s (cycles per element) has normalized Doppler nu_d = beta * nu_s,
where beta = 2 v_p T / d (platform speed v_p, pulse repetition interval T, element spacing d)
is the slope of the *clutter ridge*. The ridge occupies about N + (M - 1) beta dimensions
(Brennan's rule), so a few degrees of freedom suffice to null it: that is what makes STAP work.

Snapshot ordering: pulse-major, v = b(nu_d) (x) a(nu_s) (Kronecker product).
"""

from __future__ import annotations

import numpy as np


def space_time_steering(n: int, m: int, nu_s: float, nu_d: float) -> np.ndarray:
    """Space-time steering vector for spatial frequency nu_s and Doppler nu_d (both in cycles per sample)."""
    a = np.exp(1j * 2 * np.pi * nu_s * np.arange(n))
    b = np.exp(1j * 2 * np.pi * nu_d * np.arange(m))
    return np.kron(b, a)


def brennan_rank(n: int, m: int, beta: float) -> int:
    """Brennan's rule for the clutter rank: round(N + (M - 1) beta)."""
    return int(round(n + (m - 1) * beta))


def clutter_covariance(n: int, m: int, beta: float, cnr_db: float, n_patches: int | None = None, noise_power: float = 1.0) -> np.ndarray:
    """Clutter-plus-noise covariance: sum over patches on the ridge nu_d = beta nu_s plus noise_power * I.

    cnr_db is the clutter-to-noise ratio per element and pulse (total clutter power spread over the patches).
    """
    n_patches = n_patches if n_patches is not None else 4 * (n + (m - 1) * int(np.ceil(beta)))
    nu_s = (np.arange(n_patches) + 0.5) / n_patches - 0.5
    power = noise_power * 10 ** (cnr_db / 10) / n_patches
    r = noise_power * np.eye(n * m, dtype=complex)
    for ns in nu_s:
        v = space_time_steering(n, m, ns, beta * ns)
        r += power * np.outer(v, v.conj())
    return r


def optimal_weights(r, v) -> np.ndarray:
    """w = R^-1 v (maximizes the output SINR for a target with steering vector v)."""
    return np.linalg.solve(r, v)


def sinr(w, r, v) -> float:
    """Output SINR |w^H v|^2 / (w^H R w) for unit-amplitude target v (R includes the noise)."""
    return float(np.abs(np.vdot(w, v)) ** 2 / np.real(np.vdot(w, r @ w)))


def sinr_loss_db(r, v, noise_power: float = 1.0) -> float:
    """Optimum SINR relative to the clutter-free case (v^H v / noise_power), in dB: 0 dB means no loss."""
    best = np.real(np.vdot(v, np.linalg.solve(r, v)))
    return float(10 * np.log10(best / (np.real(np.vdot(v, v)) / noise_power)))


def draw_training(r, k: int, rng=None) -> np.ndarray:
    """k independent zero-mean complex Gaussian snapshots with covariance r, shape (N*M, k)."""
    rng = rng if rng is not None else np.random.default_rng(0)
    chol = np.linalg.cholesky(r)
    z = (rng.normal(size=(r.shape[0], k)) + 1j * rng.normal(size=(r.shape[0], k))) / np.sqrt(2)
    return chol @ z


def smi_weights(training, v, loading: float = 0.0) -> np.ndarray:
    """Sample-matrix-inversion weights R_hat^-1 v from training snapshots (columns).

    loading is added to the diagonal of the sample covariance in the units of the data (a common choice
    is two to three times the noise power); it limits how deep the weights try to null with too few snapshots.
    """
    k = training.shape[1]
    r_hat = training @ training.conj().T / k
    if loading:
        r_hat = r_hat + loading * np.eye(r_hat.shape[0])
    return np.linalg.solve(r_hat, v)


def rmb_expected_loss(n_dof: int, k: int) -> float:
    """Reed-Mallett-Brennan: mean normalized SINR (K + 2 - L) / (K + 1) of SMI with K snapshots and L degrees of freedom."""
    if k < n_dof:
        raise ValueError("SMI needs at least L training snapshots")
    return (k + 2 - n_dof) / (k + 1)

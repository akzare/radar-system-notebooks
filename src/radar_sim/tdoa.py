"""Time-difference-of-arrival (TDoA) localization.

Measurements are range differences d_i = |s - r_i| - |s - r_0| (metres, i = 1 .. N-1) relative to
receiver 0. Estimators: Chan and Ho's two-step weighted least squares (closed form) and
Gauss-Newton maximum likelihood; plus the Cramer-Rao bound and a geometric dilution of precision.
"""

from __future__ import annotations

import numpy as np


def range_differences(source, receivers) -> np.ndarray:
    """d_i = |s - r_i| - |s - r_0| for i = 1 .. N-1."""
    s = np.asarray(source, dtype=float)
    r = np.asarray(receivers, dtype=float)
    dist = np.linalg.norm(r - s, axis=1)
    return dist[1:] - dist[0]


def toa_to_tdoa_covariance(sigma_toa_m: float, n_receivers: int) -> np.ndarray:
    """Covariance of range differences when every receiver's range has independent error sigma_toa_m:
    variance 2 sigma^2 on the diagonal, sigma^2 off the diagonal (they share the reference)."""
    m = n_receivers - 1
    return sigma_toa_m**2 * (np.eye(m) + np.ones((m, m)))


def _jacobian(s, receivers):
    r = np.asarray(receivers, dtype=float)
    diff = s - r
    unit = diff / np.maximum(np.linalg.norm(diff, axis=1, keepdims=True), 1e-12)
    return unit[1:] - unit[0]


def tdoa_chan(receivers, d, cov=None) -> np.ndarray:
    """Chan and Ho (1994) two-step weighted least-squares TDoA position estimate (2-D or 3-D).

    Needs at least dim + 2 receivers for a unique 3-unknown first step (2-D: 4 receivers). cov is the
    covariance of d (default identity). Returns the position estimate. With exactly dim + 2 receivers the
    first step is exactly determined and noise can make it unreliable (and some layouts are degenerate,
    raising ValueError); extra receivers make it an overdetermined least-squares problem.
    """
    r = np.asarray(receivers, dtype=float)
    d = np.asarray(d, dtype=float)
    dim = r.shape[1]
    if r.shape[0] < dim + 2:
        raise ValueError(f"need at least {dim + 2} receivers for a {dim}-D TDoA fix")
    q = np.eye(len(d)) if cov is None else np.asarray(cov, dtype=float)
    p = r[1:] - r[0]  # positions relative to the reference receiver
    k = np.sum(p**2, axis=1)
    g1 = np.hstack([2 * p, 2 * d[:, None]])
    h1 = k - d**2
    if np.linalg.cond(g1) > 1e10:
        raise ValueError("degenerate geometry: the first-step equations are linearly dependent (for example, four receivers at the corners of a square with the emitter on a symmetry line); use tdoa_gauss_newton or add a receiver")
    z = np.linalg.lstsq(g1, h1, rcond=None)[0]  # unweighted first pass
    for _ in range(2):  # re-weight with the range estimates (R_i = d_i + R_0)
        ri = np.maximum(np.abs(d + z[-1]), 1e-6)
        psi = 4 * np.diag(ri) @ q @ np.diag(ri)
        wi = np.linalg.inv(psi)
        cov_z = np.linalg.inv(g1.T @ wi @ g1)
        z = cov_z @ g1.T @ wi @ h1
    # second step: use R_0^2 = |s|^2
    b2 = np.diag(np.concatenate([z[:dim], [z[dim]]]))
    g2 = np.vstack([np.eye(dim), np.ones((1, dim))])
    h2 = z**2
    psi2 = 4 * b2 @ cov_z @ b2
    w2 = np.linalg.pinv(psi2)
    phi = np.linalg.solve(g2.T @ w2 @ g2, g2.T @ w2 @ h2)
    s_rel = np.sign(z[:dim]) * np.sqrt(np.maximum(phi, 0.0))
    return s_rel + r[0]


def tdoa_gauss_newton(receivers, d, init, cov=None, iterations: int = 100, tol: float = 1e-9) -> np.ndarray:
    """Maximum-likelihood TDoA estimate: Gauss-Newton iterations with Levenberg-Marquardt damping.

    Each step is accepted only if it lowers the weighted squared residual (otherwise the damping is raised),
    so a poor starting point converges to a nearby minimum instead of diverging. The cost can have local minima;
    start from a sensible guess (for example the Chan estimate or the receiver centroid).
    """
    r = np.asarray(receivers, dtype=float)
    d = np.asarray(d, dtype=float)
    w = np.eye(len(d)) if cov is None else np.linalg.inv(np.asarray(cov, dtype=float))
    s = np.asarray(init, dtype=float).copy()

    def cost(pos):
        e = d - range_differences(pos, r)
        return float(e @ w @ e)

    c, lam = cost(s), 1e-3
    for _ in range(iterations):
        resid = d - range_differences(s, r)
        j = _jacobian(s, r)
        h, g = j.T @ w @ j, j.T @ w @ resid
        moved = False
        for _try in range(40):
            step = np.linalg.lstsq(h + lam * np.diag(np.diag(h)) + 1e-12 * np.eye(len(s)), g, rcond=None)[0]
            c_new = cost(s + step)
            if np.isfinite(c_new) and c_new < c:
                s, c, lam, moved = s + step, c_new, max(lam / 3.0, 1e-12), True
                break
            lam *= 4.0
        if not moved or np.linalg.norm(step) < tol:
            break
    return s


def tdoa_crb(source, receivers, cov) -> np.ndarray:
    """Cramer-Rao bound covariance matrix (m^2) of the position estimate: (J^T Q^-1 J)^-1."""
    j = _jacobian(np.asarray(source, dtype=float), receivers)
    return np.linalg.inv(j.T @ np.linalg.inv(np.asarray(cov, dtype=float)) @ j)


def gdop_tdoa(source, receivers, sigma_toa_m: float = 1.0) -> float:
    """sqrt(trace(CRB)) / sigma_toa for independent per-receiver range errors: how geometry magnifies range noise."""
    n = len(receivers)
    return float(np.sqrt(np.trace(tdoa_crb(source, receivers, toa_to_tdoa_covariance(sigma_toa_m, n)))) / sigma_toa_m)

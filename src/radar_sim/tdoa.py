"""Time-difference-of-arrival (TDoA) localization.

Measurements are range differences d_i = |s - r_i| - |s - r_0| (metres, i = 1 .. N-1) relative to
receiver 0. Estimators: Chan and Ho's two-step weighted least squares (closed form) and
Gauss-Newton maximum likelihood; plus the Cramer-Rao bound and a geometric dilution of precision.
"""

from __future__ import annotations

import numpy as np


def range_differences(source, receivers) -> np.ndarray:
    """d_i = |s - r_i| - |s - r_0| for i = 1 .. N-1.

    Parameters
    ----------
    source : array
        Source position s (m), length 2 or 3.
    receivers : array
        Receiver positions (N, dim) in metres; row 0 is the reference.

    Returns
    -------
    numpy.ndarray
        The N - 1 range differences (m).
    """
    # Positions as float arrays.
    s = np.asarray(source, dtype=float)
    r = np.asarray(receivers, dtype=float)
    # Distance from the source to every receiver (m).
    dist = np.linalg.norm(r - s, axis=1)
    # Every distance relative to the reference receiver.
    return dist[1:] - dist[0]


def toa_to_tdoa_covariance(sigma_toa_m: float, n_receivers: int) -> np.ndarray:
    """Covariance of range differences when every receiver's range has independent error sigma_toa_m:
    variance 2 sigma^2 on the diagonal, sigma^2 off the diagonal (they share the reference).

    Parameters
    ----------
    sigma_toa_m : float
        Standard deviation of each receiver's range error (m).
    n_receivers : int
        Number of receivers N, including the reference.

    Returns
    -------
    numpy.ndarray
        The (N - 1, N - 1) covariance (m^2).
    """
    # One range difference per non-reference receiver.
    m = n_receivers - 1
    # Own error plus the shared reference error: sigma^2 (I + 1 1^T).
    return sigma_toa_m**2 * (np.eye(m) + np.ones((m, m)))


def _jacobian(s, receivers):
    """Jacobian of the range differences with respect to the source position, shape (N - 1, dim).

    The gradient of |s - r_i| is the unit vector from r_i towards s, so row i - 1 is that unit vector for
    receiver i minus the one for the reference receiver.

    Parameters
    ----------
    s : array
        Source position (m).
    receivers : array
        Receiver positions (N, dim) in metres.
    """
    r = np.asarray(receivers, dtype=float)
    # Vector from every receiver to the source (m).
    diff = s - r
    # Unit vectors; the floor avoids a division by zero when the source sits on a receiver.
    unit = diff / np.maximum(np.linalg.norm(diff, axis=1, keepdims=True), 1e-12)
    # Gradient of |s - r_i| - |s - r_0| for i = 1 .. N-1 (dimensionless).
    return unit[1:] - unit[0]


def tdoa_chan(receivers, d, cov=None) -> np.ndarray:
    """Chan and Ho (1994) two-step weighted least-squares TDoA position estimate (2-D or 3-D).

    Needs at least dim + 2 receivers for a unique 3-unknown first step (2-D: 4 receivers). cov is the
    covariance of d (default identity). Returns the position estimate. With exactly dim + 2 receivers the
    first step is exactly determined and noise can make it unreliable (and some layouts are degenerate,
    raising ValueError); extra receivers make it an overdetermined least-squares problem.

    Step 1 treats the reference range R_0 as an extra unknown next to the position and solves the
    equations, which are linear in (s - r_0, R_0). Step 2 enforces R_0^2 = |s - r_0|^2 with a second
    weighted least-squares fit on the squared first-step values.

    Parameters
    ----------
    receivers : array
        Receiver positions (N, dim) in metres; row 0 is the reference.
    d : array
        Measured range differences (m), length N - 1.
    cov : array, optional
        Covariance of d (m^2).
    """
    # Inputs as float arrays.
    r = np.asarray(receivers, dtype=float)
    d = np.asarray(d, dtype=float)
    dim = r.shape[1]
    # Step 1 has dim + 1 unknowns, so it needs at least dim + 1 equations.
    if r.shape[0] < dim + 2:
        raise ValueError(f"need at least {dim + 2} receivers for a {dim}-D TDoA fix")
    # Measurement covariance (identity when not given).
    q = np.eye(len(d)) if cov is None else np.asarray(cov, dtype=float)
    p = r[1:] - r[0]  # positions relative to the reference receiver
    # Squared distance of every receiver from the reference (m^2).
    k = np.sum(p**2, axis=1)
    # Step 1 equations: 2 p_i . x + 2 d_i R_0 = |p_i|^2 - d_i^2, unknowns (x, R_0) with x = s - r_0.
    g1 = np.hstack([2 * p, 2 * d[:, None]])
    h1 = k - d**2
    # A rank-deficient system has no unique solution.
    if np.linalg.cond(g1) > 1e10:
        raise ValueError("degenerate geometry: the first-step equations are linearly dependent (for example, four receivers at the corners of a square with the emitter on a symmetry line); use tdoa_gauss_newton or add a receiver")
    z = np.linalg.lstsq(g1, h1, rcond=None)[0]  # unweighted first pass
    for _ in range(2):  # re-weight with the range estimates (R_i = d_i + R_0)
        # Estimated range to each non-reference receiver, floored to keep the weights finite.
        ri = np.maximum(np.abs(d + z[-1]), 1e-6)
        # Error covariance of the step 1 equations: 4 B Q B with B = diag(R_i).
        psi = 4 * np.diag(ri) @ q @ np.diag(ri)
        wi = np.linalg.inv(psi)
        # Weighted least squares: covariance of z, then z itself.
        cov_z = np.linalg.inv(g1.T @ wi @ g1)
        z = cov_z @ g1.T @ wi @ h1
    # second step: use R_0^2 = |s|^2
    # Weights from the step 1 values: B2 = diag(x, R_0).
    b2 = np.diag(np.concatenate([z[:dim], [z[dim]]]))
    # Equations x_j^2 = z_j^2 and sum_j x_j^2 = R_0^2, linear in the squared coordinates.
    g2 = np.vstack([np.eye(dim), np.ones((1, dim))])
    h2 = z**2
    # Error covariance of the step 2 equations, and its (pseudo-)inverse as the weight.
    psi2 = 4 * b2 @ cov_z @ b2
    w2 = np.linalg.pinv(psi2)
    # Weighted least squares for the squared coordinates.
    phi = np.linalg.solve(g2.T @ w2 @ g2, g2.T @ w2 @ h2)
    # Square root, with the sign of the step 1 coordinates.
    s_rel = np.sign(z[:dim]) * np.sqrt(np.maximum(phi, 0.0))
    # Back to absolute coordinates (m).
    return s_rel + r[0]


def tdoa_gauss_newton(receivers, d, init, cov=None, iterations: int = 100, tol: float = 1e-9) -> np.ndarray:
    """Maximum-likelihood TDoA estimate: Gauss-Newton iterations with Levenberg-Marquardt damping.

    Each step is accepted only if it lowers the weighted squared residual (otherwise the damping is raised),
    so a poor starting point converges to a nearby minimum instead of diverging. The cost can have local minima;
    start from a sensible guess (for example the Chan estimate or the receiver centroid).

    Parameters
    ----------
    receivers : array
        Receiver positions (N, dim) in metres; row 0 is the reference.
    d : array
        Measured range differences (m), length N - 1.
    init : array
        Starting position (m).
    cov : array, optional
        Covariance of d (m^2); its inverse weights the residuals.
    iterations : int
        Maximum number of Gauss-Newton iterations.
    tol : float
        Stop when an accepted step is shorter than this (m).
    """
    # Inputs as float arrays; the weight is the inverse measurement covariance.
    r = np.asarray(receivers, dtype=float)
    d = np.asarray(d, dtype=float)
    w = np.eye(len(d)) if cov is None else np.linalg.inv(np.asarray(cov, dtype=float))
    s = np.asarray(init, dtype=float).copy()

    def cost(pos):
        """Weighted squared residual e^T W e (dimensionless for W = cov^-1) at the position pos (m)."""
        # Residual between measured and predicted range differences (m).
        e = d - range_differences(pos, r)
        return float(e @ w @ e)

    # Cost at the start, and the initial damping.
    c, lam = cost(s), 1e-3
    for _ in range(iterations):
        # Residual and Jacobian at the current position.
        resid = d - range_differences(s, r)
        j = _jacobian(s, r)
        # Gauss-Newton normal equations: H = J^T W J, g = J^T W e.
        h, g = j.T @ w @ j, j.T @ w @ resid
        moved = False
        for _try in range(40):
            # Damped step (Marquardt scaling by diag(H), plus a tiny ridge for safety).
            step = np.linalg.lstsq(h + lam * np.diag(np.diag(h)) + 1e-12 * np.eye(len(s)), g, rcond=None)[0]
            c_new = cost(s + step)
            # Accept a step that lowers the cost and relax the damping.
            if np.isfinite(c_new) and c_new < c:
                s, c, lam, moved = s + step, c_new, max(lam / 3.0, 1e-12), True
                break
            # Otherwise damp harder and try again.
            lam *= 4.0
        # Stop when no step helped or the step became negligible.
        if not moved or np.linalg.norm(step) < tol:
            break
    return s


def tdoa_crb(source, receivers, cov) -> np.ndarray:
    """Cramer-Rao bound covariance matrix (m^2) of the position estimate: (J^T Q^-1 J)^-1.

    Parameters
    ----------
    source : array
        True source position (m).
    receivers : array
        Receiver positions (N, dim) in metres.
    cov : array
        Covariance Q of the range differences (m^2).
    """
    # Jacobian at the true position.
    j = _jacobian(np.asarray(source, dtype=float), receivers)
    # Inverse Fisher information of the Gaussian measurement model.
    return np.linalg.inv(j.T @ np.linalg.inv(np.asarray(cov, dtype=float)) @ j)


def gdop_tdoa(source, receivers, sigma_toa_m: float = 1.0) -> float:
    """sqrt(trace(CRB)) / sigma_toa for independent per-receiver range errors: how geometry magnifies range noise.

    Parameters
    ----------
    source : array
        Source position (m).
    receivers : array
        Receiver positions (N, dim) in metres.
    sigma_toa_m : float
        Per-receiver range error (m); the result does not depend on it.
    """
    n = len(receivers)
    # RMS position error bound divided by the range error (dimensionless).
    return float(np.sqrt(np.trace(tdoa_crb(source, receivers, toa_to_tdoa_covariance(sigma_toa_m, n)))) / sigma_toa_m)

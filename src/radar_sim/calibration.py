"""Classical array calibration for Track D, its conditioning report, and the calibration-limited bound.

Calibration data (plan section 2.3): one source at each of -40, 0 and +40 degrees, 20 dB SNR, 100 snapshots each.
It is the only information about an array's errors that any method may use.

Both fits (plan section 4.6) estimate the 35 calibration parameters eta of ``radar_sim.array_model`` (errors
relative to element 0) from the principal eigenvectors v_i of the three sample covariances. The unknown
complex amplitude of each capture is removed in closed form: the residual is r_i(eta) = P_perp_i(eta) v_i,
where P_perp_i projects onto the complement of the model's steering vector at the capture's angle.

* plain least squares: minimize sum_i ||r_i||^2;
* regularized least squares: minimize sum_i ||r_i||^2 / s_i^2 + (1/2) eta^T Sigma_1^-1 eta, the maximum a
  posteriori estimate under a Gaussian model. s_i^2 = lambda_1 sigma^2 / (N (lambda_1 - sigma^2)^2) is the
  variance of each of the seven components of v_i orthogonal to the true direction (so
  E||v_i - v||^2 = 7 s_i^2 after phase alignment); Sigma_1 is the scale-1 prior. Both are explicit arguments.

The calibration-limited bound (plan section 4.7) is a hybrid Cramer-Rao bound on the angles with the array
errors as unknown nuisance parameters; its information is the Gaussian prior plus the Slepian-Bangs
information of the three calibration captures and of the trial's own snapshots. It is approximate: the true
errors are uniform, not Gaussian, and the data terms are evaluated at the true errors.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import optimize

from . import array as ar
from .array_model import ArrayModel, model_from_parameters, parameter_names, reference_model, relative_parameters, scale1_prior_std

# The calibration rule (plan section 2.3).
CALIBRATION_ANGLES_DEG = (-40.0, 0.0, 40.0)
CALIBRATION_SNR_DB = 20.0
CALIBRATION_SNAPSHOTS = 100
# Relative singular values below this are reported as null directions (plan section 4.6).
NULL_THRESHOLD = 1e-8
# SciPy's least-squares method for both fits: trust-region reflective, repeatable bit for bit (see
# weighted_least_squares). The D2 manifest records it.
SOLVER_METHOD = "trf"


@dataclass(frozen=True, eq=False)
class CalibrationData:
    """Sample covariances of the calibration captures.

    Parameters
    ----------
    angles_deg : tuple of float
        Known source angle of each capture (degrees).
    covariances : array
        Sample covariances, shape (n_captures, n, n).
    n_snapshots : int
        Snapshots per capture.
    """

    angles_deg: tuple
    covariances: np.ndarray
    n_snapshots: int

    def __post_init__(self):
        """Validate the shapes and values, and store the angles as a tuple of floats."""
        angles = np.asarray(self.angles_deg, dtype=float)
        cov = np.asarray(self.covariances, dtype=complex)
        if angles.ndim != 1 or angles.size < 1:
            raise ValueError("angles_deg must be a non-empty list of angles")
        if cov.ndim != 3 or cov.shape[0] != angles.size or cov.shape[1] != cov.shape[2]:
            raise ValueError("covariances must have shape (n_captures, n, n), one per angle")
        if not (np.all(np.isfinite(angles)) and np.all(np.isfinite(cov))):
            raise ValueError("angles and covariances must be finite")
        if isinstance(self.n_snapshots, bool) or not isinstance(self.n_snapshots, (int, np.integer)) or self.n_snapshots < 1:
            raise ValueError("n_snapshots must be an integer >= 1")
        object.__setattr__(self, "angles_deg", tuple(float(a) for a in angles))
        object.__setattr__(self, "covariances", cov)


def simulate_calibration(model: ArrayModel, rng, noise_power: float = 1.0, angles_deg=CALIBRATION_ANGLES_DEG, snr_db: float = CALIBRATION_SNR_DB, n_snapshots: int = CALIBRATION_SNAPSHOTS) -> CalibrationData:
    """Calibration captures of the true array: one source per angle, at the given SNR per element.

    Parameters
    ----------
    model : ArrayModel
        The true array.
    rng : numpy.random.Generator
        The calibration-data stream.
    noise_power : float
        Noise power per element (linear).
    angles_deg : sequence of float
        Known source angles (degrees).
    snr_db : float
        Source power over noise power per element (dB).
    n_snapshots : int
        Snapshots per capture.
    """
    # Source power from the SNR per element.
    power = noise_power * 10.0 ** (snr_db / 10.0)
    covs = []
    for angle in angles_deg:
        # One capture: a single source at its known angle, through the true array.
        x = ar.simulate_snapshots(model.n_elements, model.spacing_wavelengths, float(angle), power, noise_power, n_snapshots, rng=rng, model=model)
        covs.append(ar.sample_covariance(x))
    return CalibrationData(tuple(angles_deg), np.array(covs), n_snapshots)


def exact_calibration(model: ArrayModel, noise_power: float = 1.0, angles_deg=CALIBRATION_ANGLES_DEG, snr_db: float = CALIBRATION_SNR_DB, n_snapshots: int = CALIBRATION_SNAPSHOTS) -> CalibrationData:
    """Noise-free calibration data: the model covariances p a a^H + sigma^2 I themselves (infinitely many snapshots).

    n_snapshots only sets the noise weights of the regularized fit.

    Parameters
    ----------
    model : ArrayModel
        The true array.
    noise_power : float
        Noise power per element (linear).
    angles_deg : sequence of float
        Known source angles (degrees).
    snr_db : float
        SNR per element (dB).
    n_snapshots : int
        Nominal snapshots per capture.
    """
    power = noise_power * 10.0 ** (snr_db / 10.0)
    a = model.steering(np.asarray(angles_deg, dtype=float))
    # One exact covariance per capture.
    covs = [power * np.outer(a[:, i], a[:, i].conj()) + noise_power * np.eye(model.n_elements) for i in range(a.shape[1])]
    return CalibrationData(tuple(angles_deg), np.array(covs), n_snapshots)


def principal_components(cal: CalibrationData):
    """Principal eigenvector v_i (unit norm), largest eigenvalue lambda_1 and noise power sigma^2 of each capture.

    sigma^2 is the mean of the other n - 1 eigenvalues.

    Parameters
    ----------
    cal : CalibrationData
        The captures.

    Returns
    -------
    (v, lambda_1, sigma2): arrays of shape (n_captures, n), (n_captures,), (n_captures,).
    """
    vs, l1, s2 = [], [], []
    for cov in cal.covariances:
        # eigh sorts the eigenvalues in ascending order: the last pair is the principal one.
        w, v = np.linalg.eigh(cov)
        vs.append(v[:, -1])
        l1.append(w[-1])
        s2.append(np.mean(w[:-1]))
    return np.array(vs), np.array(l1), np.array(s2)


def noise_weights(cal: CalibrationData) -> np.ndarray:
    """Noise weight s_i^2 = lambda_1 sigma^2 / (N (lambda_1 - sigma^2)^2) of each capture.

    It is the first-order variance of each of the n - 1 components of the principal eigenvector orthogonal
    to the true direction, so E||v_i - v||^2 = (n - 1) s_i^2 after phase alignment.

    Parameters
    ----------
    cal : CalibrationData
        The captures.
    """
    _, l1, s2 = principal_components(cal)
    return l1 * s2 / (cal.n_snapshots * (l1 - s2) ** 2)


def calibration_residuals(eta, v, angles_deg, n_elements: int = 8, spacing_wavelengths: float = 0.5):
    """Residuals r_i = P_perp_i(eta) v_i and their Jacobian with respect to eta.

    Parameters
    ----------
    eta : array
        The 5 (n - 1) calibration parameters.
    v : array
        Principal eigenvectors, shape (n_captures, n).
    angles_deg : sequence of float
        Capture angles (degrees).
    n_elements : int
        Number of elements.
    spacing_wavelengths : float
        Nominal spacing (wavelengths).

    Returns
    -------
    (r, jac): complex arrays of shape (n_captures, n) and (n_captures, n, 5 (n - 1)).
    """
    model = model_from_parameters(eta, n_elements, spacing_wavelengths)
    angles = np.asarray(angles_deg, dtype=float)
    # Model steering vectors at the capture angles, and their parameter derivatives.
    a_all = model.steering(angles)
    d_all = model.parameter_derivatives(angles)
    res, jac = [], []
    for i in range(angles.size):
        a, d, vi = a_all[:, i], d_all[:, i, :], v[i]
        s = np.real(np.vdot(a, a))
        # Closed-form amplitude: the projection of v onto a is a c with c = a^H v / a^H a.
        c = np.vdot(a, vi) / s
        res.append(vi - a * c)
        # dc/deta_m = (d_m^H v) / s - (a^H v) 2 Re(a^H d_m) / s^2, for real parameters eta_m.
        dc = (d.conj().T @ vi) / s - np.vdot(a, vi) * 2.0 * np.real(a.conj() @ d) / s**2
        # dr = -(d c + a dc).
        jac.append(-(d * c + a[:, None] * dc[None, :]))
    return np.array(res), np.array(jac)


def _stack(res, jac, weights):
    """Real residual vector and Jacobian: real and imaginary parts of every capture, each divided by sqrt(weight).

    Parameters
    ----------
    res, jac : arrays
        Complex residuals (n_captures, n) and Jacobian (n_captures, n, p).
    weights : array
        One variance per capture (1 for the plain fit, s_i^2 for the regularized fit).
    """
    scale = 1.0 / np.sqrt(np.asarray(weights, dtype=float))
    f = np.concatenate([np.concatenate([res[i].real, res[i].imag]) * scale[i] for i in range(res.shape[0])])
    j = np.concatenate([np.concatenate([jac[i].real, jac[i].imag]) * scale[i] for i in range(res.shape[0])])
    return f, j


def weighted_least_squares(residual, n_params: int, x0=None, prior_cov=None, x_scale=None):
    """Minimize ||f(x)||^2 + (1/2) x^T C^-1 x (the prior term only when prior_cov C is given).

    The prior enters as extra residual rows L^-1 x / sqrt(2), where C = L L^T, so the whole objective is a sum
    of squares for scipy's least-squares solver. The solver is the trust-region reflective method ('trf').
    SciPy's Levenberg-Marquardt ('lm', MINPACK) was used until 2026-12-31: on the nearly singular plain fit it
    gave results that depended on the process's earlier work (a 65- or 67-evaluation path from the same
    inputs), which broke repeatable runs. 'trf' gave the same bits in every repetition tested.

    Parameters
    ----------
    residual : callable
        x -> (f, J): the real residual vector and its Jacobian.
    n_params : int
        Number of parameters.
    x0 : array, optional
        Starting point (zeros by default).
    prior_cov : array, optional
        Prior covariance C (zero mean).
    x_scale : array, optional
        Typical size of each parameter, for the solver's scaling.

    Returns
    -------
    (x, objective, n_evaluations, success)
    """
    x0 = np.zeros(n_params) if x0 is None else np.asarray(x0, dtype=float)
    if prior_cov is None:
        lin = None
    else:
        # L^-1 / sqrt(2) with C = L L^T.
        lin = np.linalg.inv(np.linalg.cholesky(np.asarray(prior_cov, dtype=float))) / np.sqrt(2.0)

    def fun(x):
        """Residual rows, with the prior rows appended."""
        f, _ = residual(x)
        return f if lin is None else np.concatenate([f, lin @ x])

    def jac(x):
        """Jacobian rows, with the prior rows appended."""
        _, j = residual(x)
        return j if lin is None else np.vstack([j, lin])

    # Trust-region reflective solver: repeatable bit for bit (see the docstring), with tight tolerances and at most 2000 evaluations.
    sol = optimize.least_squares(fun, x0, jac=jac, method=SOLVER_METHOD, x_scale=1.0 if x_scale is None else x_scale, xtol=1e-14, ftol=1e-14, gtol=1e-14, max_nfev=2000)
    # The objective as defined above (least_squares reports half of it).
    return sol.x, float(np.sum(sol.fun**2)), int(sol.nfev), bool(sol.success)


@dataclass(frozen=True)
class NullDirection:
    """A weak direction of the fit: a right singular vector of the scaled Jacobian.

    Parameters
    ----------
    relative_singular_value : float
        Its singular value over the largest one.
    scaled : tuple
        The unit vector in scaled coordinates (each parameter divided by its prior standard deviation).
    physical : tuple
        The same direction in physical units (neper, radian, wavelength, coupling), unit norm.
    description : str
        The largest coefficients with parameter names, for the report.
    """

    relative_singular_value: float
    scaled: tuple
    physical: tuple
    description: str


@dataclass(frozen=True)
class ConditioningReport:
    """Singular values of the scaled Jacobian, its condition number and the null directions (plan section 4.6).

    Parameters
    ----------
    singular_values : tuple
        Singular values, largest first.
    condition_number : float
        Largest over smallest singular value (infinity for an exact zero).
    null_directions : tuple of NullDirection
        Every direction with a relative singular value below NULL_THRESHOLD, and always the three weakest.
    """

    singular_values: tuple
    condition_number: float
    null_directions: tuple


def conditioning_report(jac, std, names=None) -> ConditioningReport:
    """Conditioning of a Jacobian whose columns are scaled by the prior standard deviations.

    Parameters
    ----------
    jac : array
        Jacobian in physical units, shape (rows, p).
    std : array
        Prior standard deviation of each parameter, length p.
    names : sequence of str, optional
        Parameter names, for the descriptions.
    """
    std = np.asarray(std, dtype=float)
    names = parameter_names((std.size // 5) + 1) if names is None else tuple(names)
    # Unit-free Jacobian: a step of one prior standard deviation in each parameter.
    _, sv, vt = np.linalg.svd(np.asarray(jac) * std[None, :], full_matrices=True)
    # Pad with zeros when there are fewer rows than parameters.
    sv = np.concatenate([sv, np.zeros(std.size - sv.size)])
    rel = sv / sv[0]
    cond = float(np.inf) if sv[-1] == 0 else float(sv[0] / sv[-1])
    # Every null direction, and always the three weakest (the smallest singular values are last).
    picks = sorted(set(np.flatnonzero(rel < NULL_THRESHOLD)) | set(range(std.size - 3, std.size)), key=lambda i: rel[i])
    out = []
    for i in picks:
        v = vt[i]
        # Sign convention: the largest coefficient is positive.
        v = v * np.sign(v[np.argmax(np.abs(v))])
        phys = v * std
        phys = phys / np.linalg.norm(phys)
        # The coefficients above 5 % of the largest, largest first.
        order = [k for k in np.argsort(np.abs(v))[::-1] if abs(v[k]) > 0.05 * np.max(np.abs(v))]
        text = " ".join(f"{v[k]:+.3f} {names[k]}" for k in order)
        out.append(NullDirection(float(rel[i]), tuple(v), tuple(phys), text))
    return ConditioningReport(tuple(sv), cond, tuple(out))


@dataclass(frozen=True)
class CalibrationFit:
    """Result of one calibration fit.

    Parameters
    ----------
    method : str
        "plain" or "regularized".
    eta : tuple
        The fitted calibration parameters.
    model : ArrayModel
        The fitted array (zero errors on element 0).
    objective : float
        The minimized objective.
    n_evaluations : int
        Residual evaluations used by the solver.
    success : bool
        The solver's convergence flag.
    report : ConditioningReport
        Conditioning of the fit's own objective at the solution.
    data_report : ConditioningReport
        Conditioning of the data residuals alone (for the plain fit, the same as report).
    """

    method: str
    eta: tuple
    model: ArrayModel
    objective: float
    n_evaluations: int
    success: bool
    report: ConditioningReport
    data_report: ConditioningReport


def fit_plain(cal: CalibrationData, n_elements: int = 8, spacing_wavelengths: float = 0.5) -> CalibrationFit:
    """Plain least-squares calibration: minimize sum_i ||P_perp_i(eta) v_i||^2, from the ideal array (eta = 0).

    Parameters
    ----------
    cal : CalibrationData
        The captures.
    n_elements : int
        Number of elements.
    spacing_wavelengths : float
        Nominal spacing (wavelengths).
    """
    v, _, _ = principal_components(cal)
    std = scale1_prior_std(n_elements)
    ones = np.ones(len(cal.angles_deg))

    def residual(eta):
        """Unweighted real residuals and Jacobian."""
        return _stack(*calibration_residuals(eta, v, cal.angles_deg, n_elements, spacing_wavelengths), ones)

    eta, obj, nfev, ok = weighted_least_squares(residual, std.size, x_scale=std)
    # Conditioning of the data Jacobian at the solution.
    _, j = residual(eta)
    rep = conditioning_report(j, std)
    return CalibrationFit("plain", tuple(eta), model_from_parameters(eta, n_elements, spacing_wavelengths), obj, nfev, ok, rep, rep)


def fit_regularized(cal: CalibrationData, prior_cov, weights, n_elements: int = 8, spacing_wavelengths: float = 0.5) -> CalibrationFit:
    """Regularized calibration: minimize sum_i ||r_i||^2 / s_i^2 + (1/2) eta^T Sigma^-1 eta, from eta = 0.

    Both ingredients are explicit: use ``scale1_prior_covariance()`` and ``noise_weights(cal)`` for the plan's fit.

    Parameters
    ----------
    cal : CalibrationData
        The captures.
    prior_cov : array
        Prior covariance Sigma of eta (zero mean).
    weights : array
        Noise weight s_i^2 of each capture.
    n_elements : int
        Number of elements.
    spacing_wavelengths : float
        Nominal spacing (wavelengths).
    """
    v, _, _ = principal_components(cal)
    std = scale1_prior_std(n_elements)
    w = np.asarray(weights, dtype=float)
    if w.shape != (len(cal.angles_deg),) or not np.all(np.isfinite(w)) or np.any(w <= 0):
        raise ValueError("weights must hold one finite positive value per capture")

    def residual(eta):
        """Noise-weighted real residuals and Jacobian."""
        return _stack(*calibration_residuals(eta, v, cal.angles_deg, n_elements, spacing_wavelengths), w)

    eta, obj, nfev, ok = weighted_least_squares(residual, std.size, prior_cov=prior_cov, x_scale=std)
    # Conditioning of the whole objective (data and prior rows), and of the data alone.
    _, j = residual(eta)
    lin = np.linalg.inv(np.linalg.cholesky(np.asarray(prior_cov, dtype=float))) / np.sqrt(2.0)
    rep = conditioning_report(np.vstack([j, lin]), std)
    return CalibrationFit("regularized", tuple(eta), model_from_parameters(eta, n_elements, spacing_wavelengths), obj, nfev, ok, rep, conditioning_report(j, std))


def _slepian_bangs(r, derivs, n_snapshots) -> np.ndarray:
    """Fisher information J_mn = N Re tr(R^-1 dR_m R^-1 dR_n) for zero-mean complex Gaussian snapshots.

    Parameters
    ----------
    r : array
        Covariance (n x n).
    derivs : array
        Derivatives dR_m, shape (p, n, n).
    n_snapshots : int or float
        Number of snapshots N.
    """
    # M_m = R^-1 dR_m for every parameter.
    m = np.linalg.solve(r[None, :, :], derivs)
    # tr(M_m M_n) = sum over a, b of M_m[a, b] M_n[b, a].
    return n_snapshots * np.real(np.einsum("iab,jba->ij", m, m))


def _reference_scalars(model: ArrayModel, ref: ArrayModel, angles_deg) -> np.ndarray:
    """The scalar s per angle with ref.steering = model.steering * s (least squares, exact up to rounding).

    Parameters
    ----------
    model, ref : ArrayModel
        A model and its ``reference_model``.
    angles_deg : array
        Angles (degrees).
    """
    a_true = model.steering(angles_deg)
    a_ref = ref.steering(angles_deg)
    # s = a_true^H a_ref / a_true^H a_true, per column.
    return np.einsum("im,im->m", a_true.conj(), a_ref) / np.einsum("im,im->m", a_true.conj(), a_true)


def calibration_limited_fisher(model: ArrayModel, angles_deg, source_power, noise_power: float, n_snapshots: int, prior_cov, cal_angles_deg=CALIBRATION_ANGLES_DEG, cal_source_power: float | None = None, cal_noise_power: float = 1.0, cal_snapshots: int = CALIBRATION_SNAPSHOTS):
    """Total information of the calibration-limited bound, and the names of its parameters.

    Parameters, in order: the K angles (radian), the 5 (n - 1) calibration parameters eta, the trial's source
    covariance (K diagonal values, then real and imaginary parts of the entries above the diagonal), the
    trial's noise power, then each calibration capture's source power and noise power. The information is
    the prior Sigma^-1 on eta plus the Slepian-Bangs information of every capture and of the trial.

    Parameters
    ----------
    model : ArrayModel
        The true array. It is rewritten relative to element 0, which changes no direction; the source powers
        refer to the true array and are converted, so the covariances stay those of the true array.
    angles_deg : array
        True source angles of the trial (degrees).
    source_power : float, array or matrix
        Trial source powers (a diagonal covariance) or the full K x K source covariance.
    noise_power : float
        Trial noise power per element.
    n_snapshots : int
        Trial snapshots.
    prior_cov : array
        Prior covariance of eta.
    cal_angles_deg : sequence of float
        Calibration angles (degrees).
    cal_source_power : float, optional
        Calibration source power; by default 20 dB above cal_noise_power.
    cal_noise_power : float
        Calibration noise power per element.
    cal_snapshots : int or float
        Snapshots per calibration capture.
    """
    ref = reference_model(model)
    n = ref.n_elements
    angles = np.atleast_1d(np.asarray(angles_deg, dtype=float))
    k = angles.size
    sp = np.asarray(source_power, dtype=complex)
    # Source covariance: a full matrix, or a diagonal one from powers.
    p = sp if sp.ndim == 2 else np.diag(np.broadcast_to(sp, (k,)))
    n_eta = 5 * (n - 1)
    n_cal = len(cal_angles_deg)
    cal_power = cal_noise_power * 10.0 ** (CALIBRATION_SNR_DB / 10.0) if cal_source_power is None else cal_source_power
    # Parameter layout.
    i_eta = k
    i_p = k + n_eta
    i_s2 = i_p + k * k
    i_cal = i_s2 + 1
    n_par = i_cal + 2 * n_cal
    total = np.zeros((n_par, n_par))
    # Prior information on eta.
    total[i_eta : i_eta + n_eta, i_eta : i_eta + n_eta] += np.linalg.inv(np.asarray(prior_cov, dtype=float))
    # ---- trial term
    a = ref.steering(angles)
    # The reference steering vectors are the true ones times one scalar per angle, a_ref = a_true s. The source
    # covariance seen through the reference model is therefore S^-1 P S^-H, which leaves A P A^H unchanged.
    s = _reference_scalars(model, ref, angles)
    p = p / np.outer(s, s.conj())
    da = ref.steering_derivative(angles)
    pd = ref.parameter_derivatives(angles)
    r = a @ p @ a.conj().T + noise_power * np.eye(n)
    derivs, index = [], []
    for j in range(k):
        # dR/dtheta_j = d_j (P A^H)_j + its Hermitian transpose.
        term = np.outer(da[:, j], (p @ a.conj().T)[j])
        derivs.append(term + term.conj().T)
        index.append(j)
    for m in range(n_eta):
        # dR/deta_m = A_m P A^H + A P A_m^H.
        term = pd[:, :, m] @ p @ a.conj().T
        derivs.append(term + term.conj().T)
        index.append(i_eta + m)
    col = i_p
    for j in range(k):
        # Diagonal source powers.
        derivs.append(np.outer(a[:, j], a[:, j].conj()))
        index.append(col)
        col += 1
    for j in range(k):
        for l in range(j + 1, k):
            # Real and imaginary parts of P[j, l] (P[l, j] is its conjugate).
            e = np.outer(a[:, j], a[:, l].conj())
            derivs.append(e + e.conj().T)
            index.append(col)
            derivs.append(1j * (e - e.conj().T))
            index.append(col + 1)
            col += 2
    # Trial noise power.
    derivs.append(np.eye(n, dtype=complex))
    index.append(i_s2)
    idx = np.array(index)
    total[np.ix_(idx, idx)] += _slepian_bangs(r, np.array(derivs), n_snapshots)
    # ---- calibration captures
    ac = ref.steering(np.asarray(cal_angles_deg, dtype=float))
    pdc = ref.parameter_derivatives(np.asarray(cal_angles_deg, dtype=float))
    # Each capture's source power through the reference model (as for the trial): p_c / |s_c|^2.
    cal_ref_power = cal_power / np.abs(_reference_scalars(model, ref, np.asarray(cal_angles_deg, dtype=float))) ** 2
    for c in range(n_cal):
        v = ac[:, c]
        pc = cal_ref_power[c]
        rc = pc * np.outer(v, v.conj()) + cal_noise_power * np.eye(n)
        dlist = []
        for m in range(n_eta):
            # dR_c/deta_m = p_c (a_m a^H + a a_m^H).
            e = np.outer(pdc[:, c, m], v.conj())
            dlist.append(pc * (e + e.conj().T))
        # The capture's own source power and noise power.
        dlist.append(np.outer(v, v.conj()))
        dlist.append(np.eye(n, dtype=complex))
        cidx = np.concatenate([np.arange(i_eta, i_eta + n_eta), [i_cal + 2 * c, i_cal + 2 * c + 1]])
        total[np.ix_(cidx, cidx)] += _slepian_bangs(rc, np.array(dlist), cal_snapshots)
    names = [f"theta[{j}]" for j in range(k)] + list(parameter_names(n)) + [f"P[{j},{j}]" for j in range(k)]
    names += [f"{part} P[{j},{l}]" for j in range(k) for l in range(j + 1, k) for part in ("Re", "Im")]
    names += ["sigma2"] + [f"{q}[cal {c}]" for c in range(n_cal) for q in ("p", "sigma2")]
    return total, tuple(names)


def calibration_limited_crb(model: ArrayModel, angles_deg, source_power, noise_power: float, n_snapshots: int, prior_cov, cal_angles_deg=CALIBRATION_ANGLES_DEG, cal_source_power: float | None = None, cal_noise_power: float = 1.0, cal_snapshots: int = CALIBRATION_SNAPSHOTS) -> np.ndarray:
    """Calibration-limited bound on each angle, in deg^2 (plan section 4.7): the angle block of the inverse information.

    Parameters are those of ``calibration_limited_fisher``.
    """
    total, _ = calibration_limited_fisher(model, angles_deg, source_power, noise_power, n_snapshots, prior_cov, cal_angles_deg, cal_source_power, cal_noise_power, cal_snapshots)
    k = np.atleast_1d(np.asarray(angles_deg)).size
    # Angle variances in rad^2, converted to deg^2.
    return np.diag(np.linalg.inv(total))[:k] * np.degrees(1.0) ** 2


def true_parameters(model: ArrayModel) -> np.ndarray:
    """The calibration parameters a perfect fit would find for this array (its errors relative to element 0).

    Parameters
    ----------
    model : ArrayModel
        The true array.
    """
    return relative_parameters(model)

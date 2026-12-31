"""Array model for Track D: a line array with element errors and reciprocal neighbor coupling.

The ideal array of ``radar_sim.array`` has element k at x_k = k d (d in wavelengths) and the steering vector
a0(theta)[k] = exp(+j 2 pi x_k sin(theta)). This module adds four kinds of error (plan section 4.5):

* a complex gain per element, g_k = exp(log_gain_k + j phase_k) (log-gain in neper, phase in radian);
* a position error delta_k per element, along the array axis (wavelengths);
* reciprocal coupling between neighbours: one complex coefficient c_k for the pair (k, k + 1), so the
  coupling matrix C = I + sum_k c_k (e_k e_(k+1)^T + e_(k+1) e_k^T) is symmetric and tridiagonal.

The true steering vector is a(theta) = G C a0(theta; x + delta) with G = diag(g): the ideal phases at the
perturbed positions, then the coupling, then the receiver gains.

Calibration parameters (plan section 4.6). A gain, phase or position change common to all elements only
multiplies every steering vector by a scalar, which changes no direction of arrival. The calibration
therefore measures everything relative to element 0. The parameter vector eta holds, for n elements,
5 (n - 1) real numbers (35 for n = 8), in this order:

    log-gain of elements 1..n-1, phase of elements 1..n-1, position of elements 1..n-1 (all relative to
    element 0), real parts of the n - 1 coupling coefficients, imaginary parts of the same.

A model built from eta (``model_from_parameters``) has zero errors on element 0. ``reference_model`` turns
any model into that form; the two give the same directions of arrival, the same projectors and the same
bounds.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .array import steering_vector

# Largest coupling amplitude at scale 1: -15 dB of amplitude, 10^(-15/20) = 0.178 (plan section 4.5).
COUPLING_MAX = 10.0 ** (-15.0 / 20.0)
# Ranges at scale 1 (plan section 4.5): gain +/-1 dB of amplitude, phase +/-10 degrees, position +/-0.05 wavelength.
GAIN_RANGE_DB = 1.0
PHASE_RANGE_DEG = 10.0
POSITION_RANGE_WAVELENGTHS = 0.05
# Neper per dB of amplitude: 20 log10(|g|) dB = ln(|g|) * 20 / ln(10).
NEPER_PER_DB = math.log(10.0) / 20.0


def _check_int(name: str, value, minimum: int) -> None:
    """Raise ValueError unless value is an int (not a bool) of at least minimum."""
    # bool is a subclass of int, so it must be rejected explicitly.
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}, got {value!r}")


def _check_finite(name: str, value) -> None:
    """Raise ValueError if value (a number or an array) holds NaN or infinity."""
    # np.isfinite works on real and complex values alike.
    if not np.all(np.isfinite(np.asarray(value))):
        raise ValueError(f"{name} must be finite")


@dataclass(frozen=True)
class ArrayModel:
    """A line array: ideal element positions k d plus optional gain, phase, position and coupling errors.

    Every error field is None (that error is absent) or a tuple: n values for log_gain (neper), phase
    (radian) and position (wavelengths, the deviation delta_k from k d), n - 1 complex values for
    coupling (pair k, k + 1). With every field None the model is the ideal array, and ``steering``
    returns exactly what ``radar_sim.array.steering_vector`` returns.

    Parameters
    ----------
    n_elements : int
        Number of elements, at least 2.
    spacing_wavelengths : float
        Nominal element spacing d (wavelengths), > 0.
    log_gain, phase, position, coupling : tuple or None
        The errors, as described above.
    """

    n_elements: int = 8
    spacing_wavelengths: float = 0.5
    log_gain: tuple | None = None
    phase: tuple | None = None
    position: tuple | None = None
    coupling: tuple | None = None

    def __post_init__(self):
        """Validate the fields and store every error as a tuple (so the model stays immutable)."""
        # At least two elements: a single element has no direction information.
        _check_int("n_elements", self.n_elements, 2)
        # The spacing must be a finite positive number.
        if isinstance(self.spacing_wavelengths, bool) or not np.isfinite(self.spacing_wavelengths) or self.spacing_wavelengths <= 0:
            raise ValueError("spacing_wavelengths must be a finite number > 0")
        n = self.n_elements
        # The three per-element real errors: n finite real values each.
        for name in ("log_gain", "phase", "position"):
            value = getattr(self, name)
            if value is None:
                continue
            arr = np.asarray(value, dtype=float)
            if arr.shape != (n,):
                raise ValueError(f"{name} must hold {n} values")
            _check_finite(name, arr)
            # Store as a tuple of Python floats; frozen, so object.__setattr__ is needed.
            object.__setattr__(self, name, tuple(float(v) for v in arr))
        # Coupling: n - 1 finite complex coefficients, one per neighbour pair.
        if self.coupling is not None:
            arr = np.asarray(self.coupling, dtype=complex)
            if arr.shape != (n - 1,):
                raise ValueError(f"coupling must hold {n - 1} values")
            _check_finite("coupling", arr)
            object.__setattr__(self, "coupling", tuple(complex(v) for v in arr))

    @property
    def is_ideal(self) -> bool:
        """True when no error is present (every error field is None)."""
        return self.log_gain is None and self.phase is None and self.position is None and self.coupling is None

    def gains(self) -> np.ndarray:
        """Complex element gains g_k = exp(log_gain_k + j phase_k), shape (n,)."""
        # Absent errors count as zero.
        lg = np.zeros(self.n_elements) if self.log_gain is None else np.asarray(self.log_gain)
        ph = np.zeros(self.n_elements) if self.phase is None else np.asarray(self.phase)
        return np.exp(lg + 1j * ph)

    def positions(self) -> np.ndarray:
        """Element positions x_k + delta_k along the axis (wavelengths), shape (n,)."""
        # Nominal positions k d.
        x = np.arange(self.n_elements) * self.spacing_wavelengths
        # Plus the position errors, if any.
        return x if self.position is None else x + np.asarray(self.position)

    def coupling_matrix(self) -> np.ndarray:
        """The symmetric tridiagonal coupling matrix C = I + neighbour coefficients, shape (n, n)."""
        c = np.eye(self.n_elements, dtype=complex)
        # Reciprocal coupling: the same coefficient above and below the diagonal.
        if self.coupling is not None:
            cc = np.asarray(self.coupling)
            idx = np.arange(self.n_elements - 1)
            c[idx, idx + 1] = cc
            c[idx + 1, idx] = cc
        return c

    def _ideal_phases(self, theta_rad: np.ndarray) -> np.ndarray:
        """a0(theta; x + delta): the ideal phase terms at the perturbed positions, shape (n, m)."""
        # exp(+j 2 pi (x_k + delta_k) sin(theta)) for every element (rows) and angle (columns).
        return np.exp(1j * 2 * np.pi * self.positions()[:, None] * np.sin(theta_rad)[None, :])

    def steering(self, theta_deg) -> np.ndarray:
        """Steering vector(s) a(theta) = G C a0(theta; x + delta): shape (n,) for a scalar angle, (n, m) for m angles.

        Parameters
        ----------
        theta_deg : float or array
            Arrival angle(s) from broadside (degrees).
        """
        # The ideal array uses the existing function itself, so its numbers are bit-identical.
        if self.is_ideal:
            return steering_vector(self.n_elements, self.spacing_wavelengths, theta_deg)
        # Angles in radians as a 1-D array.
        theta = np.radians(np.atleast_1d(np.asarray(theta_deg, dtype=float)))
        # Ideal phases at the perturbed positions, then coupling, then the receiver gains.
        a = self.gains()[:, None] * (self.coupling_matrix() @ self._ideal_phases(theta))
        # A scalar angle gives a vector, as steering_vector does.
        return a[:, 0] if np.ndim(theta_deg) == 0 else a

    def steering_derivative(self, theta_deg) -> np.ndarray:
        """Derivative da/dtheta per radian, same shape as ``steering``.

        Parameters
        ----------
        theta_deg : float or array
            Arrival angle(s) from broadside (degrees).
        """
        theta = np.radians(np.atleast_1d(np.asarray(theta_deg, dtype=float)))
        # d/dtheta of exp(j 2 pi x sin(theta)) is j 2 pi x cos(theta) times the same term.
        da0 = 1j * 2 * np.pi * self.positions()[:, None] * np.cos(theta)[None, :] * self._ideal_phases(theta)
        # Coupling and gains are linear and do not depend on theta.
        d = self.gains()[:, None] * (self.coupling_matrix() @ da0)
        return d[:, 0] if np.ndim(theta_deg) == 0 else d

    def parameter_derivatives(self, theta_deg) -> np.ndarray:
        """Derivatives of a(theta) with respect to the 5 (n - 1) calibration parameters, shape (n, m, 5 (n - 1)).

        The parameters are, in order: log-gain, phase and position of elements 1..n-1 (element 0 held fixed),
        then the real and the imaginary parts of the n - 1 coupling coefficients (module docstring).

        Parameters
        ----------
        theta_deg : float or array
            Arrival angle(s) from broadside (degrees); the angle axis is always present in the result.
        """
        n = self.n_elements
        theta = np.radians(np.atleast_1d(np.asarray(theta_deg, dtype=float)))
        m = theta.size
        g = self.gains()
        cmat = self.coupling_matrix()
        a0 = self._ideal_phases(theta)
        # The full steering vectors, needed by the gain and phase derivatives.
        a = g[:, None] * (cmat @ a0)
        out = np.zeros((n, m, 5 * (n - 1)), dtype=complex)
        for k in range(1, n):
            # Log-gain of element k scales row k: d a_k / d lg_k = a_k.
            out[k, :, k - 1] = a[k]
            # Phase of element k: d a_k / d ph_k = j a_k.
            out[k, :, (n - 1) + k - 1] = 1j * a[k]
            # Position of element k: only a0_k changes, by j 2 pi sin(theta) a0_k; it then passes through C and G.
            da0 = np.zeros((n, m), dtype=complex)
            da0[k] = 1j * 2 * np.pi * np.sin(theta) * a0[k]
            out[:, :, 2 * (n - 1) + k - 1] = g[:, None] * (cmat @ da0)
        for p in range(n - 1):
            # Coupling of the pair (p, p + 1): dC/dRe c_p = E + E^T, where E has a single one at (p, p + 1).
            e = np.zeros((n, n))
            e[p, p + 1] = 1.0
            e[p + 1, p] = 1.0
            dre = g[:, None] * (e @ a0)
            out[:, :, 3 * (n - 1) + p] = dre
            # The imaginary part enters as j times the same matrix.
            out[:, :, 4 * (n - 1) + p] = 1j * dre
        return out


def parameter_names(n_elements: int = 8) -> tuple:
    """Names of the 5 (n - 1) calibration parameters, in the order of ``parameter_derivatives``.

    Parameters
    ----------
    n_elements : int
        Number of elements.
    """
    _check_int("n_elements", n_elements, 2)
    k = range(1, n_elements)
    pairs = [f"{p}-{p + 1}" for p in range(n_elements - 1)]
    # Relative element errors first, then the coupling parts.
    return tuple([f"log_gain[{i}]" for i in k] + [f"phase[{i}]" for i in k] + [f"position[{i}]" for i in k] + [f"Re c[{q}]" for q in pairs] + [f"Im c[{q}]" for q in pairs])


def model_from_parameters(eta, n_elements: int = 8, spacing_wavelengths: float = 0.5) -> ArrayModel:
    """The model with zero errors on element 0 and the relative errors eta on the others.

    Parameters
    ----------
    eta : array
        The 5 (n - 1) calibration parameters (module docstring).
    n_elements : int
        Number of elements.
    spacing_wavelengths : float
        Nominal spacing (wavelengths).
    """
    eta = np.asarray(eta, dtype=float)
    m = n_elements - 1
    if eta.shape != (5 * m,):
        raise ValueError(f"eta must hold {5 * m} values")
    # Element 0 is the reference: its log-gain, phase and position are zero.
    log_gain = np.concatenate([[0.0], eta[0:m]])
    phase = np.concatenate([[0.0], eta[m : 2 * m]])
    position = np.concatenate([[0.0], eta[2 * m : 3 * m]])
    # Coupling from its real and imaginary parts.
    coupling = eta[3 * m : 4 * m] + 1j * eta[4 * m : 5 * m]
    return ArrayModel(n_elements, spacing_wavelengths, tuple(log_gain), tuple(phase), tuple(position), tuple(coupling))


def relative_parameters(model: ArrayModel) -> np.ndarray:
    """The calibration parameters eta of a model: its errors relative to element 0 (absent errors count as zero).

    Parameters
    ----------
    model : ArrayModel
        Any model.
    """
    n = model.n_elements
    # Absent errors are zero.
    lg = np.zeros(n) if model.log_gain is None else np.asarray(model.log_gain)
    ph = np.zeros(n) if model.phase is None else np.asarray(model.phase)
    pos = np.zeros(n) if model.position is None else np.asarray(model.position)
    c = np.zeros(n - 1, dtype=complex) if model.coupling is None else np.asarray(model.coupling)
    # Gain, phase and position relative to element 0. Coupling is not affected by a common gain or shift.
    return np.concatenate([lg[1:] - lg[0], ph[1:] - ph[0], pos[1:] - pos[0], c.real, c.imag])


def reference_model(model: ArrayModel) -> ArrayModel:
    """The model rewritten with zero errors on element 0. Its steering vectors are the original ones times a
    scalar per angle (exp(-lg_0 - j ph_0 - j 2 pi delta_0 sin(theta))), so all projectors and bounds agree.

    Parameters
    ----------
    model : ArrayModel
        Any model.
    """
    return model_from_parameters(relative_parameters(model), model.n_elements, model.spacing_wavelengths)


@dataclass(frozen=True)
class ArrayErrorConfig:
    """Which error types are on, and the scale factor of their ranges (plan section 4.5).

    Parameters
    ----------
    gain, phase, position, coupling : bool
        Switch each error type on or off.
    scale : float
        Multiplies the ranges of all types that are on; the plan uses 0, 0.5, 1 and 2. Finite and >= 0.
    """

    gain: bool = False
    phase: bool = False
    position: bool = False
    coupling: bool = False
    scale: float = 1.0

    def __post_init__(self):
        """Validate the switches (real booleans) and the scale (finite, >= 0)."""
        for name in ("gain", "phase", "position", "coupling"):
            if not isinstance(getattr(self, name), (bool, np.bool_)):
                raise ValueError(f"{name} must be True or False")
        if isinstance(self.scale, bool) or not np.isfinite(self.scale) or self.scale < 0:
            raise ValueError("scale must be a finite number >= 0")


def draw_array_errors(config: ArrayErrorConfig, rng, n_elements: int = 8, spacing_wavelengths: float = 0.5) -> ArrayModel:
    """One array with random errors (plan section 4.5); every element is drawn, element 0 included.

    All four types are always drawn, in a fixed order, and the types that are off are then discarded. So
    switching one type on or off changes no other draw of the same generator. With every type off, or
    scale 0, the result is the ideal model.

    Distributions at scale s: gain uniform in dB of amplitude within +/-1 s dB; phase uniform within
    +/-10 s degrees; position uniform within +/-0.05 s wavelength; coupling amplitude uniform in
    [0, 0.178 s] with a uniform phase, one coefficient per neighbour pair.

    Parameters
    ----------
    config : ArrayErrorConfig
        The error types and the scale.
    rng : numpy.random.Generator
        The array-error stream.
    n_elements : int
        Number of elements.
    spacing_wavelengths : float
        Nominal spacing (wavelengths).
    """
    n = n_elements
    s = float(config.scale)
    # Fixed draw order, all types always: gain (dB), phase (deg), position, coupling amplitude, coupling phase.
    gain_db = rng.uniform(-GAIN_RANGE_DB, GAIN_RANGE_DB, n) * s
    phase_deg = rng.uniform(-PHASE_RANGE_DEG, PHASE_RANGE_DEG, n) * s
    position = rng.uniform(-POSITION_RANGE_WAVELENGTHS, POSITION_RANGE_WAVELENGTHS, n) * s
    c_amp = rng.uniform(0.0, COUPLING_MAX, n - 1) * s
    c_phase = rng.uniform(0.0, 2 * np.pi, n - 1)
    # Scale 0 means no errors at all, whatever is switched on.
    on = s > 0
    return ArrayModel(
        n,
        spacing_wavelengths,
        # dB of amplitude to neper.
        log_gain=tuple(gain_db * NEPER_PER_DB) if (on and config.gain) else None,
        phase=tuple(np.radians(phase_deg)) if (on and config.phase) else None,
        position=tuple(position) if (on and config.position) else None,
        coupling=tuple(c_amp * np.exp(1j * c_phase)) if (on and config.coupling) else None,
    )


def scale1_prior_std(n_elements: int = 8) -> np.ndarray:
    """Standard deviation of each calibration parameter under the scale-1 error distributions, per element.

    Uniform within +/-w has standard deviation w / sqrt(3). A coupling coefficient with amplitude uniform in
    [0, A] and a uniform phase has E|c|^2 = A^2 / 3, so each of its parts has standard deviation A / sqrt(6).

    Parameters
    ----------
    n_elements : int
        Number of elements.
    """
    m = n_elements - 1
    # Per-element standard deviations of the three element errors (neper, radian, wavelength).
    sd_gain = GAIN_RANGE_DB * NEPER_PER_DB / math.sqrt(3.0)
    sd_phase = math.radians(PHASE_RANGE_DEG) / math.sqrt(3.0)
    sd_pos = POSITION_RANGE_WAVELENGTHS / math.sqrt(3.0)
    # Each real or imaginary coupling part.
    sd_c = COUPLING_MAX / math.sqrt(6.0)
    return np.concatenate([np.full(m, sd_gain), np.full(m, sd_phase), np.full(m, sd_pos), np.full(2 * m, sd_c)])


def scale1_prior_covariance(n_elements: int = 8) -> np.ndarray:
    """Covariance Sigma_1 of the calibration parameters under the scale-1 error distributions (plan section 4.6).

    Element 0 has errors too, so the relative errors e_k - e_0 of one type have covariance
    sigma^2 (I + 1 1^T), sigma^2 being that type's per-element variance. The coupling parts are independent.

    Parameters
    ----------
    n_elements : int
        Number of elements.
    """
    m = n_elements - 1
    sd = scale1_prior_std(n_elements)
    cov = np.zeros((5 * m, 5 * m))
    # The three relative element-error blocks: sigma^2 (I + 1 1^T).
    for block in range(3):
        sl = slice(block * m, (block + 1) * m)
        cov[sl, sl] = sd[block * m] ** 2 * (np.eye(m) + np.ones((m, m)))
    # The coupling parts: independent, variance sd^2 each.
    idx = np.arange(3 * m, 5 * m)
    cov[idx, idx] = sd[idx] ** 2
    return cov

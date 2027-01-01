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
    """Steering vector(s): shape (n,) for a scalar angle, (n, m) for m angles.

    Parameters
    ----------
    n : int
        Number of elements.
    spacing_wavelengths : float
        Element spacing d, in wavelengths.
    theta_deg : float or array
        Arrival angle(s) from broadside (degrees).
    """
    # Angles in radians, always as a 1-D array.
    theta = np.radians(np.atleast_1d(np.asarray(theta_deg, dtype=float)))
    # Element index k as a column, so that it broadcasts against the angles.
    k = np.arange(n)[:, None]
    # Phase 2 pi d k sin(theta) at element k, for every angle (one column per angle).
    a = np.exp(1j * 2 * np.pi * spacing_wavelengths * k * np.sin(theta)[None, :])
    # A scalar angle gives a vector; an array of angles gives a matrix.
    return a[:, 0] if np.ndim(theta_deg) == 0 else a


def conventional_weights(n: int, spacing_wavelengths: float, theta0_deg: float, window: str | None = None) -> np.ndarray:
    """Delay-and-sum weights a(theta0) / N, optionally tapered by a window (lower sidelobes, wider beam).

    Parameters
    ----------
    n : int
        Number of elements.
    spacing_wavelengths : float
        Element spacing, in wavelengths.
    theta0_deg : float
        Steering angle (degrees).
    window : str, optional
        Amplitude taper name for scipy.signal.get_window.
    """
    # Phase-aligned weights for theta0; the response w^H a(theta0) is then 1.
    w = steering_vector(n, spacing_wavelengths, theta0_deg) / n
    # An optional amplitude taper, element by element.
    if window is not None:
        w = w * signal.get_window(window, n)
    return w


def array_response(weights, spacing_wavelengths: float, angles_deg) -> np.ndarray:
    """Complex response w^H a(theta) over a set of angles.

    Parameters
    ----------
    weights : array
        Element weights w (complex).
    spacing_wavelengths : float
        Element spacing, in wavelengths.
    angles_deg : array
        Angles (degrees).
    """
    # Weights as an array; the number of elements is their length.
    w = np.asarray(weights)
    # w^H a(theta) for every angle: conjugate the weights, then the inner product with each steering vector.
    return np.conj(w) @ steering_vector(len(w), spacing_wavelengths, angles_deg)


def pattern_db(weights, spacing_wavelengths: float, angles_deg) -> np.ndarray:
    """Power pattern in dB, normalized to its maximum.

    Parameters
    ----------
    weights : array
        Element weights.
    spacing_wavelengths : float
        Element spacing, in wavelengths.
    angles_deg : array
        Angles (degrees).
    """
    # Power response |w^H a(theta)|^2.
    p = np.abs(array_response(weights, spacing_wavelengths, angles_deg)) ** 2
    # Normalize to the peak and convert to dB; the floor of 1e-30 keeps exact nulls finite (-300 dB).
    return 10 * np.log10(np.maximum(p / p.max(), 1e-30))


def half_power_beamwidth_deg(angles_deg, pattern_db_values) -> float:
    """Width (deg) of the main lobe at -3 dB, by linear interpolation of the pattern around its peak.

    Parameters
    ----------
    angles_deg : array
        Increasing angles (degrees).
    pattern_db_values : array
        The pattern at those angles (dB).
    """
    # Inputs as float arrays.
    angles = np.asarray(angles_deg, dtype=float)
    p = np.asarray(pattern_db_values, dtype=float)
    # Index of the main-lobe peak.
    k = int(np.argmax(p))
    # Half-power level: 10 log10(2) = 3.0103 dB below the peak.
    level = p[k] - 3.0103

    def crossing(step):
        """Angle where the pattern crosses the level, walking from the peak in the direction of step (+1 or -1)."""
        # Walk while the next sample is still above the level.
        i = k
        while 0 <= i + step < p.size and p[i + step] > level:
            i += step
        # j is the first sample at or below the level.
        j = i + step
        # The pattern never falls below the level before the edge: use the last angle.
        if not 0 <= j < p.size:
            return angles[i]
        # Linear interpolation between samples i and j.
        t = (level - p[i]) / (p[j] - p[i])
        return angles[i] + t * (angles[j] - angles[i])

    # Distance between the right and the left crossing.
    return float(abs(crossing(+1) - crossing(-1)))


def sample_covariance(snapshots) -> np.ndarray:
    """R = X X^H / K for snapshots of shape (n_elements, n_snapshots).

    Parameters
    ----------
    snapshots : array
        Complex snapshots X, one column per time sample.
    """
    # Snapshots as an array.
    x = np.asarray(snapshots)
    # Average outer product over the K snapshots.
    return x @ x.conj().T / x.shape[1]


def forward_backward(r) -> np.ndarray:
    """Forward-backward averaged covariance 0.5 (R + J R* J); decorrelates coherent sources only together with spatial smoothing.

    Valid for an ideal, centro-symmetric array, whose steering vectors satisfy J a* = (phase) a.

    Parameters
    ----------
    r : array
        Covariance matrix (n x n).
    """
    # Covariance as an array.
    r = np.asarray(r)
    # Exchange matrix J: ones on the anti-diagonal, which reverses the element order.
    j = np.eye(r.shape[0])[::-1]
    # Average of R and its "backward" version: reversed element order and complex conjugate.
    return 0.5 * (r + j @ r.conj() @ j)


def spatial_smoothing(r, subarray: int) -> np.ndarray:
    """Average of the covariances of all contiguous subarrays of the given size (restores rank for coherent sources).

    Parameters
    ----------
    r : array
        Covariance matrix of the full array (n x n).
    subarray : int
        Subarray size, 1 <= subarray <= n.

    Returns
    -------
    The smoothed covariance, subarray x subarray.
    """
    # Covariance as an array, and the number of elements.
    r = np.asarray(r)
    n = r.shape[0]
    # The subarray must fit into the array.
    if not 1 <= subarray <= n:
        raise ValueError("subarray must be between 1 and the number of elements")
    # Number of shifted subarrays.
    count = n - subarray + 1
    # Average of the diagonal blocks, each a shifted subarray's covariance.
    return sum(r[i : i + subarray, i : i + subarray] for i in range(count)) / count


def bartlett_spectrum(r, spacing_wavelengths: float, angles_deg) -> np.ndarray:
    """Conventional (Bartlett) spatial spectrum a^H R a / N^2.

    Parameters
    ----------
    r : array
        Covariance matrix (n x n).
    spacing_wavelengths : float
        Element spacing, in wavelengths.
    angles_deg : array
        Search angles (degrees).

    Returns
    -------
    The power received by a beam steered to each angle (linear).
    """
    # Number of elements.
    n = r.shape[0]
    # Steering vectors of all search angles, one column per angle.
    a = steering_vector(n, spacing_wavelengths, angles_deg)
    # a^H R a for each column at once; divided by N^2, the power out of the weights a / N.
    return np.real(np.einsum("im,ij,jm->m", a.conj(), r, a)) / n**2


def mvdr_spectrum(r, spacing_wavelengths: float, angles_deg, loading: float = 0.0) -> np.ndarray:
    """Capon (MVDR) spatial spectrum 1 / (a^H R^-1 a), with optional diagonal loading (relative to trace / N).

    Parameters
    ----------
    r : array
        Covariance matrix (n x n).
    spacing_wavelengths : float
        Element spacing, in wavelengths.
    angles_deg : array
        Search angles (degrees).
    loading : float
        Diagonal loading, as a fraction of the mean diagonal power trace(R) / N.
    """
    # Number of elements.
    n = r.shape[0]
    # Loaded covariance R + delta I, with delta = loading * trace(R) / N.
    rl = r + loading * np.trace(r).real / n * np.eye(n)
    # Steering vectors of all search angles.
    a = steering_vector(n, spacing_wavelengths, angles_deg)
    # R^-1 a for every angle, by solving instead of inverting.
    sol = np.linalg.solve(rl, a)
    # 1 / (a^H R^-1 a): the output power of the MVDR beamformer steered to each angle.
    return 1.0 / np.real(np.einsum("im,im->m", a.conj(), sol))


def _check_ideal_model(model, n: int, spacing_wavelengths: float) -> None:
    """Raise ValueError unless an ideal array model has n elements and the given spacing.

    Parameters
    ----------
    model : ArrayModel
        An ideal model (no errors).
    n : int
        Number of elements of the data.
    spacing_wavelengths : float
        Spacing passed to the function (wavelengths).
    """
    # With no errors, the original code path runs with n and the spacing argument; the model must match them.
    if model.n_elements != n or model.spacing_wavelengths != spacing_wavelengths:
        raise ValueError("the ideal array model does not match the number of elements or the spacing")


def _model_steering(model, n: int, angles_deg) -> np.ndarray:
    """Steering matrix (n, m) of an array model (anything with ``n_elements`` and ``steering``), after checking its size.

    Parameters
    ----------
    model : ArrayModel or compatible
        The array model.
    n : int
        Number of elements the caller expects.
    angles_deg : float or array
        Angles (degrees).
    """
    # The model must describe the same number of elements as the data.
    if model.n_elements != n:
        raise ValueError(f"the array model has {model.n_elements} elements, the data {n}")
    # Always a matrix: one column per angle.
    return model.steering(np.atleast_1d(np.asarray(angles_deg, dtype=float)))


def music_spectrum(r, spacing_wavelengths: float, angles_deg, n_sources: int, model=None) -> np.ndarray:
    """MUSIC pseudo-spectrum 1 / ||E_n^H a||^2 using the n - n_sources smallest-eigenvalue eigenvectors.

    With an array model that has errors, the steering vectors come from the model and their norms may differ
    across angles, so the spectrum is normalized: 1 / (n ||E_n^H a||^2 / ||a||^2) (the factor n keeps the
    scale of the ideal case). Without a model, or with an ideal model, the result is exactly the original one.

    Parameters
    ----------
    r : array
        Covariance matrix (n x n).
    spacing_wavelengths : float
        Element spacing, in wavelengths (ignored when a model with errors is given).
    angles_deg : array
        Search angles (degrees).
    n_sources : int
        Number of sources, 1 <= n_sources < n.
    model : radar_sim.array_model.ArrayModel, optional
        Array model for the steering vectors.
    """
    # A model with errors takes the normalized path; otherwise the original code below runs unchanged.
    if model is not None:
        if not model.is_ideal:
            return _music_spectrum_model(r, angles_deg, n_sources, model)
        # An ideal model must agree with the explicit array description.
        _check_ideal_model(model, np.asarray(r).shape[0], spacing_wavelengths)
    # Number of elements.
    n = r.shape[0]
    # The noise subspace needs at least one dimension.
    if not 1 <= n_sources < n:
        raise ValueError("n_sources must be between 1 and n_elements - 1")
    # Eigen-decomposition of the Hermitian covariance; eigh returns eigenvalues in ascending order.
    _, vecs = np.linalg.eigh(r)
    # Noise subspace: the eigenvectors of the n - n_sources smallest eigenvalues (the first columns).
    noise = vecs[:, : n - n_sources]
    # Steering vectors of all search angles.
    a = steering_vector(n, spacing_wavelengths, angles_deg)
    # Projection of each steering vector onto the noise subspace.
    proj = noise.conj().T @ a
    # Large where a(theta) is nearly orthogonal to the noise subspace; the floor avoids division by zero.
    return 1.0 / np.maximum(np.sum(np.abs(proj) ** 2, axis=0), 1e-18)


def _music_spectrum_model(r, angles_deg, n_sources: int, model) -> np.ndarray:
    """MUSIC pseudo-spectrum with an array model that has errors: ||a||^2 / (n ||E_n^H a||^2) (see music_spectrum).

    Parameters
    ----------
    r : array
        Covariance matrix (n x n).
    angles_deg : array
        Search angles (degrees).
    n_sources : int
        Number of sources, 1 <= n_sources < n.
    model : ArrayModel or compatible
        Array model with errors.
    """
    n = r.shape[0]
    # The same validity rule as the ideal path.
    if not 1 <= n_sources < n:
        raise ValueError("n_sources must be between 1 and n_elements - 1")
    # Noise subspace: eigenvectors of the n - n_sources smallest eigenvalues (eigh sorts them ascending).
    _, vecs = np.linalg.eigh(r)
    noise_sub = vecs[:, : n - n_sources]
    # Model steering vectors, one column per search angle.
    a = _model_steering(model, n, angles_deg)
    # Energy of each steering vector in the noise subspace, relative to its own energy.
    null = np.sum(np.abs(noise_sub.conj().T @ a) ** 2, axis=0) / np.sum(np.abs(a) ** 2, axis=0)
    # Inverse null spectrum, on the scale of the ideal case (where ||a||^2 = n); the floor avoids division by zero.
    return 1.0 / np.maximum(null * n, 1e-18)


def mvdr_weights(r, a, loading: float = 0.0) -> np.ndarray:
    """Minimum-variance distortionless-response weights R^-1 a / (a^H R^-1 a).

    Parameters
    ----------
    r : array
        Covariance matrix (n x n).
    a : array
        Steering vector of the look direction (n,).
    loading : float
        Diagonal loading, as a fraction of trace(R) / N.
    """
    # Number of elements.
    n = r.shape[0]
    # Loaded covariance, as in mvdr_spectrum.
    rl = r + loading * np.trace(r).real / n * np.eye(n)
    # R^-1 a.
    sol = np.linalg.solve(rl, a)
    # Normalize so that w^H a = 1 (distortionless in the look direction).
    return sol / (a.conj() @ sol)


def pick_peaks(spectrum, angles_deg, n_peaks: int, wrap: bool = False) -> np.ndarray:
    """Angles of the n_peaks highest local maxima, sorted by angle (fewer if there are not enough peaks).

    Interior maxima are those of scipy.signal.find_peaks. The two ends of the grid count too (audit B4):
    an end is a maximum when it is above its one neighbour. With wrap, the first and last angles are the
    same direction, for example -90 and +90 degrees at half-wavelength spacing on an ideal array: they
    count as one point, reported at the first angle, whose neighbours are the second and the
    second-to-last points. Without wrap, a source at endfire on such a grid is seen at both ends.

    Parameters
    ----------
    spectrum : array
        Spectrum values on the angle grid.
    angles_deg : array
        The angle grid (degrees).
    n_peaks : int
        Maximum number of peaks to return.
    wrap : bool
        True when the first and last angles of the grid are the same direction.
    """
    # Spectrum values as an array.
    v = np.asarray(spectrum)
    # Indices of all interior local maxima (find_peaks needs a neighbor on each side).
    idx, _ = signal.find_peaks(v)
    # The ends are candidates too (audit B4).
    ends = []
    if wrap and v.size >= 3:
        # One point for both ends; its neighbours are the second point and the one before the last.
        if v[0] > v[1] and v[0] > v[-2]:
            ends.append(0)
    elif not wrap and v.size >= 2:
        # Each end has one neighbour.
        if v[0] > v[1]:
            ends.append(0)
        if v[-1] > v[-2]:
            ends.append(v.size - 1)
    # Only when an end is a maximum does the list change, so interior results stay as they were.
    if ends:
        idx = np.concatenate([idx, np.array(ends, dtype=idx.dtype)])
    # Keep the n_peaks highest of them.
    idx = idx[np.argsort(v[idx])[::-1][:n_peaks]]
    # Their angles, in increasing order.
    return np.sort(np.asarray(angles_deg)[idx])


def simulate_snapshots(n: int, spacing_wavelengths: float, angles_deg, source_power, noise_power: float, n_snapshots: int, rng=None, coherent: bool = False, model=None) -> np.ndarray:
    """Snapshots (n_elements, n_snapshots): complex Gaussian sources at the given angles plus white noise.

    source_power: per-source power (scalar or array). coherent=True makes every source a scaled copy of the
    first one (fully correlated), which defeats MUSIC / MVDR without smoothing. With an array model the
    steering vectors come from the model; the random draws are the same, so an ideal model (or none)
    gives exactly the original snapshots.

    Parameters
    ----------
    n : int
        Number of elements.
    spacing_wavelengths : float
        Element spacing, in wavelengths.
    angles_deg : float or array
        Source angles (degrees).
    source_power : float or array
        Power of each source (linear).
    noise_power : float
        Noise power per element (linear).
    n_snapshots : int
        Number of snapshots.
    rng : numpy.random.Generator, optional
        Generator; a fixed seed (0) when omitted.
    coherent : bool
        Fully correlated sources (copies of the first source's signal).
    model : radar_sim.array_model.ArrayModel, optional
        The true array; None (or an ideal model) is the ideal array.
    """
    # Generator: the caller's, or a fixed seed for reproducibility.
    rng = rng if rng is not None else np.random.default_rng(0)
    # Source angles as a 1-D array.
    angles = np.atleast_1d(np.asarray(angles_deg, dtype=float))
    # One power per source (a scalar is repeated).
    p = np.broadcast_to(np.asarray(source_power, dtype=float), angles.shape)
    # An ideal model must match n and the spacing; the original steering below is then used.
    if model is not None and model.is_ideal:
        _check_ideal_model(model, n, spacing_wavelengths)
    # Steering matrix A: one column per source.
    a = steering_vector(n, spacing_wavelengths, angles)
    # A model with errors replaces it with its own steering vectors.
    if model is not None and not model.is_ideal:
        a = _model_steering(model, n, angles)
    # Unit-power complex Gaussian signals, one row per source.
    base = (rng.normal(size=(angles.size, n_snapshots)) + 1j * rng.normal(size=(angles.size, n_snapshots))) / np.sqrt(2)
    # Scale each row to its power. Coherent: every row repeats the first source's signal.
    s = np.sqrt(p)[:, None] * (np.repeat(base[:1], angles.size, axis=0) if coherent else base)
    # White complex Gaussian noise of power noise_power per element (half in each part).
    noise = np.sqrt(noise_power / 2) * (rng.normal(size=(n, n_snapshots)) + 1j * rng.normal(size=(n, n_snapshots)))
    # Snapshots X = A S + N.
    return a @ s + noise


def stochastic_crb(n: int, spacing_wavelengths: float, angles_deg, source_power, noise_power: float, n_snapshots: int, model=None) -> np.ndarray:
    """Stochastic (unconditional) Cramer-Rao bound on the DOA estimates, in rad^2 (Stoica and Nehorai, 1989).

    CRB = sigma^2 / (2 K) * { Re[ (D^H P_A^perp D) .* (P A^H R^-1 A P)^T ] }^-1 for K snapshots of
    Gaussian sources with covariance P = diag(source_power); D holds da/dtheta. The source covariance
    and the noise power are unknown nuisance parameters. With an array model that has errors, A and D
    come from the model (the errors are known); without one, or with an ideal model, the result is
    exactly the original one.

    Parameters
    ----------
    n : int
        Number of elements.
    spacing_wavelengths : float
        Element spacing, in wavelengths.
    angles_deg : float or array
        True source angles (degrees).
    source_power : float or array
        Power of each (uncorrelated) source (linear).
    noise_power : float
        Noise power per element (linear).
    n_snapshots : int
        Number of snapshots K.
    model : radar_sim.array_model.ArrayModel, optional
        The (known) array; None (or an ideal model) is the ideal array.

    Returns
    -------
    The bound on the variance of each angle estimate, in rad^2.
    """
    # True angles in degrees and radians.
    angles = np.atleast_1d(np.asarray(angles_deg, dtype=float))
    th = np.radians(angles)
    # Source covariance P: uncorrelated sources, so diagonal.
    p = np.diag(np.broadcast_to(np.asarray(source_power, dtype=float), angles.shape))
    # An ideal model must match n and the spacing; the original steering below is then used.
    if model is not None and model.is_ideal:
        _check_ideal_model(model, n, spacing_wavelengths)
    # Steering matrix A.
    a = steering_vector(n, spacing_wavelengths, angles)
    # Element index as a column.
    k = np.arange(n)[:, None]
    # D = dA/dtheta: the derivative of exp(j 2 pi d k sin(theta)) is j 2 pi d k cos(theta) times the element.
    d = 1j * 2 * np.pi * spacing_wavelengths * k * np.cos(th)[None, :] * a
    # A model with errors replaces A and D with its own steering vectors and their derivatives (per radian).
    if model is not None and not model.is_ideal:
        a = _model_steering(model, n, angles)
        d = model.steering_derivative(angles)
    # Model covariance R = A P A^H + sigma^2 I.
    r = a @ p @ a.conj().T + noise_power * np.eye(n)
    # Projector onto the complement of the columns of A.
    proj_perp = np.eye(n) - a @ np.linalg.solve(a.conj().T @ a, a.conj().T)
    # D^H P_A^perp D.
    h = d.conj().T @ proj_perp @ d
    # P A^H R^-1 A P.
    g = p @ a.conj().T @ np.linalg.solve(r, a) @ p
    # Element-wise product, real part: the (scaled) Fisher information of the angles.
    fisher = np.real(h * g.T)
    # Variances: the diagonal of the inverse, scaled by sigma^2 / (2 K).
    return np.diag(noise_power / (2.0 * n_snapshots) * np.linalg.inv(fisher))


def music_doa_single(r, spacing_wavelengths: float, coarse_step_deg: float = 0.2, fine_halfwidth_deg: float = 0.5, fine_step_deg: float = 0.005, model=None) -> float:
    """Single-source MUSIC angle estimate (deg) with a global coarse search followed by a fine local search.

    Searching the whole field of view (-90 .. +90) keeps gross errors (outliers) possible, which is what
    produces MUSIC's threshold effect at low SNR; the fine step removes grid quantization at high SNR.
    With an array model, the spectrum uses the model. The fine grid is always kept inside [-90, +90]
    (audit finding B5), so no estimate leaves the field of view, with or without a model; an ideal model
    therefore gives exactly the result of model=None (D1 audit A3).

    Parameters
    ----------
    r : array
        Covariance matrix (n x n).
    spacing_wavelengths : float
        Element spacing, in wavelengths.
    coarse_step_deg : float
        Step of the global grid (degrees).
    fine_halfwidth_deg, fine_step_deg : float
        Half-width and step of the local grid around the coarse peak (degrees).
    model : radar_sim.array_model.ArrayModel, optional
        Array model for the steering vectors.
    """
    # Global grid over the whole field of view, endpoints included.
    coarse = np.arange(-90.0, 90.0 + coarse_step_deg / 2, coarse_step_deg)
    # Best point of the global grid.
    peak = coarse[int(np.argmax(music_spectrum(r, spacing_wavelengths, coarse, 1, model=model)))]
    # Fine grid around it.
    fine = np.arange(peak - fine_halfwidth_deg, peak + fine_halfwidth_deg + fine_step_deg / 2, fine_step_deg)
    # Keep the fine grid inside the field of view, so no estimate leaves [-90, +90] (audit B5).
    fine = fine[(fine >= -90.0) & (fine <= 90.0)]
    # Best point of the fine grid: the estimate.
    return float(fine[int(np.argmax(music_spectrum(r, spacing_wavelengths, fine, 1, model=model)))])

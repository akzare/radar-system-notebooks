"""Tests of radar_sim.calibration: the two fits, the conditioning report and the calibration-limited bound.

References (plan sections 4.6 and 4.7): numerical derivatives, the known errors of noise-free data, the
first-order null direction at zero coupling, the singular value decomposition, a linear-Gaussian closed form,
Monte Carlo statistics, and the known-array bound stochastic_crb.
"""

import numpy as np
import pytest

from radar_sim import array as ar
from radar_sim import array_model as am
from radar_sim import calibration as cb

N, D = 8, 0.5
STD = am.scale1_prior_std(N)


def _model(seed, coupling_amplitude=None, **types):
    """A drawn scale-1 model (all four types unless named); coupling_amplitude fixes every |c| (phases kept)."""
    kinds = types or {"gain": True, "phase": True, "position": True, "coupling": True}
    m = am.draw_array_errors(am.ArrayErrorConfig(**kinds), np.random.default_rng(seed))
    if coupling_amplitude is None:
        return m
    phases = np.random.default_rng(seed + 1000).uniform(0, 2 * np.pi, N - 1)
    return am.ArrayModel(N, D, m.log_gain, m.phase, m.position, tuple(coupling_amplitude * np.exp(1j * phases)))


def _scaled_jacobian_at_truth(model):
    """Real data Jacobian at the true parameters of noise-free captures, columns scaled by the prior std."""
    v, _, _ = cb.principal_components(cb.exact_calibration(model))
    res, jac = cb.calibration_residuals(cb.true_parameters(model), v, cb.CALIBRATION_ANGLES_DEG)
    _, j = cb._stack(res, jac, np.ones(3))
    return j * STD[None, :]


def _gain(js, direction_physical):
    """How strongly the scaled Jacobian maps a physical direction, relative to its largest singular value."""
    z = np.asarray(direction_physical) / STD
    z = z / np.linalg.norm(z)
    return np.linalg.norm(js @ z) / np.linalg.svd(js, compute_uv=False)[0]


def _stated_null_direction():
    """Plan section 4.6: Re c on pairs 0-1, 2-3, 4-5, 6-7 rises by 1; positions of elements 1, 3, 5, 7 by sinc."""
    u = np.sin(np.radians(40.0))
    n = np.zeros(35)
    for k in (1, 3, 5, 7):
        # Position of element k is parameter 14 + (k - 1).
        n[14 + k - 1] = np.sin(np.pi * u) / (np.pi * u)
    for p in (0, 2, 4, 6):
        # Re c of the pair (p, p + 1) is parameter 21 + p.
        n[21 + p] = 1.0
    return n


def test_residual_jacobian_matches_numerical_derivatives():
    # Noisy eigenvectors and a random parameter point: the analytic Jacobian against central differences.
    cal = cb.simulate_calibration(_model(1), np.random.default_rng(2))
    v, _, _ = cb.principal_components(cal)
    eta = np.random.default_rng(3).normal(size=35) * STD
    _, jac = cb.calibration_residuals(eta, v, cal.angles_deg)
    h = 1e-7
    for m in range(35):
        e = np.zeros(35)
        e[m] = h
        num = (cb.calibration_residuals(eta + e, v, cal.angles_deg)[0] - cb.calibration_residuals(eta - e, v, cal.angles_deg)[0]) / (2 * h)
        assert np.allclose(jac[:, :, m], num, rtol=0, atol=1e-7), am.parameter_names()[m]


def test_calibration_captures_have_the_stated_angles_and_snr():
    # Plan section 2.3 and the audit of generated data (section 4.8): 20 dB per element, -40/0/+40 degrees.
    assert cb.CALIBRATION_ANGLES_DEG == (-40.0, 0.0, 40.0) and cb.CALIBRATION_SNR_DB == 20.0 and cb.CALIBRATION_SNAPSHOTS == 100
    model = _model(4)
    cal = cb.simulate_calibration(model, np.random.default_rng(5), n_snapshots=20000)
    v, l1, s2 = cb.principal_components(cal)
    a = model.steering(np.array(cal.angles_deg))
    for i in range(3):
        # The principal eigenvector is the true steering direction.
        assert abs(np.vdot(a[:, i], v[i])) / np.linalg.norm(a[:, i]) > 1 - 1e-3
        # Signal eigenvalue p ||a||^2 with p = 100 sigma^2, and the noise power 1.
        assert abs((l1[i] - s2[i]) / (100.0 * np.linalg.norm(a[:, i]) ** 2) - 1) < 0.03
        assert abs(s2[i] - 1.0) < 0.03
    assert cb.simulate_calibration(model, np.random.default_rng(5)).n_snapshots == 100


def test_noise_weight_gives_seven_times_s2_after_phase_alignment():
    # Monte Carlo (plan section 4.6, corrected 2026-12-31): E||v_hat - v||^2 = 7 s^2, not 8 s^2.
    model = _model(6)
    rng = np.random.default_rng(7)
    v_true = model.steering(0.0) / np.linalg.norm(model.steering(0.0))
    err, s2 = [], []
    for _ in range(2000):
        cal = cb.simulate_calibration(model, rng, angles_deg=(0.0,))
        v = cb.principal_components(cal)[0][0]
        # Phase alignment: rotate v_hat onto v.
        v = v * np.exp(-1j * np.angle(np.vdot(v_true, v)))
        err.append(np.linalg.norm(v - v_true) ** 2)
        s2.append(cb.noise_weights(cal)[0])
    assert abs(np.mean(err) / (7 * np.mean(s2)) - 1) < 0.04


def test_plain_fit_recovers_identifiable_errors_from_noise_free_data():
    # All four types on, every coupling amplitude 0.178: identifiable (plan section 4.6), so exact recovery.
    model = _model(8, coupling_amplitude=am.COUPLING_MAX)
    fit = cb.fit_plain(cb.exact_calibration(model))
    assert fit.success
    assert np.max(np.abs((np.array(fit.eta) - cb.true_parameters(model)) / STD)) < 1e-6
    assert fit.report.condition_number < 1e3


def test_zero_coupling_without_position_errors_has_the_stated_null_direction():
    # Gain and phase errors only: the first-order direction of plan section 4.6 is exactly null.
    model = _model(9, gain=True, phase=True)
    js = _scaled_jacobian_at_truth(model)
    stated = _stated_null_direction()
    assert _gain(js, stated) < cb.NULL_THRESHOLD
    # The report lists it: one listed direction is parallel to it (scaled coordinates).
    z = stated / STD
    z = z / np.linalg.norm(z)
    report = cb.conditioning_report(js / STD[None, :], STD)
    assert any(abs(np.dot(nd.scaled, z)) > 1 - 1e-6 and nd.relative_singular_value < cb.NULL_THRESHOLD for nd in report.null_directions)
    # The plain fit still reproduces the noise-free data.
    assert cb.fit_plain(cb.exact_calibration(model)).objective < 1e-20


def test_zero_coupling_with_position_errors_reports_the_actual_null_direction():
    # With position errors the fit stays singular, but along another direction (correction of 2026-12-31).
    model = _model(10, gain=True, phase=True, position=True)
    js = _scaled_jacobian_at_truth(model)
    report = cb.conditioning_report(js / STD[None, :], STD)
    rel = np.array(report.singular_values) / report.singular_values[0]
    assert np.sum(rel < cb.NULL_THRESHOLD) == 1
    null = [nd for nd in report.null_directions if nd.relative_singular_value < cb.NULL_THRESHOLD]
    assert len(null) == 1
    # The listed direction is null; the stated one is not (about 0.06 in the plan's probe).
    assert _gain(js, null[0].physical) < cb.NULL_THRESHOLD
    assert _gain(js, _stated_null_direction()) > 1e-3


def test_regularized_least_squares_equals_the_closed_form_for_a_linear_problem():
    # f(x) = A x - b, prior C: the minimizer of ||f||^2 + x^T C^-1 x / 2 is (2 A^T A + C^-1)^-1 2 A^T b.
    rng = np.random.default_rng(11)
    a = rng.normal(size=(12, 5))
    b = rng.normal(size=12)
    l = rng.normal(size=(5, 5))
    c = l @ l.T + 0.5 * np.eye(5)
    x, _, _, ok = cb.weighted_least_squares(lambda x: (a @ x - b, a), 5, prior_cov=c)
    assert ok and np.allclose(x, np.linalg.solve(2 * a.T @ a + np.linalg.inv(c), 2 * a.T @ b), rtol=1e-8, atol=1e-10)
    # Without a prior: ordinary least squares.
    x0, _, _, _ = cb.weighted_least_squares(lambda x: (a @ x - b, a), 5)
    assert np.allclose(x0, np.linalg.lstsq(a, b, rcond=None)[0], rtol=1e-8, atol=1e-10)


def test_the_fits_use_the_trust_region_solver(monkeypatch):
    # SciPy's 'lm' gave plain fits that changed with the process's earlier work (CHANGELOG, d2-v2); a run cannot
    # show that reliably, because 'lm' drifted only now and then, so the solver choice itself is pinned here.
    real = cb.optimize.least_squares
    seen = []

    def recording(*args, **kwargs):
        """least_squares, with its method recorded."""
        seen.append(kwargs.get("method"))
        return real(*args, **kwargs)

    monkeypatch.setattr(cb.optimize, "least_squares", recording)
    cb.weighted_least_squares(lambda x: (x - 1.0, np.eye(3)), 3)
    assert seen == ["trf"]


def test_regularized_fit_is_well_conditioned_at_zero_coupling():
    # The prior pins the null direction: the fit's whole objective is regular even where the data are singular.
    model = _model(12, gain=True, phase=True)
    cal = cb.simulate_calibration(model, np.random.default_rng(13))
    fit = cb.fit_regularized(cal, am.scale1_prior_covariance(), cb.noise_weights(cal))
    assert fit.success and fit.report.condition_number < 1e6
    # The data part alone is far worse conditioned than the whole objective.
    assert fit.data_report.condition_number > 10 * fit.report.condition_number


def _numeric_fisher(model, angles, power, noise, k, prior, cal_power, cal_snapshots):
    """Independent reference for calibration_limited_fisher: numerical dR, then N Re tr(R^-1 dR R^-1 dR)."""
    nk = len(angles)
    eta0 = am.relative_parameters(model)

    def covariances(phi):
        """Trial and capture covariances for the parameter vector phi (layout of calibration_limited_fisher)."""
        th = np.degrees(phi[:nk])
        m = am.model_from_parameters(phi[nk : nk + 35])
        q = phi[nk + 35 :]
        p = np.diag(q[:nk]).astype(complex)
        p[0, 1] = q[nk] + 1j * q[nk + 1]
        p[1, 0] = np.conj(p[0, 1])
        a = m.steering(th)
        out = [a @ p @ a.conj().T + q[nk + 2] * np.eye(N)]
        ac = m.steering(np.array(cb.CALIBRATION_ANGLES_DEG))
        for c in range(3):
            pc, sc = q[nk + 3 + 2 * c], q[nk + 4 + 2 * c]
            out.append(pc * np.outer(ac[:, c], ac[:, c].conj()) + sc * np.eye(N))
        return out

    phi0 = np.concatenate([np.radians(angles), eta0, power, [0.0, 0.0], [noise], np.tile([cal_power, 1.0], 3)])
    r0 = covariances(phi0)
    h = 1e-6
    derivs = []
    for i in range(phi0.size):
        e = np.zeros(phi0.size)
        e[i] = h
        rp, rm = covariances(phi0 + e), covariances(phi0 - e)
        derivs.append([(x - y) / (2 * h) for x, y in zip(rp, rm)])
    total = np.zeros((phi0.size, phi0.size))
    for s, n_snap in enumerate([k, cal_snapshots, cal_snapshots, cal_snapshots]):
        ri = np.linalg.inv(r0[s])
        for i in range(phi0.size):
            for j in range(phi0.size):
                total[i, j] += n_snap * np.real(np.trace(ri @ derivs[i][s] @ ri @ derivs[j][s]))
    total[nk : nk + 35, nk : nk + 35] += np.linalg.inv(prior)
    return total


def test_calibration_limited_fisher_matches_numerical_derivatives():
    # Two trial sources; every Fisher term from numerical derivatives of the covariances.
    model = am.reference_model(_model(14))
    prior = am.scale1_prior_covariance()
    angles, power = [-15.0, 35.0], [10.0, 4.0]
    got, names = cb.calibration_limited_fisher(model, angles, power, 1.0, 100, prior)
    want = _numeric_fisher(model, angles, power, 1.0, 100, prior, 100.0, 100)
    assert len(names) == got.shape[0] == want.shape[0]
    assert np.allclose(got, want, rtol=1e-5, atol=1e-6 * np.max(np.abs(want)))


def test_bound_tends_to_the_known_array_bound_with_perfect_calibration():
    # Identifiable case, element-0 errors present: very many calibration snapshots make the errors known.
    model = _model(15, coupling_amplitude=am.COUPLING_MAX)
    angles, power = [-10.0, 30.0], [10.0, 5.0]
    crb_deg2 = ar.stochastic_crb(N, D, angles, power, 1.0, 100, model=model) * np.degrees(1.0) ** 2
    bound = cb.calibration_limited_crb(model, angles, power, 1.0, 100, am.scale1_prior_covariance(), cal_snapshots=1e10)
    assert np.allclose(bound, crb_deg2, rtol=1e-3)


@pytest.mark.parametrize("seed, types", [(16, {}), (17, {"gain": True, "phase": True, "position": True})])
def test_bound_is_never_below_the_known_array_bound(seed, types):
    # Unknown nuisance parameters can only raise a bound (Schur complement).
    model = _model(seed, **types)
    prior = am.scale1_prior_covariance()
    for angles, power in (([20.0], [10.0]), ([-30.0, 5.0], [10.0, 3.0])):
        crb_deg2 = ar.stochastic_crb(N, D, angles, power, 1.0, 100, model=model) * np.degrees(1.0) ** 2
        bound = cb.calibration_limited_crb(model, angles, power, 1.0, 100, prior)
        assert np.all(bound >= crb_deg2 * (1 - 1e-9))


def test_invalid_calibration_inputs_raise():
    with pytest.raises(ValueError):
        cb.CalibrationData((0.0, 40.0), np.zeros((1, N, N)), 100)
    with pytest.raises(ValueError):
        cb.CalibrationData((0.0,), np.zeros((1, N, N)), True)
    cal = cb.exact_calibration(_model(18))
    with pytest.raises(ValueError):
        cb.fit_regularized(cal, am.scale1_prior_covariance(), [1.0, 1.0])

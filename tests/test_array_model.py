"""Tests of radar_sim.array_model: the steering vectors, their derivatives, the error draws and the scale-1 prior.

Each test compares with an independent reference: the original ideal steering function, a direct element-by-element
formula, numerical derivatives, or Monte Carlo statistics of the error draws.
"""

import numpy as np
import pytest

from radar_sim import array as ar
from radar_sim import array_model as am

N, D = 8, 0.5
ANGLES = np.array([-75.0, -40.0, -3.0, 0.0, 12.5, 40.0, 88.0])


def _errors_model(seed=0, scale=1.0, **types):
    """A model with the requested error types on (all four by default), drawn from a seeded generator."""
    cfg = am.ArrayErrorConfig(**({"gain": True, "phase": True, "position": True, "coupling": True} if not types else types), scale=scale)
    return am.draw_array_errors(cfg, np.random.default_rng(seed))


def test_the_ideal_model_returns_exactly_the_original_steering_vectors():
    # Bit identity (plan section 2.2 item 2): the ideal model must reuse steering_vector itself.
    ideal = am.ArrayModel(N, D)
    assert ideal.is_ideal
    assert np.array_equal(ideal.steering(ANGLES), ar.steering_vector(N, D, ANGLES))
    assert np.array_equal(ideal.steering(17.0), ar.steering_vector(N, D, 17.0))
    # A draw with every type off, or with scale 0, is the ideal model too.
    assert am.draw_array_errors(am.ArrayErrorConfig(), np.random.default_rng(1)).is_ideal
    assert _errors_model(scale=0.0).is_ideal


def test_steering_with_errors_matches_a_direct_element_by_element_formula():
    # Independent reference: a_k = g_k (a0_k + c_(k-1) a0_(k-1) + c_k a0_(k+1)) with a0 at the perturbed positions.
    model = _errors_model(3)
    g = np.exp(np.array(model.log_gain) + 1j * np.array(model.phase))
    c = np.array(model.coupling)
    for theta in ANGLES:
        u = np.sin(np.radians(theta))
        a0 = [np.exp(1j * 2 * np.pi * (k * D + model.position[k]) * u) for k in range(N)]
        want = []
        for k in range(N):
            v = a0[k]
            if k > 0:
                v += c[k - 1] * a0[k - 1]
            if k < N - 1:
                v += c[k] * a0[k + 1]
            want.append(g[k] * v)
        assert np.allclose(model.steering(theta), want, atol=1e-13)
    # The coupling matrix is symmetric (reciprocal) and tridiagonal.
    cm = model.coupling_matrix()
    assert np.array_equal(cm, cm.T) and np.allclose(np.triu(cm, 2), 0)


def test_angle_and_parameter_derivatives_match_numerical_derivatives():
    # Central differences of the steering vectors are the reference for both analytic derivatives.
    model = am.reference_model(_errors_model(5))
    eta = am.relative_parameters(model)
    h_deg = 1e-5
    num = (model.steering(ANGLES + h_deg) - model.steering(ANGLES - h_deg)) / (2 * np.radians(h_deg))
    assert np.allclose(model.steering_derivative(ANGLES), num, rtol=0, atol=1e-7)
    analytic = model.parameter_derivatives(ANGLES)
    h = 1e-7
    for m in range(eta.size):
        e = np.zeros_like(eta)
        e[m] = h
        numm = (am.model_from_parameters(eta + e).steering(ANGLES) - am.model_from_parameters(eta - e).steering(ANGLES)) / (2 * h)
        assert np.allclose(analytic[:, :, m], numm, rtol=0, atol=1e-7), am.parameter_names()[m]


def test_reference_model_changes_each_steering_vector_by_one_scalar_only():
    # Errors common to all elements change no direction: the reference model differs by one factor per angle.
    model = _errors_model(7)
    ref = am.reference_model(model)
    ratio = model.steering(ANGLES) / ref.steering(ANGLES)
    assert np.allclose(ratio, ratio[0:1, :], atol=1e-12)
    # Element 0 of the reference has no errors, and the parameters round-trip.
    assert ref.log_gain[0] == 0.0 and ref.phase[0] == 0.0 and ref.position[0] == 0.0
    eta = np.random.default_rng(2).normal(size=35) * 0.05
    assert np.allclose(am.relative_parameters(am.model_from_parameters(eta)), eta, atol=1e-15)
    assert len(am.parameter_names()) == 35


def test_switching_one_error_type_changes_no_other_draw():
    # Plan section 4.5: the types are always drawn in a fixed order, so toggles leave the other values unchanged.
    full = _errors_model(11)
    no_coupling = _errors_model(11, gain=True, phase=True, position=True, coupling=False)
    only_phase = _errors_model(11, phase=True)
    assert no_coupling.log_gain == full.log_gain and no_coupling.position == full.position and no_coupling.coupling is None
    assert only_phase.phase == full.phase and only_phase.log_gain is None and only_phase.position is None


def test_error_draws_have_the_ranges_and_variances_of_section_4_5():
    # Many arrays at scale 2: the ranges double and the variances follow the uniform distributions.
    rng = np.random.default_rng(12)
    cfg = am.ArrayErrorConfig(gain=True, phase=True, position=True, coupling=True, scale=2.0)
    draws = [am.draw_array_errors(cfg, rng) for _ in range(3000)]
    gain_db = 20 * np.log10(np.abs(np.array([m.gains() for m in draws])))
    phase_deg = np.degrees(np.array([m.phase for m in draws]))
    pos = np.array([m.position for m in draws])
    c = np.array([m.coupling for m in draws])
    # Ranges: within +/- s times the scale-1 range, and close to the limits.
    assert np.abs(gain_db).max() <= 2.0 + 1e-12 and np.abs(gain_db).max() > 1.99
    assert np.abs(phase_deg).max() <= 20.0 + 1e-12 and np.abs(pos).max() <= 0.1 + 1e-15
    assert np.abs(c).max() <= 2 * am.COUPLING_MAX + 1e-15
    # Variances of uniform distributions: w^2 / 3; coupling E|c|^2 = A^2 / 3; within 4 %.
    assert abs(gain_db.var() / (2.0**2 / 3) - 1) < 0.04
    assert abs(phase_deg.var() / (20.0**2 / 3) - 1) < 0.04
    assert abs(pos.var() / (0.1**2 / 3) - 1) < 0.04
    assert abs(np.mean(np.abs(c) ** 2) / ((2 * am.COUPLING_MAX) ** 2 / 3) - 1) < 0.04


def test_scale1_prior_covariance_matches_the_covariance_of_relative_errors():
    # Monte Carlo reference: relative parameters of many scale-1 draws, against sigma^2 (I + 1 1^T) blocks.
    rng = np.random.default_rng(13)
    cfg = am.ArrayErrorConfig(gain=True, phase=True, position=True, coupling=True, scale=1.0)
    eta = np.array([am.relative_parameters(am.draw_array_errors(cfg, rng)) for _ in range(20000)])
    emp = np.cov(eta.T)
    prior = am.scale1_prior_covariance()
    # Compare entry by entry, relative to each block's variance (a few percent of sampling error).
    scale = np.sqrt(np.outer(np.diag(prior), np.diag(prior)))
    assert np.max(np.abs(emp - prior) / scale) < 0.05
    # Off-diagonal entries inside a block are half the diagonal (the shared element 0).
    assert np.isclose(prior[0, 1], prior[0, 0] / 2)


def test_invalid_models_and_settings_raise():
    with pytest.raises(ValueError):
        am.ArrayModel(True, D)
    with pytest.raises(ValueError):
        am.ArrayModel(N, D, log_gain=(0.0,) * 7)
    with pytest.raises(ValueError):
        am.ArrayModel(N, D, phase=(np.nan,) * 8)
    with pytest.raises(ValueError):
        am.ArrayModel(N, D, coupling=(0.1,) * 8)
    with pytest.raises(ValueError):
        am.ArrayErrorConfig(gain=1)
    with pytest.raises(ValueError):
        am.ArrayErrorConfig(scale=-1.0)
    with pytest.raises(ValueError):
        am.model_from_parameters(np.zeros(34))

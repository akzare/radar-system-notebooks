import numpy as np
import pytest

from radar_sim import tdoa as td

RX2D = np.array([[0, 0], [1000, 0], [0, 1000], [1000, 1000], [500, -300], [500, 1300]], float)
SRC2D = np.array([300.0, 400.0])


def test_range_differences_and_covariance_helper():
    d = td.range_differences(SRC2D, RX2D)
    assert d.shape == (5,)
    assert abs(d[0] - (np.linalg.norm(SRC2D - RX2D[1]) - np.linalg.norm(SRC2D - RX2D[0]))) < 1e-12
    q = td.toa_to_tdoa_covariance(2.0, 6)
    assert np.allclose(np.diag(q), 8.0) and np.allclose(q[0, 1], 4.0)


def test_both_estimators_are_exact_without_noise_in_two_and_three_dimensions():
    d = td.range_differences(SRC2D, RX2D)
    assert np.allclose(td.tdoa_chan(RX2D, d), SRC2D, atol=1e-6)
    assert np.allclose(td.tdoa_gauss_newton(RX2D, d, [600.0, 600.0]), SRC2D, atol=1e-6)
    rx3 = np.array([[0, 0, 0], [1000, 0, 50], [0, 1000, 20], [1000, 1000, 100], [500, 500, 400], [200, 800, -150]], float)
    src3 = np.array([350.0, 420.0, 90.0])
    d3 = td.range_differences(src3, rx3)
    assert np.allclose(td.tdoa_chan(rx3, d3), src3, atol=1e-5)


def test_chan_reaches_the_cramer_rao_bound_at_moderate_noise_and_gauss_newton_never_hurts():
    rng = np.random.default_rng(0)
    for sigma in (0.5, 2.0):
        q = td.toa_to_tdoa_covariance(sigma, len(RX2D))
        chol = np.linalg.cholesky(q)
        e_chan, e_gn = [], []
        for _ in range(500):
            dm = td.range_differences(SRC2D, RX2D) + chol @ rng.normal(size=len(RX2D) - 1)
            c = td.tdoa_chan(RX2D, dm, q)
            e_chan.append(np.sum((c - SRC2D) ** 2))
            e_gn.append(np.sum((td.tdoa_gauss_newton(RX2D, dm, c, q) - SRC2D) ** 2))
        bound = np.trace(td.tdoa_crb(SRC2D, RX2D, q))
        assert 0.85 < np.mean(e_chan) / bound < 1.2, (sigma, np.mean(e_chan) / bound)
        assert np.mean(e_gn) <= np.mean(e_chan) * 1.05
        assert np.mean(e_gn) >= 0.85 * bound


def test_geometry_matters_and_more_receivers_help():
    good = td.gdop_tdoa(SRC2D, RX2D)
    clustered = np.array([[0, 0], [30, 0], [0, 30], [30, 30], [15, -20], [15, 50]], float)
    assert td.gdop_tdoa(SRC2D, clustered) > 5 * good  # a compact array cannot fix a distant source well
    assert td.gdop_tdoa(SRC2D, RX2D[:5]) > good  # dropping a receiver loses accuracy
    assert td.gdop_tdoa(SRC2D, RX2D) > 0


def test_crb_scales_with_the_square_of_the_noise_level():
    q1 = td.toa_to_tdoa_covariance(1.0, len(RX2D))
    q3 = td.toa_to_tdoa_covariance(3.0, len(RX2D))
    assert abs(np.trace(td.tdoa_crb(SRC2D, RX2D, q3)) / np.trace(td.tdoa_crb(SRC2D, RX2D, q1)) - 9.0) < 1e-9


RX4 = np.array([[0, 0], [1000, 0], [1000, 1000], [0, 1000]], float)


def test_chan_rejects_a_degenerate_layout_and_max_likelihood_still_solves_it():
    src = np.array([500.0, 300.0])  # on the symmetry line of the square: the three first-step equations are dependent
    d = td.range_differences(src, RX4)
    with pytest.raises(ValueError):
        td.tdoa_chan(RX4, d)
    assert np.allclose(td.tdoa_gauss_newton(RX4, d, RX4.mean(axis=0)), src, atol=1e-6)


def test_damped_max_likelihood_from_the_centroid_reaches_the_bound_with_only_four_receivers():
    rng = np.random.default_rng(3)
    src = np.array([620.0, 310.0])
    d = td.range_differences(src, RX4)
    q = 30.0**2 * np.eye(3)
    errs = np.array([np.linalg.norm(td.tdoa_gauss_newton(RX4, d + 30.0 * rng.normal(size=3), RX4.mean(axis=0), q) - src) for _ in range(300)])
    bound = np.sqrt(np.trace(td.tdoa_crb(src, RX4, q)))
    assert errs.max() < 1000.0  # never diverges
    assert 0.9 < np.sqrt(np.mean(errs**2)) / bound < 1.15


def test_too_few_receivers_is_rejected():
    with pytest.raises(ValueError):
        td.tdoa_chan(RX2D[:3], td.range_differences(SRC2D, RX2D[:3]))

"""Tests of radar_sim.doa: multi-source spectrum peaks and deterministic maximum likelihood (plan sections 4.2-4.4).

References: brute-force grid searches written independently here, the Bartlett spectrum, the stochastic
Cramer-Rao bound, known geometry, and the audit findings B4 (grid ends) and B5 (field of view).
"""

import numpy as np
import pytest

from radar_sim import array as ar
from radar_sim import array_model as am
from radar_sim import doa

N, D = 8, 0.5
IDEAL = am.ArrayModel(N, D)


def _errors(seed=0, **types):
    """A model with the given error types at scale 1 (all four when none is named)."""
    kinds = types or {"gain": True, "phase": True, "position": True, "coupling": True}
    return am.draw_array_errors(am.ArrayErrorConfig(**kinds), np.random.default_rng(seed))


def _cov(model, angles, power, noise=1.0, k=100, seed=0, coherent=False):
    """Sample covariance of k snapshots of the given sources through the model."""
    x = ar.simulate_snapshots(N, D, angles, power, noise, k, rng=np.random.default_rng(seed), coherent=coherent, model=model)
    return ar.sample_covariance(x)


def _glued(a, b):
    """Angular distance (degrees) on [-90, 90] with the two ends glued (they are one direction at d = 0.5)."""
    e = abs(a - b)
    return min(e, 180.0 - e)


def _endfire_error(angle_deg, side):
    """1 - side * sin(angle): how far an estimate is from endfire in sine space (side +1, or 0 for either end).

    Near endfire the angle itself is poorly determined (d sin / d theta = cos theta goes to zero), so an end
    peak is checked in sine space.
    """
    u = np.sin(np.radians(angle_deg))
    return 1.0 - (abs(u) if side == 0 else side * u)


def _gram_criterion(r, a_list):
    """tr(P_A R) by Gram-Schmidt on the columns in a_list (independent of the code under test); -inf if singular."""
    total, basis = 0.0, []
    for a in a_list:
        b = a.copy()
        for q in basis:
            b = b - q * np.vdot(q, b)
        nb = np.linalg.norm(b)
        if nb < 1e-6 * np.linalg.norm(a):
            return -np.inf
        q = b / nb
        basis.append(q)
        total += float(np.real(np.vdot(q, r @ q)))
    return total


def test_one_source_ml_is_the_bartlett_peak():
    # With one source on the ideal array, tr(P_a R) = a^H R a / a^H a = 8 * Bartlett (closed form).
    r = _cov(None, [17.3], 10.0)
    ang = np.linspace(-90, 90, 721)
    assert np.allclose([doa.ml_criterion(r, IDEAL, [t]) for t in ang], N * ar.bartlett_spectrum(r, D, ang), rtol=1e-12)
    # So the estimate is the Bartlett peak, up to one fine step.
    ml = doa.ml_doa(r, IDEAL, 1)[0]
    bart = doa.spectrum_doa(lambda t: ar.bartlett_spectrum(r, D, t), 1, IDEAL, coarse_step_deg=0.5)[0]
    assert abs(ml - bart) <= 0.005 + 1e-9


@pytest.mark.parametrize("model", [IDEAL, _errors(1)], ids=["ideal", "errors"])
def test_two_source_ml_matches_a_brute_force_search(model):
    # Every pair of a 0.5 degree grid, criterion by Gram-Schmidt; the estimator must do at least as well.
    r = _cov(model, [-10.0, 25.0], [10.0, 5.0], seed=2)
    grid = np.linspace(-90, 90, 361)
    a = model.steering(grid)
    best, best_pair = -np.inf, None
    for i in range(grid.size):
        for j in range(i + 1, grid.size):
            v = _gram_criterion(r, [a[:, i], a[:, j]])
            if v > best:
                best, best_pair = v, (grid[i], grid[j])
    est = doa.ml_doa(r, model, 2)
    assert doa.ml_criterion(r, model, est) >= best - 1e-9 * abs(best)
    assert np.all(np.abs(est - np.array(best_pair)) <= 0.5)


def test_three_source_ml_matches_a_brute_force_search():
    # Every triple of a 2 degree grid; alternating projection must reach that optimum or better.
    model = _errors(2)
    r = _cov(model, [-50.0, 0.0, 35.0], 10.0, seed=3)
    grid = np.linspace(-90, 90, 91)
    a = model.steering(grid)
    best, best_t = -np.inf, None
    for i in range(grid.size):
        for j in range(i + 1, grid.size):
            for k in range(j + 1, grid.size):
                v = _gram_criterion(r, [a[:, i], a[:, j], a[:, k]])
                if v > best:
                    best, best_t = v, (grid[i], grid[j], grid[k])
    est = doa.ml_doa(r, model, 3)
    assert doa.ml_criterion(r, model, est) >= best - 1e-9 * abs(best)
    assert np.all(np.abs(est - np.array(best_t)) <= 2.0)


def test_one_source_ml_is_efficient_at_high_snr():
    # Planning limit of plan section 4.3: RMSE / sqrt(CRB) within 0.9 to 1.15 (300 trials, 10 dB, 100 snapshots).
    theta, snr, k = 20.0, 10.0, 100
    rng = np.random.default_rng(4)
    errs = []
    for _ in range(300):
        r = ar.sample_covariance(ar.simulate_snapshots(N, D, [theta], snr, 1.0, k, rng=rng))
        errs.append(doa.ml_doa(r, IDEAL, 1)[0] - theta)
    crb = ar.stochastic_crb(N, D, [theta], snr, 1.0, k)[0]
    assert 0.9 < np.sqrt(np.mean(np.radians(errs) ** 2)) / np.sqrt(crb) < 1.15


def test_ml_resolves_coherent_sources_without_smoothing():
    # MUSIC needs spatial smoothing for fully correlated sources (test_coherent_sources_need_smoothing); ML does not.
    rng = np.random.default_rng(5)
    ok = 0
    for _ in range(100):
        x = ar.simulate_snapshots(N, D, [-20.0, 25.0], 10.0, 1.0, 100, rng=rng, coherent=True)
        est = doa.ml_doa(ar.sample_covariance(x), IDEAL, 2)
        ok += bool(np.all(np.abs(est - np.array([-20.0, 25.0])) < 2.0))
    assert ok > 95


def test_a_source_at_75_degrees_is_found():
    # A search narrowed to +/-60 degrees would miss it.
    r = _cov(None, [75.0], 10.0, seed=6)
    assert abs(doa.ml_doa(r, IDEAL, 1)[0] - 75.0) < 0.5
    assert abs(doa.spectrum_doa(lambda t: ar.music_spectrum(r, D, t, 1), 1, IDEAL)[0] - 75.0) < 0.5


@pytest.mark.parametrize("theta", [89.7, -89.7])
def test_b4_a_source_beyond_the_last_coarse_point_is_refined_across_the_ends(theta):
    # Ideal array, d = 0.5: -90 and +90 are one direction, so the coarse peak sits at that shared end and the local
    # window must continue across it (audit B4). Noise-free data, so the estimate is the truth up to the fine grid.
    r = _cov(None, [theta], 100.0, noise=1e-8, k=400, seed=7)
    assert doa.ends_coincide(IDEAL)
    assert _glued(doa.ml_doa(r, IDEAL, 1)[0], theta) < 0.02
    music = doa.spectrum_doa(lambda t: ar.music_spectrum(r, D, t, 1, model=IDEAL), 1, IDEAL, coarse_step_deg=0.5)[0]
    assert _glued(music, theta) < 0.02


def test_b4_the_two_ends_count_as_one_peak_when_they_are_one_direction():
    # Strong source at +90 and a weaker one at 20 degrees. Counting both ends would report the strong source twice
    # and miss the weak one.
    r = _cov(None, [90.0, 20.0], [100.0, 10.0], noise=1e-6, k=400, seed=8)
    for est in (doa.spectrum_doa(lambda t: ar.music_spectrum(r, D, t, 2), 2, IDEAL), doa.ml_doa(r, IDEAL, 2)):
        assert min(_endfire_error(e, 0) for e in est) < 1e-4
        assert min(abs(e - 20.0) for e in est) < 0.05


def test_b4_an_end_peak_is_found_when_the_ends_are_different_directions():
    # Position errors make a(-90) differ from a(+90): +90 is then a grid end with one neighbour, and its peak counts.
    model = _errors(9, position=True)
    assert not doa.ends_coincide(model)
    r = _cov(model, [90.0, 20.0], [100.0, 10.0], noise=1e-6, k=400, seed=9)
    for est in (doa.spectrum_doa(lambda t: ar.music_spectrum(r, D, t, 2, model=model), 2, model), doa.ml_doa(r, model, 2)):
        # Sorted: the 20 degree source first, then the one at +90 (not at -90, a different direction here).
        assert abs(est[0] - 20.0) < 0.05 and _endfire_error(est[1], +1) < 1e-4


@pytest.mark.parametrize("model", [IDEAL, _errors(10, position=True)], ids=["ideal", "positions"])
def test_b5_no_estimate_leaves_the_field_of_view(model):
    # Sources just inside the ends: a local window past the end contains mirror points with the same steering
    # vector, so an unclipped window can return them (audit B5).
    rng = np.random.default_rng(11)
    for theta in (-89.8, 89.8, -89.95):
        for _ in range(20):
            x = ar.simulate_snapshots(N, D, [theta], 10.0, 1.0, 100, rng=rng, model=model)
            r = ar.sample_covariance(x)
            estimates = [
                doa.ml_doa(r, model, 1)[0],
                doa.spectrum_doa(lambda t: ar.music_spectrum(r, D, t, 1, model=model), 1, model)[0],
                ar.music_doa_single(r, D, model=model),
            ]
            assert all(-90.0 <= e <= 90.0 for e in estimates), (theta, estimates)


def test_grid_peaks_counts_ends_and_wraps():
    # Hand-made values: peaks at both ends and in the middle, highest first.
    v = np.array([5.0, 1.0, 3.0, 1.0, 4.0])
    assert list(doa.grid_peaks(v, wrap=False)) == [0, 4, 2]
    # With wrap, the last point is the first: only one end peak remains.
    assert list(doa.grid_peaks(np.array([5.0, 1.0, 3.0, 1.0, 5.0]), wrap=True)) == [0, 2]
    # A plateau yields one peak (its first point), not two.
    assert list(doa.grid_peaks(np.array([0.0, 2.0, 2.0, 0.0]), wrap=False)) == [1]
    # Local grids stay inside the field of view and wrap across the ends.
    g = doa.local_grid(-89.8, 0.5, 0.1, wrap=True)
    assert g.min() >= -90.0 and g.max() <= 90.0 and np.any(g > 89.6)
    assert doa.local_grid(89.8, 0.5, 0.1, wrap=False).max() == 90.0


def test_music_with_the_true_model_is_exact_and_with_the_ideal_model_biased():
    # Noise-free covariance of an array with errors: the true model's MUSIC null is exact; the ideal one is not.
    model = _errors(12)
    a = model.steering(np.array([-30.0, 40.0]))
    r = a @ np.diag([10.0, 10.0]) @ a.conj().T + 1e-6 * np.eye(N)
    true_est = doa.spectrum_doa(lambda t: ar.music_spectrum(r, D, t, 2, model=model), 2, model)
    ideal_est = doa.spectrum_doa(lambda t: ar.music_spectrum(r, D, t, 2), 2, IDEAL)
    assert np.allclose(true_est, [-30.0, 40.0], atol=0.006)
    assert np.max(np.abs(ideal_est - np.array([-30.0, 40.0]))) > 0.1


def test_music_with_a_model_ignores_a_common_gain():
    # The normalized null spectrum depends only on directions: multiplying every gain by 2 changes nothing.
    model = _errors(13)
    scaled = am.ArrayModel(N, D, tuple(np.array(model.log_gain) + np.log(2.0)), model.phase, model.position, model.coupling)
    r = _cov(model, [5.0], 10.0, seed=13)
    ang = np.linspace(-90, 90, 361)
    assert np.allclose(ar.music_spectrum(r, D, ang, 1, model=model), ar.music_spectrum(r, D, ang, 1, model=scaled), rtol=1e-10)


def test_invalid_doa_arguments_raise():
    r = np.eye(N, dtype=complex)
    with pytest.raises(ValueError):
        doa.ml_doa(r, IDEAL, 4)
    with pytest.raises(ValueError):
        doa.ml_doa(r, IDEAL, True)
    with pytest.raises(ValueError):
        doa.ml_doa(r, am.ArrayModel(6, D), 1)
    with pytest.raises(ValueError):
        doa.ml_doa(r, IDEAL, 1, fine_step_deg=1.0)
    with pytest.raises(ValueError):
        doa.spectrum_doa(lambda t: t, 0, IDEAL)


def test_c1_a_spectrum_peak_is_refined_to_a_local_maximum_of_its_window():
    # Hand-made spectrum: a high peak at -0.6 deg and a lower one near 0.2 deg. The lower peak's +/-0.5 deg window
    # reaches the slope of the higher one, whose value there exceeds the lower peak (audit C1): the largest value
    # of that window is its edge at -0.3 deg, which is not a peak.
    def spectrum(t):
        t = np.asarray(t, dtype=float)
        return 10.0 * np.exp(-(((t + 0.6) / 0.3) ** 2)) + np.exp(-(((t - 0.2) / 0.2) ** 2))

    # Reference: the local maxima of the spectrum on a dense grid (step 1e-5 deg).
    dense = np.linspace(-3.0, 3.0, 600001)
    v = spectrum(dense)
    inner = np.flatnonzero((v[1:-1] > v[:-2]) & (v[1:-1] >= v[2:])) + 1
    assert inner.size == 2
    est = doa.spectrum_doa(spectrum, 2, IDEAL)
    # Each estimate within one fine step (0.005 deg) of a true maximum.
    assert np.all(np.abs(est - dense[inner]) <= 0.005)
    # A window with no local maximum inside (here narrower than the distance to the peak): the coarse peak.
    narrow = doa.spectrum_doa(lambda t: np.exp(-((np.asarray(t, dtype=float) - 0.08) ** 2)), 1, IDEAL, fine_halfwidth_deg=0.05, fine_step_deg=0.01)
    assert narrow.tolist() == [0.0]

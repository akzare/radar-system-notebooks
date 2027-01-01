"""Tests of radar_sim.doa_metrics against independent references (plan section 5.9).

References: a brute-force search of the binomial score inequality for the Wilson interval, all permutations
for the matching rule, hand-made tables for the threshold rule and the pooled ratios, order statistics for
the percentile interval, and the statistic recomputed directly on every resampled set of trials for the
bootstrap.
"""

import itertools
import math

import numpy as np
import pytest
from scipy import stats

from radar_sim import doa_metrics as dm


@pytest.mark.parametrize("x, n", [(0, 10), (1, 10), (5, 10), (10, 10), (3, 1000), (50, 1000), (999, 1000)])
def test_wilson_interval_matches_a_brute_force_search_of_the_score_inequality(x, n):
    # The reference's own 95 % quantile, from SciPy, so a wrong frozen constant is caught too.
    z = stats.norm.ppf(0.975)
    # The Wilson interval is the set of p with |x/n - p| <= z sqrt(p (1 - p) / n): scan p on a fine grid.
    p = np.linspace(0.0, 1.0, 2_000_001)
    inside = np.abs(x / n - p) <= z * np.sqrt(p * (1.0 - p) / n)
    low, high = dm.wilson_interval(x, n)
    # Grid step 5e-7: the interval's ends lie within one step of the extreme grid points inside it.
    assert low == pytest.approx(p[inside].min(), abs=1e-6)
    assert high == pytest.approx(p[inside].max(), abs=1e-6)


def test_wilson_interval_edge_cases():
    # No trials: undefined.
    assert all(math.isnan(v) for v in dm.wilson_interval(0, 0))
    # More events than trials is an error.
    with pytest.raises(ValueError):
        dm.wilson_interval(11, 10)


@pytest.mark.parametrize("k", [2, 3])
def test_sorted_matching_minimizes_the_total_squared_error_over_all_pairings(k):
    rng = np.random.default_rng(3 + k)
    est = rng.uniform(-60.0, 60.0, size=(300, k))
    truth = np.sort(rng.uniform(-60.0, 60.0, size=(300, k)), axis=1)
    err = dm.matched_errors(est, truth)
    for t in range(300):
        # Brute force over every assignment of estimates to true angles.
        best = min(np.sum((est[t, list(perm)] - truth[t]) ** 2) for perm in itertools.permutations(range(k)))
        assert np.sum(err[t] ** 2) == pytest.approx(best)


def test_a_missing_estimate_sorts_last_and_makes_the_trial_an_outlier():
    est = np.array([[np.nan, 10.0]])
    truth = np.array([[9.0, 11.0]])
    err = dm.matched_errors(est, truth)
    # The one estimate is matched to the lower true angle; the missing one stays NaN.
    assert err[0, 0] == 1.0 and np.isnan(err[0, 1])
    assert dm.outliers(err, np.array([1]))[0]


def test_outlier_rule():
    err = np.array([[6.4, -6.4], [6.41, 0.0], [0.0, 0.0], [0.0, 0.0], [np.nan, 0.0]])
    found = np.array([2, 2, 2, 1, 2])
    # 6.4 deg exactly is not an outlier; above it is; fewer estimates than sources is; a NaN error is.
    assert dm.outliers(err, found).tolist() == [False, True, False, True, True]


@pytest.mark.parametrize(
    "rates, expected",
    [
        ([0.9, 0.5, 0.04, 0.0, 0.0], (0.0, "+0 dB")),
        # A dip below 5 % that does not last to the top of the grid does not count.
        ([0.9, 0.04, 0.06, 0.01, 0.0], (2.0, "+2 dB")),
        ([0.01, 0.0, 0.0, 0.0, 0.0], (-4.0, "at or below -4 dB")),
        # 5 % exactly is not below 5 %.
        ([0.9, 0.5, 0.2, 0.1, 0.05], (math.inf, "above +4 dB")),
        ([0.9, 0.05, 0.049, 0.0, 0.0], (0.0, "+0 dB")),
    ],
)
def test_threshold_snr_on_hand_made_tables(rates, expected):
    assert dm.threshold_snr([-4.0, -2.0, 0.0, 2.0, 4.0], rates) == expected


def test_threshold_snr_needs_an_ascending_grid():
    with pytest.raises(ValueError):
        dm.threshold_snr([0.0, -2.0], [0.0, 0.0])


def test_rmse_bias_and_bound_ratio_are_pooled_over_kept_trials_and_sources():
    errors = np.array([[1.0, 3.0], [2.0, 0.0], [50.0, 0.0]])
    bounds = np.array([[1.0, 1.0], [4.0, 4.0], [1.0, 1.0]])
    keep = np.array([True, True, False])
    # Kept: sum e^2 = 1 + 9 + 4 + 0 = 14 over 4 errors, sum of bounds = 10.
    assert dm.rmse(errors, keep) == pytest.approx(math.sqrt(14.0 / 4.0))
    assert dm.bound_ratio(errors, bounds, keep) == pytest.approx(math.sqrt(14.0 / 10.0))
    # Not a mean of per-trial ratios, which would be sqrt((10/2 + 4/8) / 2).
    assert dm.bound_ratio(errors, bounds, keep) != pytest.approx(math.sqrt((10.0 / 2.0 + 4.0 / 8.0) / 2.0))
    assert dm.bias(errors, keep) == pytest.approx((1.0 + 3.0 + 2.0 + 0.0) / 4.0)
    # No kept trial: undefined.
    assert math.isnan(dm.rmse(errors, np.zeros(3, dtype=bool)))


def test_percentile_interval_takes_the_frozen_order_statistics():
    rng = np.random.default_rng(1)
    # The values 0 ... 1999 in random order, plus NaN values that are left out.
    values = np.concatenate([rng.permutation(2000).astype(float), [np.nan, np.nan]])
    # Ranks floor(0.025 * 2000) = 50 and ceil(0.975 * 2000) - 1 = 1949.
    assert dm.percentile_interval(values) == (50.0, 1949.0)
    # Infinite values sort at the ends and are kept.
    assert dm.percentile_interval(np.full(10, np.inf)) == (math.inf, math.inf)


def test_bootstrap_counts_are_the_resampled_indices_counted():
    idx = dm.bootstrap_indices(50, 300, 7)
    counts = dm.bootstrap_counts(50, 300, 7)
    assert counts.shape == (300, 50) and np.all(counts.sum(axis=1) == 50)
    values = np.random.default_rng(1).normal(size=50)
    # A weighted sum with the counts is the sum over the resampled trials.
    assert np.allclose(counts @ values, values[idx].sum(axis=1))


def test_bootstrap_statistics_equal_the_statistic_of_every_resample():
    rng = np.random.default_rng(5)
    t = 40
    errors = rng.normal(size=(t, 2))
    bounds = rng.uniform(0.5, 2.0, size=(t, 2))
    flags = rng.uniform(size=t) < 0.2
    keep = ~flags
    idx = dm.bootstrap_indices(t, 200, 11)
    counts = dm.bootstrap_counts(t, 200, 11)
    boot_rmse = dm.bootstrap_rmse(errors, keep, counts)
    boot_ratio = dm.bootstrap_bound_ratio(errors, bounds, keep, counts)
    boot_rate = dm.bootstrap_rate(flags, counts)
    boot_bias = dm.bootstrap_bias(errors, keep, counts)
    for b in range(200):
        # The reference: the point statistic computed on the resampled trials themselves.
        i = idx[b]
        assert boot_rmse[b] == pytest.approx(dm.rmse(errors[i], keep[i]))
        assert boot_ratio[b] == pytest.approx(dm.bound_ratio(errors[i], bounds[i], keep[i]))
        assert boot_rate[b] == pytest.approx(flags[i].mean())
        assert boot_bias[b] == pytest.approx(dm.bias(errors[i], keep[i]))


def test_a_resample_that_keeps_no_trial_gives_nan():
    counts = np.array([[2.0, 0.0], [0.0, 2.0]])
    errors = np.array([[1.0], [2.0]])
    keep = np.array([False, True])
    out = dm.bootstrap_rmse(errors, keep, counts)
    assert math.isnan(out[0]) and out[1] == pytest.approx(2.0)


def test_the_paired_bootstrap_of_two_identical_methods_has_zero_width():
    flags = np.random.default_rng(2).uniform(size=100) < 0.3
    counts = dm.bootstrap_counts(100)
    # Paired: the same resampled trials for both methods, so every difference is exactly zero.
    diff = dm.bootstrap_rate_difference(flags, flags.copy(), counts)
    assert dm.percentile_interval(diff) == (0.0, 0.0)


def test_bootstrap_threshold_applies_the_rule_to_every_resample():
    snrs = np.array([-4.0, -2.0, 0.0, 2.0, 4.0])
    rng = np.random.default_rng(9)
    # Outlier probability falling with SNR; trial t is the same scene at every SNR.
    u = rng.uniform(size=60)
    flags = np.array([u < p for p in (0.9, 0.5, 0.1, 0.03, 0.0)])
    idx = dm.bootstrap_indices(60, 100, 4)
    counts = dm.bootstrap_counts(60, 100, 4)
    boot = dm.bootstrap_threshold(snrs, flags, counts)
    for b in range(100):
        expected = dm.threshold_snr(snrs, flags[:, idx[b]].mean(axis=1))[0]
        assert boot[b] == expected

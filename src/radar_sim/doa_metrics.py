"""Metrics and intervals of the D2 diagnostic (plan sections 5.7 and 5.10), as plain functions on arrays.

Conventions: one cell has T trials and k sources. ``estimates`` has shape (T, k), NaN in slots a method did
not fill (fewer peaks than sources); ``truth`` has shape (T, k); ``found`` holds the number of estimates
each trial returned; ``bounds`` has shape (T, k), in deg^2. Angles and errors are in degrees.

The frozen rules:

* matching: estimates and true angles both sorted, which minimizes the total squared error;
* outlier: any source's error above 6.4 degrees in magnitude, or fewer estimates than sources;
* rates with 95 % Wilson score intervals;
* RMSE, bias and the ratio to the bound over the non-outlier trials, pooled over sources;
* a paired bootstrap over trials (2,000 resamples) for RMSE, ratios, rate differences and the threshold SNR;
* threshold SNR: the lowest SNR of the grid from which the outlier rate stays below 5 %.
"""

from __future__ import annotations

import math

import numpy as np

# Outlier limit (deg): half the broadside beamwidth of the 8-element half-wavelength array (12.7 deg).
OUTLIER_LIMIT_DEG = 6.4
# Outlier rate below which an SNR counts as above the threshold.
THRESHOLD_RATE = 0.05
# Two-sided 95 % normal quantile for the Wilson interval.
WILSON_Z = 1.959964
# Bootstrap resamples and the seed of the resampling stream.
BOOTSTRAP_RESAMPLES = 2000
BOOTSTRAP_SEED = 20261231
# Coverage of every interval.
CONFIDENCE = 0.95


def matched_errors(estimates, truth) -> np.ndarray:
    """Errors (deg) after matching: the sorted estimates minus the sorted true angles, shape (T, k).

    In one dimension, pairing both sorted lists minimizes the total squared error (rearrangement
    inequality), so this is the frozen matching rule. NaN (missing) estimates sort last and stay NaN.

    Parameters
    ----------
    estimates : array (T, k)
        Estimated angles (deg), NaN where missing.
    truth : array (T, k)
        True angles (deg).
    """
    est = np.sort(np.asarray(estimates, dtype=float), axis=1)
    tru = np.sort(np.asarray(truth, dtype=float), axis=1)
    if est.shape != tru.shape:
        raise ValueError("estimates and truth must have the same shape")
    return est - tru


def outliers(errors, found) -> np.ndarray:
    """Outlier flag of every trial: fewer estimates than sources, or any error above 6.4 deg in magnitude.

    Parameters
    ----------
    errors : array (T, k)
        Matched errors (deg).
    found : array (T,)
        Number of estimates each trial returned.
    """
    err = np.asarray(errors, dtype=float)
    k = err.shape[1]
    too_few = np.asarray(found) < k
    # A NaN error (a missing estimate) also makes the trial an outlier.
    large = np.any(~(np.abs(err) <= OUTLIER_LIMIT_DEG), axis=1)
    return too_few | large


def wilson_interval(successes: int, n: int, z: float = WILSON_Z) -> tuple:
    """95 % Wilson score interval of a binomial rate: the p with |x/n - p| <= z sqrt(p (1 - p) / n).

    Parameters
    ----------
    successes : int
        Number of events x (0 <= x <= n).
    n : int
        Number of trials; 0 gives (NaN, NaN).
    z : float
        Normal quantile.
    """
    if n == 0:
        return (math.nan, math.nan)
    if not 0 <= successes <= n:
        raise ValueError("successes must be between 0 and n")
    phat = successes / n
    # Solving (phat - p)^2 = z^2 p (1 - p) / n for p gives the centre and half-width below.
    denominator = 1.0 + z * z / n
    centre = (phat + z * z / (2.0 * n)) / denominator
    half = z * math.sqrt(phat * (1.0 - phat) / n + z * z / (4.0 * n * n)) / denominator
    return (max(0.0, centre - half), min(1.0, centre + half))


def bootstrap_indices(n_trials: int, resamples: int = BOOTSTRAP_RESAMPLES, seed: int = BOOTSTRAP_SEED) -> np.ndarray:
    """Resampled trial indices, shape (resamples, n_trials), drawn with replacement from a fixed seed.

    Parameters
    ----------
    n_trials : int
        Trials per cell.
    resamples : int
        Number of bootstrap resamples.
    seed : int
        Seed of the resampling stream.
    """
    if isinstance(n_trials, bool) or not isinstance(n_trials, (int, np.integer)) or n_trials < 1:
        raise ValueError("n_trials must be a positive integer")
    # One generator from the frozen seed: the same resamples on every run of the analysis.
    rng = np.random.default_rng(seed)
    # Row b lists the trials drawn, with replacement, for resample b.
    return rng.integers(0, n_trials, size=(resamples, n_trials))


def bootstrap_counts(n_trials: int, resamples: int = BOOTSTRAP_RESAMPLES, seed: int = BOOTSTRAP_SEED) -> np.ndarray:
    """How often each trial occurs in each resample, shape (resamples, n_trials), from ``bootstrap_indices``.

    A resampled sum is then a weighted sum, counts @ values. The same counts serve every method, cell and
    SNR of a study, so every comparison is paired.

    Parameters are those of ``bootstrap_indices``.
    """
    idx = bootstrap_indices(n_trials, resamples, seed)
    counts = np.zeros((resamples, n_trials))
    for b in range(resamples):
        # Number of times each trial was drawn in resample b; every row sums to n_trials.
        counts[b] = np.bincount(idx[b], minlength=n_trials)
    return counts


def percentile_interval(values, confidence: float = CONFIDENCE) -> tuple:
    """Percentile interval of bootstrap values: the order statistics at (1 - c)/2 and (1 + c)/2.

    NaN values (resamples where the statistic is undefined) are left out; infinities are kept and sort at
    the ends. Lower limit: the value of rank floor(0.025 B); upper: rank ceil(0.975 B) - 1 (0-based).

    Parameters
    ----------
    values : array
        Bootstrap values of a statistic.
    confidence : float
        Coverage.
    """
    values = np.asarray(values, dtype=float)
    # Defined values only, in ascending order (infinity sorts last).
    v = np.sort(values[~np.isnan(values)])
    if v.size == 0:
        return (math.nan, math.nan)
    # Tail probability on each side: 0.025 for 95 %.
    alpha = (1.0 - confidence) / 2.0
    # Order statistics of rank floor(alpha B) and ceil((1 - alpha) B) - 1, counted from 0.
    low = v[int(math.floor(alpha * v.size))]
    high = v[max(0, int(math.ceil((1.0 - alpha) * v.size)) - 1)]
    return (float(low), float(high))


def _kept_sums(errors, keep):
    """Per trial: the sum of squared errors over sources and the number of sources, zero for trials not kept."""
    err = np.asarray(errors, dtype=float)
    keep = np.asarray(keep, dtype=bool)
    # Squared errors of kept trials (NaN cannot occur there: a NaN error makes a trial an outlier).
    sq = np.where(keep[:, None], err, 0.0) ** 2
    return sq.sum(axis=1), keep * err.shape[1]


def rmse(errors, keep) -> float:
    """sqrt(sum e^2 / n) over the kept trials, pooled over sources (deg); NaN if no trial is kept.

    Parameters
    ----------
    errors : array (T, k)
        Matched errors (deg).
    keep : array (T,)
        True for the trials to use (the non-outliers).
    """
    sq, count = _kept_sums(errors, keep)
    # Number of pooled errors: kept trials times sources.
    total = count.sum()
    return math.nan if total == 0 else math.sqrt(sq.sum() / total)


def bound_ratio(errors, bounds, keep) -> float:
    """sqrt(sum e^2 / sum B) over the kept trials and their sources; NaN if no trial is kept.

    Parameters
    ----------
    errors : array (T, k)
        Matched errors (deg).
    bounds : array (T, k)
        The bound of each source (deg^2), in the order of the sorted true angles.
    keep : array (T,)
        True for the trials to use.
    """
    sq, _ = _kept_sums(errors, keep)
    # The bounds of the same kept trials and sources, summed per trial.
    b = np.where(np.asarray(keep, dtype=bool)[:, None], np.asarray(bounds, dtype=float), 0.0).sum(axis=1)
    # Pooled ratio: total squared error over total bound (never a mean of per-trial ratios).
    return math.nan if b.sum() == 0 else math.sqrt(sq.sum() / b.sum())


def bias(errors, keep) -> float:
    """Mean error over the kept trials, pooled over sources (deg); NaN if no trial is kept.

    Parameters
    ----------
    errors : array (T, k)
        Matched errors (deg).
    keep : array (T,)
        True for the trials to use.
    """
    # The errors of the kept trials, all sources together.
    err = np.asarray(errors, dtype=float)[np.asarray(keep, dtype=bool)]
    return math.nan if err.size == 0 else float(err.mean())


def _ratio_or_nan(numerator, denominator) -> np.ndarray:
    """numerator / denominator element by element, NaN where the denominator is 0 (no trial kept)."""
    num = np.asarray(numerator, dtype=float)
    den = np.asarray(denominator, dtype=float)
    out = np.full(num.shape, np.nan)
    ok = den > 0
    out[ok] = num[ok] / den[ok]
    return out


def bootstrap_rate(flags, counts) -> np.ndarray:
    """The rate of a flag in every resample, shape (resamples,).

    Parameters
    ----------
    flags : array (T,)
        Boolean flag per trial (for example the outlier flag).
    counts : array (resamples, T)
        Resampling counts (``bootstrap_counts``).
    """
    counts = np.asarray(counts, dtype=float)
    # Flagged draws over all draws of each resample.
    return (counts @ np.asarray(flags, dtype=float)) / counts.sum(axis=1)


def bootstrap_rate_difference(flags_a, flags_b, counts) -> np.ndarray:
    """Rate of flags_a minus rate of flags_b in every resample, both on the same resampled trials (paired).

    Parameters
    ----------
    flags_a, flags_b : array (T,)
        Flags of two methods on the same trials.
    counts : array (resamples, T)
        Resampling counts.
    """
    return bootstrap_rate(flags_a, counts) - bootstrap_rate(flags_b, counts)


def bootstrap_rmse(errors, keep, counts) -> np.ndarray:
    """RMSE over the kept trials in every resample (NaN where a resample keeps no trial).

    Parameters
    ----------
    errors : array (T, k)
        Matched errors (deg).
    keep : array (T,)
        Trials to use.
    counts : array (resamples, T)
        Resampling counts.
    """
    sq, count = _kept_sums(errors, keep)
    counts = np.asarray(counts, dtype=float)
    # Resampled sum of squared errors over resampled number of kept errors.
    return np.sqrt(_ratio_or_nan(counts @ sq, counts @ count.astype(float)))


def bootstrap_bound_ratio(errors, bounds, keep, counts) -> np.ndarray:
    """sqrt(sum e^2 / sum B) over the kept trials in every resample (NaN where none is kept).

    Parameters
    ----------
    errors : array (T, k)
        Matched errors (deg).
    bounds : array (T, k)
        Bounds (deg^2).
    keep : array (T,)
        Trials to use.
    counts : array (resamples, T)
        Resampling counts.
    """
    sq, _ = _kept_sums(errors, keep)
    # Per trial: the sum of the bounds of its sources, zero for trials not kept.
    b = np.where(np.asarray(keep, dtype=bool)[:, None], np.asarray(bounds, dtype=float), 0.0).sum(axis=1)
    counts = np.asarray(counts, dtype=float)
    return np.sqrt(_ratio_or_nan(counts @ sq, counts @ b))


def threshold_snr(snrs, rates, limit: float = THRESHOLD_RATE) -> tuple:
    """Threshold SNR: the lowest grid SNR from which the outlier rate is below the limit there and at every higher SNR.

    Returns (value, label). Outside the grid: (inf, 'above +20 dB') when the rate at the highest SNR is not
    below the limit, and (lowest SNR, 'at or below -20 dB') when it is below the limit everywhere.

    Parameters
    ----------
    snrs : array
        The SNR grid (dB), ascending.
    rates : array
        Outlier rate at each SNR.
    limit : float
        The rate limit.
    """
    snrs = np.asarray(snrs, dtype=float)
    rates = np.asarray(rates, dtype=float)
    if snrs.ndim != 1 or snrs.shape != rates.shape or snrs.size == 0 or np.any(np.diff(snrs) <= 0):
        raise ValueError("snrs must be ascending and match rates")
    # Walk down from the highest SNR while the rate stays below the limit.
    i = snrs.size
    while i > 0 and rates[i - 1] < limit:
        i -= 1
    if i == snrs.size:
        return (math.inf, f"above {snrs[-1]:+g} dB")
    if i == 0:
        return (float(snrs[0]), f"at or below {snrs[0]:+g} dB")
    return (float(snrs[i]), f"{snrs[i]:+g} dB")


def bootstrap_bias(errors, keep, counts) -> np.ndarray:
    """Mean error over the kept trials in every resample, pooled over sources (NaN where none is kept).

    Parameters
    ----------
    errors : array (T, k)
        Matched errors (deg).
    keep : array (T,)
        Trials to use.
    counts : array (resamples, T)
        Resampling counts.
    """
    err = np.asarray(errors, dtype=float)
    keep = np.asarray(keep, dtype=bool)
    # Per trial: the sum of its errors and the number of its errors, zero for trials not kept.
    total = np.where(keep[:, None], err, 0.0).sum(axis=1)
    count = keep * err.shape[1]
    counts = np.asarray(counts, dtype=float)
    return _ratio_or_nan(counts @ total, counts @ count.astype(float))


def bootstrap_threshold(snrs, outlier_flags, counts, limit: float = THRESHOLD_RATE) -> np.ndarray:
    """Threshold SNR in every resample (inf for 'above the grid'), with the same resampled trials at every SNR.

    Parameters
    ----------
    snrs : array (S,)
        The SNR grid (dB), ascending.
    outlier_flags : array (S, T)
        Outlier flags of the T trials at each SNR (trial t is the same scene at every SNR).
    counts : array (resamples, T)
        Resampling counts.
    limit : float
        The rate limit.
    """
    flags = np.asarray(outlier_flags, dtype=float)
    # Rate of every resample at every SNR, shape (resamples, S): one column per SNR.
    rates = np.column_stack([bootstrap_rate(flags[s], counts) for s in range(flags.shape[0])])
    # The threshold rule applied to each resample's rate curve.
    return np.array([threshold_snr(snrs, row, limit)[0] for row in rates])

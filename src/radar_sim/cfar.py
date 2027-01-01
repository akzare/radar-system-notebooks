"""Constant false alarm rate (CFAR) detection and detection-probability formulas.

Noise model: the test statistic is a *power* (|x|^2) with exponential distribution, which is the
case for complex Gaussian noise. Under that model the threshold factors below are exact:

* cell averaging (CA): T = alpha * mean(reference cells), alpha = N (Pfa^(-1/N) - 1) for N cells;
* greatest-of / smallest-of (GO / SO): alpha solved numerically for the max / min of the two half-window means;
* ordered statistic (OS): T = alpha * (k-th smallest reference cell), Pfa = prod_{i<k} (N-i) / (N-i+alpha).

Cells too close to the edge to have a full reference window are not tested (detection False,
threshold NaN).
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np
from scipy import integrate, ndimage, optimize, stats


def ca_factor(n_ref: int, pfa: float) -> float:
    """Threshold multiplier of cell-averaging CFAR with n_ref reference cells.

    Parameters
    ----------
    n_ref : int
        Number of reference cells N, at least 1.
    pfa : float
        Design false-alarm probability, 0 < pfa < 1.

    Returns
    -------
    alpha such that the threshold alpha * mean(reference cells) gives exactly pfa in exponential noise.
    """
    # Both arguments must be in their valid ranges.
    if n_ref < 1 or not 0.0 < pfa < 1.0:
        raise ValueError("require n_ref >= 1 and 0 < pfa < 1")
    # Closed form: Pfa = (1 + alpha / N)^(-N), solved for alpha.
    return float(n_ref * (pfa ** (-1.0 / n_ref) - 1.0))


@lru_cache(maxsize=None)
def os_factor(n_ref: int, rank: int, pfa: float) -> float:
    """Threshold multiplier of ordered-statistic CFAR using the rank-th smallest of n_ref cells (1-based).

    Parameters
    ----------
    n_ref : int
        Number of reference cells N.
    rank : int
        Rank k of the order statistic, 1 <= k <= N.
    pfa : float
        Design false-alarm probability, 0 < pfa < 1.

    Returns
    -------
    alpha such that the threshold alpha * (k-th smallest cell) gives exactly pfa in exponential noise.
    """
    # The rank must pick an existing cell, and pfa must be a probability.
    if not 1 <= rank <= n_ref or not 0.0 < pfa < 1.0:
        raise ValueError("require 1 <= rank <= n_ref and 0 < pfa < 1")
    # Indices i = 0 .. k - 1 of the product formula.
    i = np.arange(rank)

    def log_pfa(alpha):
        """log Pfa(alpha) - log pfa, from Pfa = prod_{i<k} (N - i) / (N - i + alpha); zero at the answer."""
        # The logarithm turns the product into a sum, which is better conditioned.
        return np.sum(np.log((n_ref - i) / (n_ref - i + alpha))) - np.log(pfa)

    # log Pfa falls monotonically with alpha, so a wide bracket has exactly one root.
    return float(optimize.brentq(log_pfa, 1e-9, 1e9))


@lru_cache(maxsize=None)
def go_so_factor(n_half: int, pfa: float, kind: str) -> float:
    """Multiplier alpha for GO or SO CFAR: T = alpha * max (or min) of the two half-window means (n_half cells each).

    Parameters
    ----------
    n_half : int
        Reference cells on each side of the cell under test, at least 1.
    pfa : float
        Design false-alarm probability, 0 < pfa < 1.
    kind : str
        "go" (greatest-of) or "so" (smallest-of).

    Returns
    -------
    alpha such that the threshold gives exactly pfa in exponential noise. The root is searched in
    1e-3 <= alpha <= 1e3 first, which holds every factor used in this repository. Very small windows at
    low Pfa need more (audit B2: SO with one cell per side needs about 2e6 at Pfa = 1e-6); the search then
    continues upward, to at most 1e15. A factor outside 1e-3 .. 1e15 raises ValueError.
    """
    # Only the two variants are defined.
    if kind not in ("go", "so"):
        raise ValueError('kind must be "go" or "so"')
    # At least one cell per side, and pfa a probability (audit B2: clear errors instead of SciPy's).
    if n_half < 1 or not 0.0 < pfa < 1.0:
        raise ValueError("require n_half >= 1 and 0 < pfa < 1")
    # The mean of n unit-exponential cells is Gamma distributed, shape n and scale 1 / n.
    dist = stats.gamma(a=n_half, scale=1.0 / n_half)  # mean of n_half unit-exponential cells
    # Upper integration limit: 40 standard deviations above the mean, where the density is negligible.
    upper = dist.mean() + 40.0 * dist.std()
    # Density of M: 2 F f for the maximum (GO) and 2 (1 - F) f for the minimum (SO) of two independent means.
    if kind == "go":
        weight = lambda m: 2.0 * dist.cdf(m) * dist.pdf(m)  # noqa: E731
    else:
        weight = lambda m: 2.0 * dist.sf(m) * dist.pdf(m)  # noqa: E731

    def pfa_of(alpha):
        """False-alarm probability of the threshold alpha * M, averaged over the distribution of M."""
        # Pfa = E[exp(-alpha M)], M = max (GO) or min (SO) of the two half-window means.
        # P(cell > alpha m) = exp(-alpha m) for a unit-exponential cell, averaged over m.
        value, _ = integrate.quad(lambda m: np.exp(-alpha * m) * weight(m), 0.0, upper, limit=400, epsabs=0.0, epsrel=1e-11)
        return value

    def excess(alpha):
        """log Pfa(alpha) - log pfa: it falls as alpha grows and is zero at the factor sought."""
        # The floor 1e-300 keeps the logarithm finite.
        return np.log(max(pfa_of(alpha), 1e-300)) - np.log(pfa)

    # The usual bracket: when it holds the root, solve log Pfa(alpha) = log pfa there, as always.
    if excess(1e3) <= 0.0 <= excess(1e-3):
        return float(optimize.brentq(excess, 1e-3, 1e3, xtol=1e-12))
    # A factor below 1e-3 would mean a pfa close to 1, of no use for detection.
    if excess(1e-3) < 0.0:
        raise ValueError(f"pfa = {pfa} is too high for {kind.upper()} CFAR with n_half = {n_half}: the factor would be below 1e-3")

    # The factor is above 1e3 (audit B2). There exp(-alpha m) is too narrow for the integral above, so this
    # integral runs over t = alpha m instead, where the integrand is smooth; beyond t = 750, exp(-t) is zero.
    def excess_large(alpha):
        """log Pfa(alpha) - log pfa, with Pfa = the integral over t of exp(-t) times the weight at t / alpha, over alpha."""
        value, _ = integrate.quad(lambda t: np.exp(-t) * weight(t / alpha) / alpha, 0.0, min(alpha * upper, 750.0), limit=400, epsabs=0.0, epsrel=1e-11)
        # The same floor as above.
        return np.log(max(value, 1e-300)) - np.log(pfa)

    # Raise the upper end of the bracket tenfold until the root lies below it.
    high = 1e4
    while excess_large(high) > 0.0:
        high *= 10.0
        if high > 1e15:
            raise ValueError(f"pfa = {pfa} is too low for {kind.upper()} CFAR with n_half = {n_half}: the factor would exceed 1e15")
    # The lower end 1e2 is safely below the root, even where the two integrals differ by rounding near 1e3.
    return float(optimize.brentq(excess_large, 1e2, high, xtol=1e-12))


def _windows(n: int, n_train: int, n_guard: int):
    """Index ranges of the leading and lagging training windows of every cell.

    Parameters
    ----------
    n : int
        Number of cells.
    n_train, n_guard : int
        Training and guard cells on each side.

    Returns
    -------
    (lead_lo, lead_hi, lag_lo, lag_hi, valid): half-open ranges [lo, hi) per cell, and a mask of the
    cells whose two windows lie fully inside the array.
    """
    # Index of every cell under test.
    idx = np.arange(n)
    # Leading window: n_train cells ending n_guard cells before the cell under test.
    lead_lo, lead_hi = idx - n_guard - n_train, idx - n_guard
    # Lagging window: n_train cells starting n_guard cells after it.
    lag_lo, lag_hi = idx + n_guard + 1, idx + n_guard + 1 + n_train
    # Only cells with both windows inside the array are tested.
    valid = (lead_lo >= 0) & (lag_hi <= n)
    return lead_lo, lead_hi, lag_lo, lag_hi, valid


def cfar_1d(power, n_train: int, n_guard: int, pfa: float, kind: str = "ca", rank: int | None = None):
    """One-dimensional CFAR along a 1-D power array.

    kind: "ca", "go", "so" or "os" (os needs rank, default 3/4 of the 2 * n_train reference cells).
    Returns (detections, threshold).

    Parameters
    ----------
    power : array
        Power samples |x|^2 (not amplitudes).
    n_train, n_guard : int
        Training and guard cells on each side of the cell under test.
    pfa : float
        Design false-alarm probability.
    kind : str
        CFAR variant.
    rank : int, optional
        OS rank (1-based) among the 2 n_train reference cells.

    Returns
    -------
    detections : bool array, power > threshold (False where the cell is not tested);
    threshold : float array, NaN where the cell is not tested.
    """
    # Power as floats.
    x = np.asarray(power, dtype=float)
    n = x.size
    # Window ranges of every cell, and which cells can be tested.
    lead_lo, lead_hi, lag_lo, lag_hi, valid = _windows(n, n_train, n_guard)
    # Cumulative sum with a leading zero: the sum over [lo, hi) is csum[hi] - csum[lo].
    csum = np.concatenate([[0.0], np.cumsum(x)])
    # Untested cells keep a NaN threshold.
    threshold = np.full(n, np.nan)
    # Indices of the testable cells.
    v = np.flatnonzero(valid)
    # Mean power of each half window.
    lead_mean = (csum[lead_hi[v]] - csum[lead_lo[v]]) / n_train
    lag_mean = (csum[lag_hi[v]] - csum[lag_lo[v]]) / n_train
    if kind == "ca":
        # Cell averaging: the factor for 2 n_train cells times the mean of both windows.
        threshold[v] = ca_factor(2 * n_train, pfa) * 0.5 * (lead_mean + lag_mean)
    elif kind in ("go", "so"):
        # Greatest-of takes the larger half-window mean (robust at clutter edges); smallest-of the smaller.
        est = np.maximum(lead_mean, lag_mean) if kind == "go" else np.minimum(lead_mean, lag_mean)
        threshold[v] = go_so_factor(n_train, pfa, kind) * est
    elif kind == "os":
        # Ordered statistic: the k-th smallest of all 2 n_train reference cells.
        n_ref = 2 * n_train
        # Default rank: three quarters of the reference cells.
        k = rank if rank is not None else int(round(0.75 * n_ref))
        alpha = os_factor(n_ref, k, pfa)
        for i in v:
            # The reference cells of this cell under test, both windows together.
            ref = np.concatenate([x[lead_lo[i] : lead_hi[i]], x[lag_lo[i] : lag_hi[i]]])
            # np.partition puts the k-th smallest value at position k - 1 without a full sort.
            threshold[i] = alpha * np.partition(ref, k - 1)[k - 1]
    else:
        raise ValueError('kind must be "ca", "go", "so" or "os"')
    # Comparisons with NaN are False, so untested cells never detect.
    return x > threshold, threshold


def cfar_2d(power, train=(8, 8), guard=(2, 2), pfa: float = 1e-4):
    """Cell-averaging CFAR on a 2-D power map (rows x columns); training and guard sizes are per side.

    The reference region is the box of half-size train + guard minus the guard box (and the cell
    under test). Cells within train + guard of an edge are not tested. Returns (detections, threshold).

    Parameters
    ----------
    power : 2-D array
        Power map |x|^2.
    train, guard : (int, int)
        Training and guard cells per side, as (rows, columns).
    pfa : float
        Design false-alarm probability.
    """
    # Power as floats.
    x = np.asarray(power, dtype=float)
    # Training and guard half-sizes along rows and columns.
    (tr, tc), (gr, gc) = train, guard
    # Full sizes of the outer box (training plus guard) and of the inner box (guard plus the cell).
    outer = (2 * (tr + gr) + 1, 2 * (tc + gc) + 1)
    inner = (2 * gr + 1, 2 * gc + 1)
    # Number of reference cells: the outer box minus the inner box.
    n_ref = outer[0] * outer[1] - inner[0] * inner[1]
    # Box sums: a box mean (uniform_filter) times the box size. Zero padding outside the map.
    outer_sum = ndimage.uniform_filter(x, size=outer, mode="constant") * (outer[0] * outer[1])
    inner_sum = ndimage.uniform_filter(x, size=inner, mode="constant") * (inner[0] * inner[1])
    # Threshold: the CA factor times the mean over the reference ring.
    threshold = ca_factor(n_ref, pfa) * (outer_sum - inner_sum) / n_ref
    # Only cells whose whole outer box lies inside the map are tested.
    valid = np.zeros(x.shape, dtype=bool)
    valid[tr + gr : x.shape[0] - tr - gr, tc + gc : x.shape[1] - tc - gc] = True
    # Untested cells get a NaN threshold, so they never detect.
    threshold = np.where(valid, threshold, np.nan)
    return x > threshold, threshold


# ---------------------------------------------------------------- detection probability


def pd_nonfluctuating(snr, pfa: float):
    """Pd of a constant-amplitude target in complex Gaussian noise (single pulse, linear SNR, fixed threshold).

    Parameters
    ----------
    snr : float or array
        Linear SNR (signal power over noise power).
    pfa : float
        False-alarm probability, which sets the threshold.
    """
    threshold = -np.log(pfa)  # noise power normalized to 1
    # 2 |x|^2 is noncentral chi-square with 2 degrees of freedom and noncentrality 2 SNR (Marcum Q).
    return stats.ncx2.sf(2.0 * threshold, df=2, nc=2.0 * np.asarray(snr, dtype=float))


def pd_swerling1(snr, pfa: float):
    """Pd of a Rayleigh-fluctuating (Swerling 1) target, single pulse: Pfa^(1/(1+SNR)).

    Parameters
    ----------
    snr : float or array
        Linear mean SNR.
    pfa : float
        False-alarm probability.
    """
    # Signal plus noise is again exponential, with mean 1 + SNR, so Pd = exp(-T / (1 + SNR)) = Pfa^(1/(1+SNR)).
    return pfa ** (1.0 / (1.0 + np.asarray(snr, dtype=float)))


def required_snr_db(pd: float, pfa: float, model: str = "nonfluctuating") -> float:
    """SNR (dB) needed for the given Pd and Pfa.

    Parameters
    ----------
    pd, pfa : float
        Required detection and false-alarm probabilities.
    model : str
        "nonfluctuating" or "swerling1".
    """
    # Only the two target models are implemented.
    if model not in ("nonfluctuating", "swerling1"):
        raise ValueError('model must be "nonfluctuating" or "swerling1"')
    # The matching Pd formula.
    f = pd_nonfluctuating if model == "nonfluctuating" else pd_swerling1
    # Search on log SNR (linear SNR from 1e-3 to 1e8), where Pd rises monotonically.
    snr = optimize.brentq(lambda s: f(np.exp(s), pfa) - pd, np.log(1e-3), np.log(1e8))
    # Convert the natural-log result to dB.
    return float(10.0 * np.log10(np.exp(snr)))

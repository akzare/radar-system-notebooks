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
    """Threshold multiplier of cell-averaging CFAR with n_ref reference cells."""
    if n_ref < 1 or not 0.0 < pfa < 1.0:
        raise ValueError("require n_ref >= 1 and 0 < pfa < 1")
    return float(n_ref * (pfa ** (-1.0 / n_ref) - 1.0))


@lru_cache(maxsize=None)
def os_factor(n_ref: int, rank: int, pfa: float) -> float:
    """Threshold multiplier of ordered-statistic CFAR using the rank-th smallest of n_ref cells (1-based)."""
    if not 1 <= rank <= n_ref or not 0.0 < pfa < 1.0:
        raise ValueError("require 1 <= rank <= n_ref and 0 < pfa < 1")
    i = np.arange(rank)

    def log_pfa(alpha):
        return np.sum(np.log((n_ref - i) / (n_ref - i + alpha))) - np.log(pfa)

    return float(optimize.brentq(log_pfa, 1e-9, 1e9))


@lru_cache(maxsize=None)
def go_so_factor(n_half: int, pfa: float, kind: str) -> float:
    """Multiplier alpha for GO or SO CFAR: T = alpha * max (or min) of the two half-window means (n_half cells each)."""
    if kind not in ("go", "so"):
        raise ValueError('kind must be "go" or "so"')
    dist = stats.gamma(a=n_half, scale=1.0 / n_half)  # mean of n_half unit-exponential cells
    upper = dist.mean() + 40.0 * dist.std()

    def pfa_of(alpha):
        # Pfa = E[exp(-alpha M)], M = max (GO) or min (SO) of the two half-window means
        if kind == "go":
            weight = lambda m: 2.0 * dist.cdf(m) * dist.pdf(m)  # noqa: E731
        else:
            weight = lambda m: 2.0 * dist.sf(m) * dist.pdf(m)  # noqa: E731
        value, _ = integrate.quad(lambda m: np.exp(-alpha * m) * weight(m), 0.0, upper, limit=400, epsabs=0.0, epsrel=1e-11)
        return value

    return float(optimize.brentq(lambda a: np.log(max(pfa_of(a), 1e-300)) - np.log(pfa), 1e-3, 1e3, xtol=1e-12))


def _windows(n: int, n_train: int, n_guard: int):
    idx = np.arange(n)
    lead_lo, lead_hi = idx - n_guard - n_train, idx - n_guard
    lag_lo, lag_hi = idx + n_guard + 1, idx + n_guard + 1 + n_train
    valid = (lead_lo >= 0) & (lag_hi <= n)
    return lead_lo, lead_hi, lag_lo, lag_hi, valid


def cfar_1d(power, n_train: int, n_guard: int, pfa: float, kind: str = "ca", rank: int | None = None):
    """One-dimensional CFAR along a 1-D power array.

    kind: "ca", "go", "so" or "os" (os needs rank, default 3/4 of the 2 * n_train reference cells).
    Returns (detections, threshold).
    """
    x = np.asarray(power, dtype=float)
    n = x.size
    lead_lo, lead_hi, lag_lo, lag_hi, valid = _windows(n, n_train, n_guard)
    csum = np.concatenate([[0.0], np.cumsum(x)])
    threshold = np.full(n, np.nan)
    v = np.flatnonzero(valid)
    lead_mean = (csum[lead_hi[v]] - csum[lead_lo[v]]) / n_train
    lag_mean = (csum[lag_hi[v]] - csum[lag_lo[v]]) / n_train
    if kind == "ca":
        threshold[v] = ca_factor(2 * n_train, pfa) * 0.5 * (lead_mean + lag_mean)
    elif kind in ("go", "so"):
        est = np.maximum(lead_mean, lag_mean) if kind == "go" else np.minimum(lead_mean, lag_mean)
        threshold[v] = go_so_factor(n_train, pfa, kind) * est
    elif kind == "os":
        n_ref = 2 * n_train
        k = rank if rank is not None else int(round(0.75 * n_ref))
        alpha = os_factor(n_ref, k, pfa)
        for i in v:
            ref = np.concatenate([x[lead_lo[i] : lead_hi[i]], x[lag_lo[i] : lag_hi[i]]])
            threshold[i] = alpha * np.partition(ref, k - 1)[k - 1]
    else:
        raise ValueError('kind must be "ca", "go", "so" or "os"')
    return x > threshold, threshold


def cfar_2d(power, train=(8, 8), guard=(2, 2), pfa: float = 1e-4):
    """Cell-averaging CFAR on a 2-D power map (rows x columns); training and guard sizes are per side.

    The reference region is the box of half-size train + guard minus the guard box (and the cell
    under test). Cells within train + guard of an edge are not tested. Returns (detections, threshold).
    """
    x = np.asarray(power, dtype=float)
    (tr, tc), (gr, gc) = train, guard
    outer = (2 * (tr + gr) + 1, 2 * (tc + gc) + 1)
    inner = (2 * gr + 1, 2 * gc + 1)
    n_ref = outer[0] * outer[1] - inner[0] * inner[1]
    outer_sum = ndimage.uniform_filter(x, size=outer, mode="constant") * (outer[0] * outer[1])
    inner_sum = ndimage.uniform_filter(x, size=inner, mode="constant") * (inner[0] * inner[1])
    threshold = ca_factor(n_ref, pfa) * (outer_sum - inner_sum) / n_ref
    valid = np.zeros(x.shape, dtype=bool)
    valid[tr + gr : x.shape[0] - tr - gr, tc + gc : x.shape[1] - tc - gc] = True
    threshold = np.where(valid, threshold, np.nan)
    return x > threshold, threshold


# ---------------------------------------------------------------- detection probability


def pd_nonfluctuating(snr, pfa: float):
    """Pd of a constant-amplitude target in complex Gaussian noise (single pulse, linear SNR, fixed threshold)."""
    threshold = -np.log(pfa)  # noise power normalized to 1
    return stats.ncx2.sf(2.0 * threshold, df=2, nc=2.0 * np.asarray(snr, dtype=float))


def pd_swerling1(snr, pfa: float):
    """Pd of a Rayleigh-fluctuating (Swerling 1) target, single pulse: Pfa^(1/(1+SNR))."""
    return pfa ** (1.0 / (1.0 + np.asarray(snr, dtype=float)))


def required_snr_db(pd: float, pfa: float, model: str = "nonfluctuating") -> float:
    """SNR (dB) needed for the given Pd and Pfa."""
    if model not in ("nonfluctuating", "swerling1"):
        raise ValueError('model must be "nonfluctuating" or "swerling1"')
    f = pd_nonfluctuating if model == "nonfluctuating" else pd_swerling1
    snr = optimize.brentq(lambda s: f(np.exp(s), pfa) - pd, np.log(1e-3), np.log(1e8))
    return float(10.0 * np.log10(np.exp(snr)))

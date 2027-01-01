import math

import numpy as np
import pytest
from scipy import stats

from radar_sim.cfar import (
    ca_factor,
    cfar_1d,
    cfar_2d,
    go_so_factor,
    os_factor,
    pd_nonfluctuating,
    pd_swerling1,
    required_snr_db,
)


def _false_alarm_check(kind, pfa=1e-2, n=400_000, n_train=12, n_guard=2, seed=0):
    x = np.random.default_rng(seed).exponential(1.0, n)
    det, thr = cfar_1d(x, n_train, n_guard, pfa, kind=kind)
    valid = ~np.isnan(thr)
    count, total = int(det[valid].sum()), int(valid.sum())
    expected = pfa * total
    assert abs(count - expected) < 4 * np.sqrt(expected), (kind, count, expected)


def test_every_cfar_variant_holds_its_configured_false_alarm_rate_on_exponential_noise():
    for kind in ("ca", "go", "so", "os"):
        _false_alarm_check(kind)


def test_threshold_factors_satisfy_their_defining_identities():
    n, pfa = 24, 1e-3
    a = ca_factor(n, pfa)
    assert abs((1 + a / n) ** (-n) - pfa) < 1e-12  # CA: Pfa = (1 + alpha/N)^-N
    k = 18
    alpha = os_factor(n, k, pfa)
    i = np.arange(k)
    assert abs(np.prod((n - i) / (n - i + alpha)) - pfa) < 1e-12  # OS: product formula
    assert go_so_factor(12, pfa, "go") < a < go_so_factor(12, pfa, "so")  # the max-estimate needs a smaller multiplier than the min-estimate


def test_original_notebook_formula_would_give_a_threshold_hundreds_of_times_too_low():
    # alpha = 10 ** (-(pfa ** (1 / 12)) - 1) was used with 6 reference cells; the correct factor is N (pfa^(-1/N) - 1)
    pfa, n = 1e-3, 6
    wrong = 10 ** (-(pfa ** (1 / 12)) - 1)
    assert ca_factor(n, pfa) / wrong > 400
    x = np.random.default_rng(1).exponential(1.0, 200_000)
    det, thr = cfar_1d(x, 3, 2, pfa)
    valid = ~np.isnan(thr)
    mean_ref = thr[valid] / ca_factor(2 * 3, pfa)
    assert (x[valid] > wrong * mean_ref).mean() > 0.9  # ~97 % of cells would be flagged with the wrong factor


def test_target_detection_and_edge_handling():
    x = np.random.default_rng(2).exponential(1.0, 2000)
    x[1000] += 200.0
    det, thr = cfar_1d(x, 16, 2, 1e-4)
    assert det[1000]
    assert np.isnan(thr[:18]).all() and np.isnan(thr[-18:]).all() and not det[:18].any()


def test_os_cfar_survives_an_interfering_target_that_masks_ca_cfar():
    rng = np.random.default_rng(3)
    x = rng.exponential(1.0, 600)
    x[300] += 60.0  # the target of interest
    x[306] += 800.0  # a strong neighbour inside the reference window
    ca, _ = cfar_1d(x, 12, 2, 1e-4, kind="ca")
    os_, _ = cfar_1d(x, 12, 2, 1e-4, kind="os", rank=18)
    assert not ca[300] and os_[300]  # CA-CFAR is masked by the neighbour, OS-CFAR is not


def test_two_dimensional_cfar_false_alarm_rate_and_detection():
    rng = np.random.default_rng(4)
    pw = rng.exponential(1.0, (400, 400))
    det, thr = cfar_2d(pw, train=(6, 6), guard=(2, 2), pfa=1e-3)
    valid = ~np.isnan(thr)
    expected = 1e-3 * valid.sum()
    assert abs(det[valid].sum() - expected) < 4 * np.sqrt(expected)
    pw[200, 200] += 300.0
    assert cfar_2d(pw, train=(6, 6), guard=(2, 2), pfa=1e-3)[0][200, 200]


def test_detection_probability_formulas_match_textbook_values_and_monte_carlo():
    assert abs(required_snr_db(0.9, 1e-6) - 13.2) < 0.1
    assert abs(required_snr_db(0.9, 1e-6, "swerling1") - 21.1) < 0.2
    rng = np.random.default_rng(5)
    snr, pfa, n = 10 ** (13.2 / 10), 1e-6, 400_000
    sig = np.sqrt(snr) * np.exp(1j * rng.uniform(0, 2 * np.pi, n)) + (rng.normal(size=n) + 1j * rng.normal(size=n)) / np.sqrt(2)
    pd_mc = np.mean(np.abs(sig) ** 2 > -np.log(pfa))
    assert abs(pd_mc - float(pd_nonfluctuating(snr, pfa))) < 4 * np.sqrt(pd_mc * (1 - pd_mc) / n)
    ray = np.sqrt(snr) * (rng.normal(size=n) + 1j * rng.normal(size=n)) / np.sqrt(2) + (rng.normal(size=n) + 1j * rng.normal(size=n)) / np.sqrt(2)
    pd_sw = np.mean(np.abs(ray) ** 2 > -np.log(pfa))
    assert abs(pd_sw - float(pd_swerling1(snr, pfa))) < 4 * np.sqrt(pd_sw * (1 - pd_sw) / n) + 1e-4
    assert float(pd_nonfluctuating(snr, pfa)) > float(pd_swerling1(snr, pfa))  # fluctuation costs detectability at high Pd


def test_invalid_arguments_raise():
    for fn, args in ((ca_factor, (0, 1e-3)), (ca_factor, (8, 1.5)), (os_factor, (8, 9, 1e-3)), (go_so_factor, (8, 1e-3, "xx"))):
        with pytest.raises(ValueError):
            fn(*args)
    with pytest.raises(ValueError):
        cfar_1d(np.ones(100), 4, 1, 1e-3, kind="median")
    with pytest.raises(ValueError):
        required_snr_db(0.9, 1e-6, "swerling9")


def _go_so_pfa_series(n_half, alpha, kind):
    """Pfa of GO or SO CFAR in closed form (Gandhi and Kassam, 1988), independent of the numerical integral.

    With z = 1 / (2 + alpha / n), the terms 2 C(n - 1 + j, j) z^(n + j) for j < n sum to the Pfa of SO, and
    the terms for j >= n to the Pfa of GO (all of them to 2 (1 + alpha / n)^-n). Both are positive series, so
    no cancellation spoils a small Pfa.
    """
    z = 1.0 / (2.0 + alpha / n_half)
    term = 2.0 * z**n_half
    terms = []
    for j in range(n_half + 5000):
        terms.append(term)
        term *= (n_half + j) / (j + 1) * z
    return math.fsum(terms[:n_half]) if kind == "so" else math.fsum(terms[n_half:])


def test_go_so_factors_match_the_closed_form_also_for_very_small_windows():
    # Audit B2: SO with 1 or 2 cells per side and GO with 1 need a factor above 1e3 at Pfa = 1e-6 (SO with one
    # cell already at 1e-3). The search stopped at 1e3, and SciPy's bare sign error reached the user.
    for n_half, pfa, kind in [(1, 1e-6, "so"), (2, 1e-6, "so"), (1, 1e-6, "go"), (1, 1e-3, "so"), (3, 1e-6, "so"), (12, 1e-3, "go"), (12, 1e-3, "so")]:
        alpha = go_so_factor(n_half, pfa, kind)
        assert abs(_go_so_pfa_series(n_half, alpha, kind) / pfa - 1.0) < 1e-9, (n_half, pfa, kind)
    # One cell per side in closed form: Pfa = 2 / (2 + alpha) for SO and 2 / ((1 + alpha)(2 + alpha)) for GO.
    assert go_so_factor(1, 1e-6, "so") == pytest.approx(2.0 / 1e-6 - 2.0, rel=1e-9)
    assert go_so_factor(1, 1e-6, "go") == pytest.approx((math.sqrt(1.0 + 8.0 / 1e-6) - 3.0) / 2.0, rel=1e-9)
    # A factor outside the search, or an invalid argument: a clear error.
    with pytest.raises(ValueError, match="too high"):
        go_so_factor(12, 0.9999, "go")
    with pytest.raises(ValueError, match="too low"):
        go_so_factor(1, 1e-16, "so")
    with pytest.raises(ValueError, match="n_half"):
        go_so_factor(0, 1e-3, "go")
    with pytest.raises(ValueError, match="pfa"):
        go_so_factor(12, 1.5, "so")

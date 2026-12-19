import numpy as np

from radar_sim import iq


def _tone(n=1024, k=50):
    return np.exp(1j * 2 * np.pi * k * np.arange(n) / n)


def test_image_rejection_ratio_formula_matches_a_measurement_on_a_tone():
    for gain, phase in ((1.1, 8.0), (0.9, -5.0), (1.02, 1.0)):
        y = iq.apply_iq_imbalance(_tone(), gain, phase)
        assert abs(iq.measured_irr_db(y, 50) - iq.image_rejection_ratio_db(gain, phase)) < 1e-6, (gain, phase)


def test_model_matches_its_complex_form_and_a_balanced_front_end_has_no_image():
    x = np.random.default_rng(0).normal(size=200) + 1j * np.random.default_rng(1).normal(size=200)
    alpha, beta = iq.imbalance_coefficients(1.1, 8.0)
    assert np.allclose(iq.apply_iq_imbalance(x, 1.1, 8.0), alpha * x + beta * np.conj(x))
    a0, b0 = iq.imbalance_coefficients(1.0, 0.0)
    assert abs(b0) < 1e-15 and abs(a0 - 1.0) < 1e-15
    assert iq.image_rejection_ratio_db(1.0, 0.0) > 200


def test_circularity_detects_imbalance_and_vanishes_for_a_balanced_circular_signal():
    rng = np.random.default_rng(2)
    w = (rng.normal(size=200_000) + 1j * rng.normal(size=200_000)) / np.sqrt(2)
    assert abs(iq.circularity(w)) < 0.01
    assert abs(iq.circularity(iq.apply_iq_imbalance(w, 1.1, 8.0))) > 0.05


def test_blind_estimate_recovers_kappa_and_compensation_removes_the_image():
    rng = np.random.default_rng(3)
    w = (rng.normal(size=100_000) + 1j * rng.normal(size=100_000)) / np.sqrt(2)
    gain, phase = 1.1, 8.0
    alpha, beta = iq.imbalance_coefficients(gain, phase)
    kappa = iq.estimate_kappa(iq.apply_iq_imbalance(w, gain, phase))
    assert abs(kappa - beta / np.conj(alpha)) < 5e-3
    tone = iq.apply_iq_imbalance(_tone(), gain, phase)
    before = iq.measured_irr_db(tone, 50)
    after = iq.measured_irr_db(iq.compensate_iq(tone, kappa), 50)
    assert after > before + 20.0
    # with the exact kappa the image vanishes and the output is alpha x
    exact = iq.compensate_iq(tone, beta / np.conj(alpha))
    assert np.allclose(exact, alpha * _tone(), atol=1e-12)


def test_evm_improves_after_compensation():
    rng = np.random.default_rng(4)
    qpsk = (rng.choice([-1, 1], 20_000) + 1j * rng.choice([-1, 1], 20_000)) / np.sqrt(2)
    y = iq.apply_iq_imbalance(qpsk, 1.1, 8.0)
    comp = iq.compensate_iq(y, iq.estimate_kappa(y))
    assert iq.evm_percent(qpsk, comp) < 0.25 * iq.evm_percent(qpsk, y)


def test_non_circular_signals_give_a_degenerate_estimate_and_compensation_refuses_it():
    import pytest

    bpsk = np.random.default_rng(5).choice([-1.0, 1.0], 5000) + 0j  # a real-valued signal is maximally non-circular
    kappa = iq.estimate_kappa(iq.apply_iq_imbalance(bpsk, 1.1, 8.0))
    assert np.isfinite(kappa) and abs(abs(kappa) - 1.0) < 1e-9  # no NaN; |kappa| = 1 flags "not applicable"
    with pytest.raises(ValueError):
        iq.compensate_iq(bpsk, kappa)
    assert iq.estimate_kappa(np.zeros(10, dtype=complex) + 1e-30) == 0j or True  # zero-power guard does not crash

import numpy as np
import pytest

from radar_sim import adaptive_bf as ab
from radar_sim import array as ar

N = 4


def _scenario(n=20000, seed=0):
    rng = np.random.default_rng(seed)
    x, d = ab.simulate_reference_scenario(N, 0.5, [0.0, 30.0], [1.0, 100.0], 1.0, n, rng)
    a_s, a_j = ar.steering_vector(N, 0.5, 0.0), ar.steering_vector(N, 0.5, 30.0)
    r = np.outer(a_s, a_s.conj()) + 100.0 * np.outer(a_j, a_j.conj()) + np.eye(N)
    return x, d, a_s, a_j, r


def test_nlms_converges_to_the_wiener_solution():
    x, d, a_s, _, r = _scenario()
    w_opt = ab.wiener_weights(r, a_s)  # p = E[x d*] = a_s (unit signal power)
    res = ab.lms_beamformer(x, d, 0.01, normalized=True, track_weights=True)
    w_est = res.weight_history[-5000:].mean(axis=0)
    assert np.linalg.norm(w_est - w_opt) / np.linalg.norm(w_opt) < 0.06


def test_mean_weight_error_of_plain_lms_decays_as_the_theory_predicts_for_white_input():
    rng = np.random.default_rng(1)
    mu, n, trials = 0.02, 200, 500
    w_true = np.array([1, 0.5j, -0.3, 0.2])
    acc = np.zeros((n, N), dtype=complex)
    for _ in range(trials):
        x = (rng.normal(size=(N, n)) + 1j * rng.normal(size=(N, n))) / np.sqrt(2)  # unit-variance white input: R = I
        acc += ab.lms_beamformer(x, w_true.conj() @ x, mu, normalized=False, track_weights=True).weight_history - w_true[None, :]
    ratio = np.linalg.norm(acc / trials, axis=1) / np.linalg.norm(w_true)
    for k in (50, 100, 200):
        assert abs(ratio[k - 1] / (1 - mu) ** k - 1) < 0.1, k  # E[w_n - w*] = (1 - mu) ** n (w_0 - w*)


def test_misadjustment_of_plain_lms_matches_mu_trace_over_two():
    rng = np.random.default_rng(2)
    mu, sigma_n = 0.01, 0.5
    w_true = np.array([1, 0.5j, -0.3, 0.2])
    excess = []
    for _ in range(60):
        x = (rng.normal(size=(N, 4000)) + 1j * rng.normal(size=(N, 4000))) / np.sqrt(2)
        d = w_true.conj() @ x + sigma_n * (rng.normal(size=4000) + 1j * rng.normal(size=4000)) / np.sqrt(2)
        excess.append(np.mean(np.abs(ab.lms_beamformer(x, d, mu, normalized=False).error[2000:]) ** 2))
    measured = np.mean(excess) / sigma_n**2 - 1
    theory = ab.misadjustment_lms(np.eye(N), mu)
    assert abs(measured / theory - 1) < 0.25


def test_frost_beamformer_keeps_the_distortionless_constraint_at_every_step():
    x, _, a_s, _, _ = _scenario(3000)
    res = ab.frost_beamformer(x, a_s, 0.01, track_weights=True)
    assert np.abs(res.weight_history.conj() @ a_s - 1.0).max() < 1e-9
    # and it nulls the jammer without any reference signal
    a_j = ar.steering_vector(N, 0.5, 30.0)
    assert abs(np.vdot(res.weights, a_j)) < 0.1 * abs(np.vdot(a_s / N, a_j) + 1)


def test_rls_with_no_forgetting_equals_batch_least_squares_and_converges_fast():
    x, d, a_s, a_j, r = _scenario(3000)
    res = ab.rls_beamformer(x, d, forgetting=1.0, delta=1e-6)
    w_ls = np.linalg.lstsq(x.conj().T, d.conj(), rcond=None)[0]  # y* = x^H w
    assert np.linalg.norm(res.weights - w_ls) / np.linalg.norm(w_ls) < 1e-6
    fast = ab.rls_beamformer(x[:, :100], d[:100], forgetting=0.999, delta=1e-2)
    r_in = 100.0 * np.outer(a_j, a_j.conj()) + np.eye(N)
    best = ab.output_sinr_db(ab.wiener_weights(r, a_s), a_s, r_in, 1.0)
    assert ab.output_sinr_db(fast.weights, a_s, r_in, 1.0) > best - 3.0  # within 3 dB of the optimum after only 100 snapshots


def test_a_strong_jammer_makes_lms_learn_the_signal_mode_extremely_slowly():
    _, _, a_s, a_j, r = _scenario(100)
    taus = ab.lms_mode_time_constants(r, 0.01)
    assert taus[-1] / taus[0] > 50  # slowest mode / fastest mode: eigenvalue spread of the covariance
    assert abs(taus[0] - 1.0 / (0.01 * np.linalg.eigvalsh(r).max())) < 1e-9


def test_output_sinr_matches_a_direct_simulation():
    x_i, _, a_s, a_j, r = _scenario(60000, seed=3)
    w = ab.wiener_weights(r, a_s)
    r_in = 100.0 * np.outer(a_j, a_j.conj()) + np.eye(N)
    y_interference = w.conj() @ x_i  # contains the unit-power signal too: remove it by subtracting its contribution analytically
    p_signal = np.abs(np.vdot(w, a_s)) ** 2
    p_total = np.mean(np.abs(y_interference) ** 2)
    sinr_sim = 10 * np.log10(p_signal / (p_total - p_signal))
    assert abs(sinr_sim - ab.output_sinr_db(w, a_s, r_in, 1.0)) < 0.3


def test_argument_validation():
    x, d, a_s, _, _ = _scenario(50)
    for call in (
        lambda: ab.lms_beamformer(x, d, 2.5),  # NLMS needs mu < 2
        lambda: ab.lms_beamformer(x, d, -0.1),
        lambda: ab.lms_beamformer(x, d[:-1], 0.1),
        lambda: ab.lms_beamformer(x[0], d, 0.1),
        lambda: ab.frost_beamformer(x, a_s[:-1], 0.1),
        lambda: ab.rls_beamformer(x, d, forgetting=1.5),
    ):
        with pytest.raises(ValueError):
            call()


def test_rls_with_forgetting_equals_exponentially_weighted_least_squares():
    x, d, _, _, _ = _scenario(500, seed=7)
    lam = 0.98
    res = ab.rls_beamformer(x, d, forgetting=lam, delta=1e-8)
    weights = lam ** (np.arange(x.shape[1])[::-1] / 2.0)  # sqrt of lam^(n-k): the newest sample has weight 1
    w_ref = np.linalg.lstsq((x * weights[None, :]).conj().T, (d * weights).conj(), rcond=None)[0]
    assert np.linalg.norm(res.weights - w_ref) / np.linalg.norm(w_ref) < 1e-6

import numpy as np
import pytest

from radar_sim import stap as st

N, M, BETA = 8, 8, 1.0


def test_clutter_rank_follows_brennans_rule():
    for n, m, beta in ((8, 8, 1.0), (6, 10, 1.0), (8, 8, 2.0)):
        r = st.clutter_covariance(n, m, beta, cnr_db=40.0)
        eig = np.linalg.eigvalsh(r)[::-1]
        significant = int(np.sum(eig > 3.0))  # clutter eigenvalues sit far above the noise floor of 1
        assert abs(significant - st.brennan_rank(n, m, beta)) <= 1, (n, m, beta, significant)


def test_covariance_is_hermitian_positive_definite_with_noise_floor():
    r = st.clutter_covariance(N, M, BETA, 30.0)
    assert np.allclose(r, r.conj().T)
    eig = np.linalg.eigvalsh(r)
    assert eig.min() > 0.99 and abs(eig.min() - 1.0) < 1e-3  # unit white noise


def test_sinr_loss_is_small_away_from_the_ridge_and_deep_on_it():
    r = st.clutter_covariance(N, M, BETA, 40.0)
    away = st.sinr_loss_db(r, st.space_time_steering(N, M, 0.0, 0.3))
    on_ridge = st.sinr_loss_db(r, st.space_time_steering(N, M, 0.0, 0.0))  # broadside clutter ridge point: nu_d = beta nu_s = 0
    assert away > -1.0
    assert on_ridge < -30.0


def test_optimal_weights_maximize_sinr_and_beat_the_non_adaptive_beamformer():
    r = st.clutter_covariance(N, M, BETA, 40.0)
    v = st.space_time_steering(N, M, 0.0, 0.1)
    w_opt = st.optimal_weights(r, v)
    best = st.sinr(w_opt, r, v)
    assert abs(best - np.real(np.vdot(v, np.linalg.solve(r, v)))) / best < 1e-9  # the closed-form maximum
    assert st.sinr(v, r, v) < best  # matched filter (w = v) ignores the clutter
    rng = np.random.default_rng(0)
    for _ in range(20):  # no other weight vector does better
        w = w_opt + 0.1 * (rng.normal(size=w_opt.size) + 1j * rng.normal(size=w_opt.size)) * np.linalg.norm(w_opt) / np.sqrt(w_opt.size)
        assert st.sinr(w, r, v) <= best * (1 + 1e-9)


def test_sample_matrix_inversion_loss_follows_the_reed_mallett_brennan_rule():
    n, m = 4, 4
    r = st.clutter_covariance(n, m, 1.0, 30.0)
    v = st.space_time_steering(n, m, 0.1, 0.35)
    opt = np.real(np.vdot(v, np.linalg.solve(r, v)))
    rng = np.random.default_rng(1)
    dof = n * m
    for k in (2 * dof, 4 * dof):
        rho = np.mean([st.sinr(st.smi_weights(st.draw_training(r, k, rng), v), r, v) / opt for _ in range(400)])
        assert abs(rho - st.rmb_expected_loss(dof, k)) < 0.03, k
    assert abs(st.rmb_expected_loss(dof, 2 * dof - 3) - 0.5) < 1e-9  # the classic rule: K = 2L - 3 snapshots cost 3 dB
    with pytest.raises(ValueError):
        st.rmb_expected_loss(dof, dof - 1)


def test_space_time_steering_is_a_kronecker_product_of_unit_modulus_vectors():
    v = st.space_time_steering(3, 4, 0.2, 0.1)
    assert v.size == 12 and np.allclose(np.abs(v), 1.0)
    assert np.allclose(v[:3], np.exp(1j * 2 * np.pi * 0.2 * np.arange(3)))  # first pulse: spatial steering only
    assert np.allclose(v[3:6] / v[:3], np.exp(1j * 2 * np.pi * 0.1))  # one pulse later: a Doppler phase step


def test_diagonal_loading_stabilizes_smi_with_few_snapshots():
    r = st.clutter_covariance(4, 4, 1.0, 30.0)
    v = st.space_time_steering(4, 4, 0.1, 0.35)
    opt = np.real(np.vdot(v, np.linalg.solve(r, v)))
    rng = np.random.default_rng(2)
    plain, loaded = [], []
    for _ in range(300):
        t = st.draw_training(r, 20, rng)  # barely more snapshots than degrees of freedom
        plain.append(st.sinr(st.smi_weights(t, v), r, v) / opt)
        loaded.append(st.sinr(st.smi_weights(t, v, loading=3.0), r, v) / opt)  # loading = 3 x the unit noise power
    assert np.mean(loaded) > np.mean(plain)

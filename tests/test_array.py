import numpy as np
import pytest
from scipy import signal

from radar_sim import array as ar
from radar_sim.radar_eq import ula_beamwidth_deg

N, D = 8, 0.5
ANG = np.linspace(-90, 90, 3601)


def test_beam_steers_to_the_requested_angle_not_its_mirror_image():
    for steer in (0.0, 30.0, -30.0, 45.0):
        pat = ar.pattern_db(ar.conventional_weights(N, D, steer), D, ANG)
        assert abs(ANG[np.argmax(pat)] - steer) < 0.06, steer
    # using the same sign in the weights as in the steering vector steers to the mirror angle instead
    wrong = ar.steering_vector(N, D, 30.0).conj() / N  # conj twice relative to the convention
    assert abs(ANG[np.argmax(ar.pattern_db(wrong, D, ANG))] + 30.0) < 0.06


def test_beamwidth_and_sidelobes_of_the_uniform_array():
    pat = ar.pattern_db(ar.conventional_weights(N, D, 0.0), D, ANG)
    assert abs(ar.half_power_beamwidth_deg(ANG, pat) / ula_beamwidth_deg(N, D) - 1.0) < 0.02
    # first sidelobe of a uniform array is about -12.8 dB for N = 8 (approaches -13.26 dB for large N)
    peak = int(np.argmax(pat))
    k = peak
    while pat[k + 1] < pat[k]:
        k += 1
    first_null = k
    sidelobe = pat[first_null : first_null + 400].max()
    assert -14.0 < sidelobe < -12.0
    tapered = ar.pattern_db(ar.conventional_weights(N, D, 0.0, window="hamming"), D, ANG)
    assert ar.half_power_beamwidth_deg(ANG, tapered) > ar.half_power_beamwidth_deg(ANG, pat)


def test_covariance_helpers_have_the_expected_structure():
    x = ar.simulate_snapshots(N, D, [10.0, 40.0], 5.0, 1.0, 2000, rng=np.random.default_rng(0))
    r = ar.sample_covariance(x)
    assert np.allclose(r, r.conj().T)
    assert np.linalg.eigvalsh(r).min() > 0
    fb = ar.forward_backward(r)
    assert np.allclose(fb, fb.conj().T) and np.allclose(np.diag(fb).real, np.diag(r).real, rtol=0.2)
    sm = ar.spatial_smoothing(r, 6)
    assert sm.shape == (6, 6)
    with pytest.raises(ValueError):
        ar.spatial_smoothing(r, 0)


def test_music_resolves_sources_that_bartlett_cannot():
    rng = np.random.default_rng(1)
    a1, a2 = 10.0, 10.0 + 0.5 * ula_beamwidth_deg(N, D)  # half a beamwidth apart
    x = ar.simulate_snapshots(N, D, [a1, a2], [100.0, 100.0], 1.0, 400, rng=rng)
    r = ar.sample_covariance(x)
    music = ar.pick_peaks(ar.music_spectrum(r, D, ANG, 2), ANG, 2, wrap=True)
    bart = ar.pick_peaks(ar.bartlett_spectrum(r, D, ANG), ANG, 2, wrap=True)
    assert music.size == 2 and np.allclose(music, [a1, a2], atol=0.5)
    resolved = bart.size == 2 and np.allclose(bart, [a1, a2], atol=1.0)
    assert not resolved  # one merged lobe (any second peak is a sidelobe): below the Rayleigh resolution


def test_coherent_sources_need_smoothing():
    rng = np.random.default_rng(2)
    truth = np.array([-20.0, 25.0])
    wins_plain = wins_smoothed = 0
    trials = 60
    for _ in range(trials):
        x = ar.simulate_snapshots(N, D, truth, [50.0, 50.0], 1.0, 200, rng=rng, coherent=True)
        r = ar.sample_covariance(x)
        plain = ar.pick_peaks(ar.music_spectrum(r, D, ANG, 2), ANG, 2, wrap=True)
        fixed = ar.pick_peaks(ar.music_spectrum(ar.spatial_smoothing(ar.forward_backward(r), 5), D, ANG, 2), ANG, 2, wrap=True)
        wins_plain += plain.size == 2 and np.abs(plain - truth).max() < 1.5
        wins_smoothed += fixed.size == 2 and np.abs(fixed - truth).max() < 1.5
    assert wins_plain / trials < 0.6  # standard MUSIC fails on fully correlated sources most of the time
    assert wins_smoothed / trials > 0.95


def test_mvdr_is_distortionless_and_nulls_an_interferer():
    rng = np.random.default_rng(3)
    x = ar.simulate_snapshots(N, D, [0.0, 35.0], [1.0, 1000.0], 1.0, 4000, rng=rng)  # weak signal, 30 dB louder interferer
    r = ar.sample_covariance(x)
    a0 = ar.steering_vector(N, D, 0.0)
    w = ar.mvdr_weights(r, a0)
    assert abs(np.vdot(w, a0) - 1.0) < 1e-9  # distortionless response
    assert abs(np.vdot(w, ar.steering_vector(N, D, 35.0))) < 0.05 * abs(np.vdot(a0 / N, ar.steering_vector(N, D, 35.0)) + 1)  # deep null
    assert abs(np.vdot(a0 / N, ar.steering_vector(N, D, 35.0))) > 1e-3  # the conventional beam does leak a little


def test_crb_matches_the_closed_form_for_one_source_and_music_approaches_it():
    n, k, snr = 8, 100, 10.0
    theta = 20.0
    crb = ar.stochastic_crb(n, D, [theta], 10 ** (snr / 10), 1.0, k)[0]
    s = 10 ** (snr / 10)
    closed = 6.0 / (k * n * (n**2 - 1) * np.pi**2 * np.cos(np.radians(theta)) ** 2) * (1 / s + 1 / (n * s**2))
    assert abs(crb / closed - 1.0) < 1e-6
    assert abs(ar.stochastic_crb(n, D, [theta], s, 1.0, 4 * k)[0] / crb - 0.25) < 1e-9  # 1/K
    rng = np.random.default_rng(4)
    errs = []
    for _ in range(300):
        r = ar.sample_covariance(ar.simulate_snapshots(n, D, [theta], s, 1.0, k, rng=rng))
        errs.append(ar.music_doa_single(r, D) - theta)
    rmse = np.sqrt(np.mean(np.square(np.radians(errs))))
    assert 0.9 < rmse / np.sqrt(crb) < 1.15  # an efficient estimator at this SNR


def test_music_breaks_down_below_a_threshold_snr():
    rng = np.random.default_rng(6)
    results = {}
    for snr in (0.0, -20.0):
        errs = np.array([ar.music_doa_single(ar.sample_covariance(ar.simulate_snapshots(8, D, [20.0], 10 ** (snr / 10), 1.0, 100, rng=rng)), D) - 20.0 for _ in range(150)])
        crb = np.degrees(np.sqrt(ar.stochastic_crb(8, D, [20.0], 10 ** (snr / 10), 1.0, 100)[0]))
        results[snr] = (np.sqrt(np.mean(errs**2)) / crb, np.mean(np.abs(errs) > 5))
    assert results[0.0][0] < 1.15 and results[0.0][1] == 0.0  # near the bound, no outliers
    assert results[-20.0][0] > 3.0 and results[-20.0][1] > 0.3  # gross errors dominate


def test_single_source_music_is_exact_without_noise():
    r = ar.sample_covariance(ar.simulate_snapshots(8, D, [-37.123], 1.0, 1e-9, 50, rng=np.random.default_rng(0)))
    assert abs(ar.music_doa_single(r, D) - (-37.123)) < 0.01


def test_multi_source_crb_is_larger_when_sources_are_close():
    far = ar.stochastic_crb(8, D, [0.0, 40.0], 10.0, 1.0, 100)
    near = ar.stochastic_crb(8, D, [0.0, 6.0], 10.0, 1.0, 100)
    assert near[0] > 5 * far[0]


def test_invalid_arguments_raise():
    r = np.eye(4, dtype=complex)
    with pytest.raises(ValueError):
        ar.music_spectrum(r, D, ANG, 0)
    with pytest.raises(ValueError):
        ar.music_spectrum(r, D, ANG, 4)


# --- Track D stage D1: the array-model argument (plan section 4.5) ---

from radar_sim import array_model as am  # noqa: E402


def _slepian_bangs_crb(a, d, p, noise_power, n_snapshots):
    """Independent reference for stochastic_crb: invert the full Slepian-Bangs Fisher matrix (rad^2).

    Parameters: the K angles, the K x K Hermitian source covariance (diagonal, then real and imaginary parts
    above the diagonal) and the noise power. J_ij = N Re tr(R^-1 dR_i R^-1 dR_j).
    """
    n, k = a.shape
    r = a @ p @ a.conj().T + noise_power * np.eye(n)
    derivs = []
    # Angles: dR/dtheta_i = d_i (P A^H)_i + its conjugate transpose.
    for i in range(k):
        term = np.outer(d[:, i], (p @ a.conj().T)[i])
        derivs.append(term + term.conj().T)
    # Source covariance: diagonal entries, then real and imaginary parts of the upper entries.
    for i in range(k):
        derivs.append(np.outer(a[:, i], a[:, i].conj()))
    for i in range(k):
        for j in range(i + 1, k):
            e = np.outer(a[:, i], a[:, j].conj())
            derivs.append(e + e.conj().T)
            derivs.append(1j * e - 1j * e.conj().T)
    # Noise power.
    derivs.append(np.eye(n))
    ri = np.linalg.inv(r)
    m = len(derivs)
    fisher = np.array([[n_snapshots * np.real(np.trace(ri @ derivs[i] @ ri @ derivs[j])) for j in range(m)] for i in range(m)])
    return np.diag(np.linalg.inv(fisher))[:k]


def test_an_ideal_model_gives_bit_identical_results():
    # Plan section 2.2 item 2: an ideal model (built directly or drawn with every type off) changes nothing.
    ideal = am.ArrayModel(N, D)
    off = am.draw_array_errors(am.ArrayErrorConfig(gain=False), np.random.default_rng(3))
    for model in (ideal, off):
        x0 = ar.simulate_snapshots(N, D, [10.0, -35.0], [5.0, 2.0], 1.0, 200, rng=np.random.default_rng(1))
        x1 = ar.simulate_snapshots(N, D, [10.0, -35.0], [5.0, 2.0], 1.0, 200, rng=np.random.default_rng(1), model=model)
        assert np.array_equal(x0, x1)
        r = ar.sample_covariance(x0)
        assert np.array_equal(ar.music_spectrum(r, D, ANG, 2), ar.music_spectrum(r, D, ANG, 2, model=model))
        assert np.array_equal(ar.stochastic_crb(N, D, [10.0, -35.0], [5.0, 2.0], 1.0, 200), ar.stochastic_crb(N, D, [10.0, -35.0], [5.0, 2.0], 1.0, 200, model=model))
        r1 = ar.sample_covariance(ar.simulate_snapshots(N, D, [23.4], 10.0, 1.0, 100, rng=np.random.default_rng(2)))
        assert ar.music_doa_single(r1, D) == ar.music_doa_single(r1, D, model=model)
    # An ideal model that disagrees with the explicit array description is refused.
    with pytest.raises(ValueError):
        ar.simulate_snapshots(N, 0.4, [0.0], 1.0, 1.0, 10, model=ideal)


def test_stochastic_crb_matches_the_slepian_bangs_fisher_matrix_for_two_sources():
    # Permanent check (plan section 4.2): two sources, ideal array and an array with errors.
    angles, power, k = np.array([-12.0, 31.0]), np.array([3.0, 0.7]), 150
    model = am.draw_array_errors(am.ArrayErrorConfig(gain=True, phase=True, position=True, coupling=True), np.random.default_rng(9))
    for m in (None, model):
        a = ar.steering_vector(N, D, angles) if m is None else m.steering(angles)
        d = 1j * 2 * np.pi * D * np.arange(N)[:, None] * np.cos(np.radians(angles))[None, :] * a if m is None else m.steering_derivative(angles)
        want = _slepian_bangs_crb(a, d, np.diag(power), 1.0, k)
        got = ar.stochastic_crb(N, D, angles, power, 1.0, k, model=m)
        assert np.allclose(got, want, rtol=1e-8, atol=0)


def test_snapshots_of_a_model_have_the_model_covariance():
    # The sample covariance of many snapshots tends to A P A^H + sigma^2 I with the model's steering vectors.
    model = am.draw_array_errors(am.ArrayErrorConfig(gain=True, phase=True, position=True, coupling=True), np.random.default_rng(10))
    angles, power = np.array([-20.0, 44.0]), np.array([4.0, 1.0])
    x = ar.simulate_snapshots(N, D, angles, power, 0.5, 40000, rng=np.random.default_rng(11), model=model)
    a = model.steering(angles)
    want = a @ np.diag(power) @ a.conj().T + 0.5 * np.eye(N)
    assert np.linalg.norm(ar.sample_covariance(x) - want) / np.linalg.norm(want) < 0.02


def test_b4_pick_peaks_counts_the_grid_ends():
    # Hand-made values: maxima at both ends and in the middle; the highest ones when cut to n_peaks.
    v = np.array([5.0, 1.0, 3.0, 1.0, 4.0])
    grid = np.arange(5.0)
    assert list(ar.pick_peaks(v, grid, 5)) == [0.0, 2.0, 4.0]
    assert list(ar.pick_peaks(v, grid, 2)) == [0.0, 4.0]
    # With wrap the first and last points are one direction: one end peak, reported at the first angle.
    assert list(ar.pick_peaks(np.array([5.0, 1.0, 3.0, 1.0, 5.0]), grid, 5, wrap=True)) == [0.0, 2.0]
    # Audit B4: one source at +90 deg, where at d = 0.5 the two ends of the grid are one direction. Noise-free,
    # so both ends hold the true peak; counting interior maxima only gave a sidelobe near 40 deg.
    r = ar.sample_covariance(ar.simulate_snapshots(N, D, [90.0], 100.0, 1e-8, 400, rng=np.random.default_rng(0)))
    for spec in (ar.bartlett_spectrum(r, D, ANG), ar.music_spectrum(r, D, ANG, 1)):
        assert list(ar.pick_peaks(spec, ANG, 1, wrap=True)) == [-90.0]
        # Without wrap each end counts on its own, so the one source is seen at both ends.
        assert list(ar.pick_peaks(spec, ANG, 2)) == [-90.0, 90.0]
    # A strong source at endfire and a weak one at 20 deg: both are found, the one at endfire once.
    r2 = ar.sample_covariance(ar.simulate_snapshots(N, D, [90.0, 20.0], [100.0, 10.0], 1e-6, 400, rng=np.random.default_rng(8)))
    est = ar.pick_peaks(ar.music_spectrum(r2, D, ANG, 2), ANG, 2, wrap=True)
    assert est[0] == -90.0 and abs(est[1] - 20.0) < 0.1
    # Interior maxima are still those of scipy.signal.find_peaks: two sources 4 deg apart near broadside.
    r3 = ar.sample_covariance(ar.simulate_snapshots(N, D, [10.0, 14.0], [100.0, 100.0], 1.0, 100, rng=np.random.default_rng(1)))
    spec = ar.music_spectrum(r3, D, ANG, 2)
    idx, _ = signal.find_peaks(spec)
    want = np.sort(ANG[idx[np.argsort(spec[idx])[::-1][:2]]])
    assert np.array_equal(ar.pick_peaks(spec, ANG, 2, wrap=True), want) and np.array_equal(ar.pick_peaks(spec, ANG, 2), want)


def test_b5_single_source_music_stays_in_the_field_of_view():
    # Audit B5: without a model the fine grid used to extend past +/-90 deg, where the mirror angle 180 - theta
    # has the same steering vector, so a source at -89.8 deg was reported at -90.2 deg. Noise-free data.
    ideal = am.ArrayModel(N, D)
    for theta in (-89.8, 89.8, -89.95, 89.7):
        r = ar.sample_covariance(ar.simulate_snapshots(N, D, [theta], 100.0, 1e-8, 400, rng=np.random.default_rng(7)))
        est = ar.music_doa_single(r, D)
        assert -90.0 <= est <= 90.0 and abs(est - theta) < 0.01, (theta, est)
        # D1 audit A3: an ideal model now gives exactly the result without one, near the ends too.
        assert ar.music_doa_single(r, D, model=ideal) == est

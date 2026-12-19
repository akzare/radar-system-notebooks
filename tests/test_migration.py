import numpy as np
import pytest

from radar_sim import migration as mg
from radar_sim import radar_eq as rq
from radar_sim.rdmap import PulseDopplerConfig
from radar_sim.waveforms import lfm_chirp

FC, FS, B, TP, PRF, M, NFAST = 10e9, 200e6, 150e6, 1e-6, 20e3, 512, 800
CFG = PulseDopplerConfig(FC, FS, PRF, M, NFAST)
TX = lfm_chirp(B, TP, FS)
CELL = rq.C / (2 * FS)


def _compressed(targets, noise_sigma=0.0, seed=0):
    data = mg.simulate_moving_targets(CFG, TX, targets, noise_sigma=noise_sigma, rng=np.random.default_rng(seed))
    return mg.range_compress(data, TX)


def _fft_peak(x):
    return np.abs(np.fft.fft(x, n=8 * M, axis=0)).max()


REF = _fft_peak(_compressed([mg.MovingTarget(300.0, 0.0)]))  # a stationary target: the peak that perfect integration would give


def test_range_walk_cells_includes_acceleration():
    assert abs(mg.range_walk_cells(100.0, 0.0256, FS) - 100.0 * 0.0256 / CELL) < 1e-12
    assert abs(mg.range_walk_cells(100.0, 0.0256, FS, acceleration_mps2=50.0) - (100.0 * 0.0256 + 0.5 * 50.0 * 0.0256**2) / CELL) < 1e-12


def test_simulated_echo_follows_the_motion_law_pulse_by_pulse():
    tg = mg.MovingTarget(300.0, 100.0, 50.0)
    comp = np.abs(_compressed([tg]))
    t = np.arange(M) / PRF
    expected_cell = 2 * mg.target_range(tg, t) * FS / rq.C
    for p in (0, 100, 255, 511):
        k = int(np.argmax(comp[p]))
        a, b, c = comp[p, k - 1 : k + 2]
        k_est = k + 0.5 * (a - c) / (a - 2 * b + c)  # parabolic interpolation of the peak
        assert abs(k_est - expected_cell[p]) < 0.15, p
    assert expected_cell[0] - expected_cell[-1] > 3.0  # the target really migrates across cells


def test_slow_time_phase_advances_with_the_doppler_shift():
    comp = _compressed([mg.MovingTarget(300.0, 20.0)])
    k = int(np.argmax(np.abs(comp[0])))
    step = np.angle(comp[1:, k] * np.conj(comp[:-1, k]))[:50]
    expected = 2 * np.pi * rq.doppler_shift(20.0, FC) / PRF
    assert np.allclose(np.unwrap(step), expected, atol=0.05)


def test_fractional_range_shift_is_exact_for_a_band_limited_profile():
    k = np.arange(400)
    profile = np.exp(-0.5 * ((k - 200.0) / 4.0) ** 2)[None, :] * np.ones((3, 1))
    shifted = np.abs(mg.align_ranges(profile, np.array([0.0, 0.37, -2.6])))
    centroid = (shifted * k).sum(axis=1) / shifted.sum(axis=1)
    assert np.allclose(centroid, [200.0, 200.0 - 0.37, 200.0 + 2.6], atol=1e-3)  # out[k] = in[k + s]: the content moves by -s


def test_migration_costs_coherent_gain_and_phase_only_compensation_does_not_help():
    for v in (100.0, 140.0, -100.0):
        comp = _compressed([mg.MovingTarget(300.0, v)])
        uncompensated = _fft_peak(comp) / REF
        phase_only = np.abs(mg.coherent_sum(mg.velocity_compensate(comp, CFG, v, align=False))).max() / REF
        assert uncompensated < 0.6, v  # more than 3 cells of walk
        assert abs(phase_only / uncompensated - 1.0) < 0.05, v  # the original "Doppler-based" strategy leaves the envelope migration alone


def test_velocity_compensation_with_the_true_velocity_restores_the_full_peak():
    for v in (40.0, 100.0, 140.0, -100.0):
        comp = _compressed([mg.MovingTarget(300.0, v)])
        full = np.abs(mg.coherent_sum(mg.velocity_compensate(comp, CFG, v))).max() / REF
        assert abs(full - 1.0) < 1e-3, v


def test_keystone_removes_linear_range_walk_without_knowing_the_velocity():
    for v in (100.0, 140.0, -100.0):
        comp = _compressed([mg.MovingTarget(300.0, v)])
        keystone = _fft_peak(mg.keystone_transform(comp, CFG)) / REF
        assert keystone > 0.75, v  # within about 2.5 dB of perfect integration, against about 0.3 to 0.5 without it
        assert keystone > 1.8 * (_fft_peak(comp) / REF), v
    # without the Doppler demodulation the interpolation of a fast-rotating slow-time signal fails
    comp = _compressed([mg.MovingTarget(300.0, 140.0)])
    assert _fft_peak(mg.keystone_transform(comp, CFG, doppler_hint=0.0)) < 0.8 * _fft_peak(mg.keystone_transform(comp, CFG))


def test_doppler_hint_estimates_the_normalized_doppler():
    comp = _compressed([mg.MovingTarget(300.0, 70.0)])
    expected = rq.doppler_shift(70.0, FC) / PRF
    assert abs(mg.estimate_doppler_hint(comp) - expected) < 2.0 / M


def test_rft_finds_velocities_beyond_the_unambiguous_interval_where_the_doppler_fft_folds():
    v_true = 220.0  # the unambiguous velocity is 150 m/s
    comp = _compressed([mg.MovingTarget(300.0, v_true)])
    dv, _ = mg.motion_search_steps(CFG)
    vel = np.arange(200.0, 240.0, dv)
    m = np.abs(mg.rft_map(comp, CFG, vel))
    iv, ik = np.unravel_index(np.argmax(m), m.shape)
    assert abs(vel[iv] - v_true) < dv
    assert m.max() / REF > 0.9
    assert abs(ik - 2 * 300.0 * FS / rq.C) < 1.0  # at the pulse-0 range cell
    folded = np.fft.fftshift(np.fft.fftfreq(8 * M, 1 / PRF))[np.argmax(np.abs(np.fft.fftshift(np.fft.fft(comp, n=8 * M, axis=0), axes=0)).max(axis=1))] * rq.wavelength(FC) / 2
    assert abs(folded - (v_true - 300.0)) < 2.0  # the plain Doppler FFT reports -80 m/s


def test_acceleration_needs_its_own_compensation_and_autofocus_finds_both_parameters():
    v, a = 90.0, 60.0
    comp = _compressed([mg.MovingTarget(300.0, v, a)])
    velocity_only = np.abs(mg.coherent_sum(mg.velocity_compensate(comp, CFG, v, 0.0))).max() / REF
    both = np.abs(mg.coherent_sum(mg.velocity_compensate(comp, CFG, v, a))).max() / REF
    assert velocity_only < 0.6 and abs(both - 1.0) < 1e-3
    noisy = _compressed([mg.MovingTarget(300.0, v, a)], noise_sigma=3.0, seed=1)
    dv, da = mg.motion_search_steps(CFG)
    v_est, a_est, cell, peak = mg.autofocus(noisy, CFG, np.arange(0.0, 160.0, 3.0), accelerations=np.arange(0.0, 121.0, 10.0))
    assert abs(v_est - v) <= dv and abs(a_est - a) <= da
    assert abs(cell - 2 * 300.0 * FS / rq.C) < 1.0


def test_lagrange_interpolation_is_accurate_for_slowly_rotating_signals():
    t = np.arange(256)
    x = np.exp(1j * 2 * np.pi * 0.05 * t)[:, None] * np.ones((1, 3))
    pos = 127.5 + (t[:, None] - 127.5) * np.array([0.9925, 1.0, 1.0075])[None, :]
    got = mg._lagrange_columns(x, pos, 6)
    assert np.abs(got[10:-10] - np.exp(1j * 2 * np.pi * 0.05 * pos[10:-10])).max() < 1e-4


def test_invalid_use_raises():
    with pytest.raises(ValueError):
        mg.simulate_moving_targets(CFG, TX, [mg.MovingTarget(1.0, 100.0)])  # the target passes the radar: the delay would become negative
    with pytest.raises(ValueError):
        mg.simulate_moving_targets(CFG, TX, [mg.MovingTarget(30.0 * 20, 0.0)])  # beyond the recorded window


def test_search_steps_leave_a_quarter_wave_of_phase_at_the_end_of_the_cpi():
    dv, da = mg.motion_search_steps(CFG)
    t = M / PRF
    lam = rq.wavelength(FC)
    assert abs(4 * np.pi * dv * t / lam - np.pi / 2) < 1e-9  # a velocity error of dv: phase 4 pi dv T / lambda
    assert abs(4 * np.pi * 0.5 * da * t**2 / lam - np.pi / 2) < 1e-9  # an acceleration error of da: phase 4 pi (da T^2 / 2) / lambda
    assert 0.1 < dv < 0.2 and 10 < da < 13


def test_autofocus_refuses_an_absurdly_coarse_velocity_grid():
    comp = _compressed([mg.MovingTarget(300.0, 90.0)])
    with pytest.raises(ValueError):
        mg.autofocus(comp, CFG, np.array([0.0, 100.0, 200.0]))  # 100 m/s steps against a 0.15 m/s search step

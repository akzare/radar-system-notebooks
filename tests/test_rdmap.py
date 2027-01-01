import numpy as np
import pytest

from radar_sim import radar_eq as rq
from radar_sim.rdmap import (
    PulseDopplerConfig,
    Target,
    blind_speeds,
    canceller_gain,
    find_peaks_2d,
    gaussian_clutter,
    nlms_predictor_cancel,
    pulse_canceller,
    range_axis,
    range_doppler_map,
    range_migration_cells,
    simulate_pulse_doppler,
    velocity_axis,
)
from radar_sim.waveforms import lfm_chirp

FC, FS, B, TP, PRF, M = 10e9, 40e6, 20e6, 20e-6, 10e3, 128
NFAST = int(FS / PRF)
CFG = PulseDopplerConfig(FC, FS, PRF, M, NFAST)
TX = lfm_chirp(B, TP, FS)


def test_targets_land_in_the_right_range_and_velocity_cells():
    rng = np.random.default_rng(1)
    targets = [Target(1500.0, 50.0), Target(2400.0, -30.0)]
    power = np.abs(range_doppler_map(simulate_pulse_doppler(CFG, TX, targets, noise_sigma=2.0, rng=rng), TX)) ** 2
    ra, va = range_axis(NFAST, FS), velocity_axis(M, PRF, FC)
    found = sorted((ra[c], va[r]) for r, c in find_peaks_2d(power, 2))
    cell_r, cell_v = rq.range_resolution(B), rq.wavelength(FC) / 2 * PRF / M  # one range cell, one Doppler bin
    for (rng_est, vel_est), (rng_true, vel_true) in zip(found, [(1500.0, 50.0), (2400.0, -30.0)]):
        assert abs(rng_est - rng_true) <= cell_r
        assert abs(vel_est - vel_true) <= cell_v


def test_doppler_sign_and_velocity_axis_limits():
    va = velocity_axis(M, PRF, FC)
    assert va.min() == pytest.approx(-rq.wavelength(FC) * PRF / 4, rel=1e-9)  # -PRF/2 * lambda/2
    approaching = np.abs(range_doppler_map(simulate_pulse_doppler(CFG, TX, [Target(1000.0, 20.0)]), TX)) ** 2
    receding = np.abs(range_doppler_map(simulate_pulse_doppler(CFG, TX, [Target(1000.0, -20.0)]), TX)) ** 2
    assert va[find_peaks_2d(approaching, 1)[0][0]] > 0 > va[find_peaks_2d(receding, 1)[0][0]]


def test_coherent_processing_gain_is_compression_times_integration():
    rng = np.random.default_rng(3)
    amp, sigma = 1.0, 3.0
    clean = simulate_pulse_doppler(CFG, TX, [Target(1800.0, 15.0, amp)])
    peak = (np.abs(range_doppler_map(clean, TX, doppler_window=None)) ** 2).max()
    noise = simulate_pulse_doppler(CFG, TX, [], noise_sigma=sigma, rng=rng)
    noise_power = np.mean(np.abs(range_doppler_map(noise, TX, doppler_window=None)) ** 2)
    snr_sample = amp**2 / (2 * sigma**2)  # input SNR per sample
    gain = (peak / noise_power) / snr_sample
    assert abs(gain / (TX.size * M) - 1.0) < 0.03


def test_pulse_canceller_nulls_dc_and_the_blind_speed_and_peaks_midway():
    assert canceller_gain(0.0, PRF, FC, 1) == 0.0
    v_blind = blind_speeds(FC, PRF, 2)
    assert np.allclose(canceller_gain(v_blind, PRF, FC, 1), 0.0, atol=1e-9)
    assert abs(canceller_gain(v_blind[0] / 2, PRF, FC, 1) - 2.0) < 1e-9  # maximum gain 2 halfway to the blind speed
    assert abs(canceller_gain(10.0, PRF, FC, 2) - canceller_gain(10.0, PRF, FC, 1) ** 2) < 1e-12
    still = simulate_pulse_doppler(CFG, TX, [Target(1000.0, 0.0)])
    moving = simulate_pulse_doppler(CFG, TX, [Target(1000.0, 30.0)])
    assert np.abs(pulse_canceller(still, 1)).max() < 1e-9  # a stationary scatterer is removed
    assert np.abs(pulse_canceller(moving, 1)).max() > 0.5  # a moving one is not
    assert pulse_canceller(still, 2).shape[0] == M - 2


def test_gaussian_clutter_has_the_requested_power_and_spectral_width():
    spread = 1.0  # m/s
    clut = gaussian_clutter(512, 64, power=4.0, velocity_spread_mps=spread, fc_hz=FC, prf_hz=PRF, rng=np.random.default_rng(4))
    assert abs(np.mean(np.abs(clut) ** 2) / 4.0 - 1.0) < 1e-9
    psd = np.mean(np.abs(np.fft.fft(clut, axis=0)) ** 2, axis=1)
    fd = np.fft.fftfreq(512, d=1 / PRF)
    sigma_f = np.sqrt(np.sum(psd * fd**2) / np.sum(psd))
    assert abs(sigma_f / (2 * spread / rq.wavelength(FC)) - 1.0) < 0.15
    # a first-order canceller removes most of this narrowband clutter
    assert np.mean(np.abs(pulse_canceller(clut, 1)) ** 2) < 0.05 * np.mean(np.abs(clut) ** 2)


def test_nlms_predictor_removes_ar_clutter_but_also_cancels_a_stationary_tone():
    rng = np.random.default_rng(5)
    n = 4000
    white = (rng.normal(size=n) + 1j * rng.normal(size=n)) / np.sqrt(2)
    ar = np.zeros(n, dtype=complex)
    for i in range(1, n):
        ar[i] = 0.98 * ar[i - 1] + 0.2 * white[i]
    res, _ = nlms_predictor_cancel(ar, order=4, mu=0.5)
    assert np.mean(np.abs(res[500:]) ** 2) < 0.2 * np.mean(np.abs(ar[500:]) ** 2)
    tone = np.exp(1j * 2 * np.pi * 0.2 * np.arange(n))  # a target is predictable too, so it is cancelled
    res_t, _ = nlms_predictor_cancel(tone, order=4, mu=0.5)
    assert np.mean(np.abs(res_t[500:]) ** 2) < 1e-6
    with pytest.raises(ValueError):
        nlms_predictor_cancel(tone, mu=2.5)


def test_range_migration_and_window_validation():
    assert range_migration_cells(CFG, 50.0) < 1.0  # 50 m/s over 12.8 ms moves 0.64 m: well inside a 3.75 m cell
    assert range_migration_cells(CFG, 500.0) > 1.0
    with pytest.raises(ValueError):
        simulate_pulse_doppler(CFG, TX, [Target(1e6, 0.0)])  # beyond the recorded window


def test_find_peaks_2d_stops_when_the_blanking_has_covered_the_map():
    # Audit B3: once every cell is blanked, argmax of the all minus-infinity map is cell (0, 0), which used to be
    # returned again and again. A 3 x 3 map with its maximum at (2, 2): blanking 2 cells around it covers the map.
    assert find_peaks_2d(np.arange(9.0).reshape(3, 3), 3, exclude=(2, 2)) == [(2, 2)]
    # One row of 7 cells, blanking one column on each side: 9, then 5, then the only cell left (0), and no more.
    row = np.array([[1.0, 5.0, 2.0, 0.0, 3.0, 9.0, 4.0]])
    assert find_peaks_2d(row, 10, exclude=(0, 1)) == [(0, 5), (0, 1), (0, 3)]

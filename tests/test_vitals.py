import numpy as np
import pytest

from radar_sim import radar_eq as rq
from radar_sim import vitals as vt

FC = 60e9
FS = 100.0


def test_phase_displacement_round_trip_and_scale():
    x = np.array([0.0, 1e-3, 2.5e-3])
    assert np.allclose(vt.phase_to_displacement(vt.displacement_to_phase(x, FC), FC), x)
    assert abs(vt.displacement_to_phase(rq.wavelength(FC) / 2, FC) - 2 * np.pi) < 1e-12  # half a wavelength of motion is a full 2 pi round trip


def test_demodulation_recovers_a_displacement_larger_than_a_wavelength():
    s = vt.simulate_vital_signs(FS, 20.0, FC, 0.25, 5e-3)  # 5 mm amplitude = a full wavelength peak to peak
    x = vt.demodulate_displacement(s, FC)
    t = np.arange(x.size) / FS
    ref = 5e-3 * np.sin(2 * np.pi * 0.25 * t)
    assert np.corrcoef(x, ref)[0, 1] > 0.999
    assert abs((x.max() - x.min()) - 10e-3) < 1e-4


def test_rate_estimate_is_accurate_with_interpolation_and_coarse_without():
    rng = np.random.default_rng(0)
    s = vt.simulate_vital_signs(FS, 20.0, FC, 0.2, 5e-3, noise_sigma=0.1, rng=rng)
    x = vt.demodulate_displacement(s, FC)
    fft_est = vt.estimate_rate_hz(x, FS, method="fft")
    welch_est = vt.estimate_rate_hz(x, FS, method="welch")
    assert abs(fft_est - 0.2) < 0.005
    assert abs(welch_est - 0.2) < 0.1  # Welch with a 1024-point segment has 0.098 Hz bins: a quantized answer
    assert abs(welch_est - 0.2) > abs(fft_est - 0.2)
    assert abs(vt.bpm(fft_est) - 12.0) < 0.3


def test_rate_accuracy_over_many_rates_and_noise_levels():
    rng = np.random.default_rng(1)
    for rate in (0.15, 0.27, 0.41, 0.55):
        s = vt.simulate_vital_signs(FS, 30.0, FC, rate, 4e-3, noise_sigma=0.15, rng=rng)
        est = vt.estimate_rate_hz(vt.demodulate_displacement(s, FC), FS)
        assert abs(est - rate) < 0.01, rate


def test_heart_rate_in_its_own_band_while_breathing_dominates_the_low_band():
    rng = np.random.default_rng(2)
    s = vt.simulate_vital_signs(FS, 30.0, FC, 0.25, 4e-3, heart_hz=1.3, heart_amp_m=0.3e-3, noise_sigma=0.05, rng=rng)
    x = vt.demodulate_displacement(s, FC)
    assert abs(vt.estimate_rate_hz(x, FS, band=(0.1, 0.6)) - 0.25) < 0.01
    assert abs(vt.estimate_rate_hz(x, FS, band=(0.9, 2.0)) - 1.3) < 0.02


def test_invalid_method_and_empty_band():
    x = np.sin(2 * np.pi * 0.3 * np.arange(500) / FS)
    with pytest.raises(ValueError):
        vt.estimate_rate_hz(x, FS, method="music")
    with pytest.raises(ValueError):
        vt.estimate_rate_hz(x, FS, band=(60.0, 70.0))  # above the Nyquist frequency of 50 Hz


def test_parabolic_interpolation_refines_a_peak_that_falls_between_fft_bins():
    # With no zero padding the FFT grid is 0.049 Hz wide; interpolation must recover the frequency to a few mHz,
    # far better than the nearest bin (errors 8 mHz, 21 mHz and 3 mHz for these three tones).
    t = np.arange(2000) / FS
    for f0 in (0.2037, 0.2231, 0.2410):
        est = vt.estimate_rate_hz(np.sin(2 * np.pi * f0 * t), FS, zero_pad=1)
        assert abs(est - f0) < 0.001, f0

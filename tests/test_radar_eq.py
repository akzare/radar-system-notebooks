import numpy as np
import pytest

from radar_sim import radar_eq as rq


def test_thermal_noise_is_minus_174_dbm_per_hz_and_scales_with_bandwidth():
    n1 = rq.thermal_noise_power(1.0)
    assert abs(10 * np.log10(n1 / 1e-3) - (-174.0)) < 0.05
    assert abs(rq.thermal_noise_power(2e6) / rq.thermal_noise_power(1e6) - 2.0) < 1e-12  # linear in B
    assert abs(rq.thermal_noise_power(1e6, noise_figure_db=3.0103) / rq.thermal_noise_power(1e6) - 2.0) < 1e-3


def test_radar_equation_matches_a_hand_calculation():
    # 10 kW, 30 dB antenna gains, 3 GHz, 1 m^2, 10 km, 1 MHz, 3 dB noise figure, no losses
    lam = 299_792_458.0 / 3e9
    expected = 1e4 * 1e3 * 1e3 * lam**2 * 1.0 / ((4 * np.pi) ** 3 * 1e4**4 * 1.380649e-23 * 290.0 * 1e6 * 10**0.3)
    got = rq.radar_snr(1e4, 30.0, 30.0, 3e9, 1.0, 1e4, 1e6, noise_figure_db=3.0)
    assert abs(got / expected - 1.0) < 1e-12


def test_snr_falls_12_db_per_range_doubling_and_max_range_inverts_the_equation():
    kw = dict(pt_w=1e3, gain_tx_db=25.0, gain_rx_db=25.0, fc_hz=10e9, rcs_m2=2.0, bandwidth_hz=5e6, noise_figure_db=4.0, losses_db=2.0)
    s1 = rq.radar_snr(range_m=5e3, **kw)
    s2 = rq.radar_snr(range_m=1e4, **kw)
    assert abs(10 * np.log10(s1 / s2) - 12.0412) < 1e-3
    r = rq.max_range(kw["pt_w"], kw["gain_tx_db"], kw["gain_rx_db"], kw["fc_hz"], kw["rcs_m2"], 13.0, kw["bandwidth_hz"], kw["noise_figure_db"], kw["losses_db"])
    assert abs(10 * np.log10(rq.radar_snr(range_m=r, **kw)) - 13.0) < 1e-9
    # integrating 16 pulses multiplies the SNR by 16, so the maximum range grows by 16^(1/4) = 2
    r16 = rq.max_range(kw["pt_w"], kw["gain_tx_db"], kw["gain_rx_db"], kw["fc_hz"], kw["rcs_m2"], 13.0, kw["bandwidth_hz"], kw["noise_figure_db"], kw["losses_db"], n_integrated=16)
    assert abs(r16 / r - 2.0) < 1e-9


def test_resolution_and_ambiguity_formulas():
    assert abs(rq.range_resolution(100e6) - 1.49896229) < 1e-6
    lam = rq.wavelength(10e9)
    assert abs(lam - 0.0299792458) < 1e-9
    assert abs(rq.velocity_resolution(10e9, 0.1) - lam / 0.2) < 1e-12
    assert abs(rq.unambiguous_range(1e3) - 149_896.229) < 1e-3
    assert abs(rq.unambiguous_velocity(10e9, 10e3) - lam * 10e3 / 4) < 1e-9
    # a target at the unambiguous velocity has a Doppler shift of PRF / 2
    assert abs(rq.doppler_shift(rq.unambiguous_velocity(10e9, 10e3), 10e9) - 5e3) < 1e-6
    assert rq.doppler_shift(10.0, 10e9) > 0 > rq.doppler_shift(-10.0, 10e9)  # approaching is positive


def test_fmcw_beat_frequency_round_trip_and_value():
    b, t = 1e9, 100e-6
    assert abs(rq.fmcw_beat_frequency(100.0, b, t) - 2 * 100 * b / (299_792_458.0 * t)) < 1e-6
    r = np.array([5.0, 50.0, 120.0])
    assert np.allclose(rq.fmcw_range(rq.fmcw_beat_frequency(r, b, t), b, t), r)


def test_ula_beamwidth_formula_and_input_validation():
    assert abs(rq.ula_beamwidth_deg(8) - np.degrees(0.886 / 4)) < 1e-9
    assert rq.ula_beamwidth_deg(8, steer_deg=60.0) > 1.9 * rq.ula_beamwidth_deg(8)  # widens as 1/cos(theta)
    with pytest.raises(ValueError):
        rq.ula_beamwidth_deg(1)
    with pytest.raises(ValueError):
        rq.thermal_noise_power(0.0)

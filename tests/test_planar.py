from pathlib import Path

import numpy as np
import pytest

from radar_sim import array as ar
from radar_sim import planar as pl
from radar_sim.radar_eq import ula_beamwidth_deg

GOLDEN = Path(__file__).parent / "data" / "legacy_planar_golden.npz"
AZ = np.linspace(-89.5, 89.5, 359)
EL = np.linspace(-89.5, 89.5, 359)
GRID_AZ, GRID_EL = np.meshgrid(AZ, EL)


def test_port_reproduces_the_stored_outputs_of_the_original_working_definition():
    g = np.load(GOLDEN)
    for i, (nx, ny, d, az0, el0) in enumerate(g["cfgs"]):
        ours = pl.planar_array_factor(int(nx), int(ny), d, az0, el0, g["az"], g["el"])
        assert np.allclose(ours, g[f"af{i}"], atol=1e-9), i


def test_beam_points_at_the_requested_direction_and_not_its_mirror():
    for az0, el0 in ((30.0, 20.0), (-20.0, 10.0), (45.0, -15.0), (0.0, 0.0)):
        w = pl.planar_weights(10, 10, 0.5, 0.5, az0, el0)
        p = pl.planar_pattern_db(w, 10, 10, 0.5, 0.5, GRID_AZ, GRID_EL)
        i, j = np.unravel_index(np.argmax(p), p.shape)
        assert abs(AZ[j] - az0) < 0.6 and abs(EL[i] - el0) < 0.6, (az0, el0)
    # the shadowed first definition of the original (both phases with the same sign) steered to (-az0, -el0)
    nx = ny = 10
    u, v = pl.direction_cosines(GRID_AZ, GRID_EL)
    u0, v0 = pl.direction_cosines(30.0, 20.0)
    af = np.zeros(GRID_AZ.shape, dtype=complex)
    for ix in range(nx):
        for iy in range(ny):
            af += np.exp(1j * 2 * np.pi * 0.5 * (ix * (u + u0) + iy * (v + v0)))
    i, j = np.unravel_index(np.argmax(np.abs(af)), af.shape)
    assert abs(AZ[j] + 30.0) < 0.6 and abs(EL[i] + 20.0) < 0.6


def test_a_single_row_reduces_to_the_linear_array():
    ang = np.linspace(-80, 80, 321)
    wp = pl.planar_weights(8, 1, 0.5, 0.5, 25.0, 0.0)
    wl = ar.conventional_weights(8, 0.5, 25.0)
    assert np.allclose(np.abs(pl.planar_response(wp, 8, 1, 0.5, 0.5, ang, 0 * ang)), np.abs(ar.array_response(wl, 0.5, ang)), atol=1e-12)
    assert np.allclose(pl.planar_steering_vector(8, 1, 0.5, 0.5, 25.0, 0.0), ar.steering_vector(8, 0.5, 25.0))


def test_pattern_is_separable_in_direction_cosines():
    nx, ny = 6, 9
    w = pl.planar_weights(nx, ny, 0.5, 0.6, 10.0, 5.0)
    az, el = np.array([[-30.0, 12.0], [40.0, -5.0]]), np.array([[8.0, -20.0], [25.0, 0.0]])
    u, v = pl.direction_cosines(az, el)
    wx = ar.conventional_weights(nx, 0.5, 0.0)  # uniform amplitudes
    u0, v0 = pl.direction_cosines(10.0, 5.0)
    fx = np.exp(1j * 2 * np.pi * 0.5 * np.arange(nx)[:, None] * (u.ravel()[None, :] - u0)).sum(axis=0) / nx
    fy = np.exp(1j * 2 * np.pi * 0.6 * np.arange(ny)[:, None] * (v.ravel()[None, :] - v0)).sum(axis=0) / ny
    assert np.allclose(pl.planar_response(w, nx, ny, 0.5, 0.6, az, el).ravel(), fx * fy, atol=1e-12)


def test_half_power_beamwidths_follow_the_aperture_and_broaden_with_scan():
    nx = ny = 16
    # broadside: both principal-plane widths equal 0.886 / (N d)
    p_az = pl.planar_pattern_db(pl.planar_weights(nx, ny, 0.5, 0.5, 0.0, 0.0), nx, ny, 0.5, 0.5, AZ, 0.0 * AZ)
    p_el = pl.planar_pattern_db(pl.planar_weights(nx, ny, 0.5, 0.5, 0.0, 0.0), nx, ny, 0.5, 0.5, 0.0 * EL, EL)
    bw = ula_beamwidth_deg(nx)
    assert abs(ar.half_power_beamwidth_deg(AZ, p_az) / bw - 1) < 0.03
    assert abs(ar.half_power_beamwidth_deg(EL, p_el) / bw - 1) < 0.03
    # scanned to az = 60 deg the azimuth cut broadens by 1 / cos(az)
    w60 = pl.planar_weights(nx, ny, 0.5, 0.5, 60.0, 0.0)
    p60 = pl.planar_pattern_db(w60, nx, ny, 0.5, 0.5, AZ, 0.0 * AZ)
    assert abs(ar.half_power_beamwidth_deg(AZ, p60) / (bw / np.cos(np.radians(60.0))) - 1) < 0.05


def test_sidelobes_tapers_and_grating_lobes():
    nx = ny = 12
    cut = lambda w: pl.planar_pattern_db(w, nx, ny, 0.5, 0.5, AZ, 0.0 * AZ)  # noqa: E731
    uniform = cut(pl.planar_weights(nx, ny, 0.5, 0.5, 0.0, 0.0))
    k = int(np.argmax(uniform))
    while uniform[k + 1] < uniform[k]:
        k += 1
    assert -14.5 < uniform[k : k + 200].max() < -12.0  # first sidelobe of a uniform aperture
    tapered = cut(pl.planar_weights(nx, ny, 0.5, 0.5, 0.0, 0.0, window="taylor"))
    k = int(np.argmax(tapered))
    while tapered[k + 1] < tapered[k]:
        k += 1
    assert tapered[k : k + 200].max() < -28.0
    # spacing of one wavelength puts a grating lobe where u - u0 = 1: at az = 90 deg for a broadside beam
    wide = pl.planar_weights(nx, ny, 1.0, 1.0, 0.0, 0.0)
    resp = np.abs(pl.planar_response(wide, nx, ny, 1.0, 1.0, np.array([89.99]), np.array([0.0])))[0]
    assert resp > 0.99  # full-strength copy of the main lobe at the edge of the visible region


def test_array_gain_is_the_element_count_for_a_uniform_taper():
    assert abs(pl.array_gain_db(np.ones(48)) - 10 * np.log10(48)) < 1e-12
    assert pl.array_gain_db(pl.planar_weights(8, 6, 0.5, 0.5, 0.0, 0.0, window="hamming")) < pl.array_gain_db(np.ones(48))


def test_direction_cosines_round_trip_and_visible_region():
    az, el = np.array([-40.0, 0.0, 33.0]), np.array([10.0, -25.0, 60.0])
    u, v = pl.direction_cosines(az, el)
    az2, el2 = pl.azel_from_direction_cosines(u, v)
    assert np.allclose(az2, az, atol=1e-9) and np.allclose(el2, el, atol=1e-9)
    with pytest.raises(ValueError):
        pl.azel_from_direction_cosines(0.9, 0.9)


def test_two_dimensional_music_locates_and_separates_sources():
    rng = np.random.default_rng(0)
    nx = ny = 6
    az_t, el_t = [20.0, 35.0], [10.0, -12.0]
    r = ar.sample_covariance(pl.simulate_planar_snapshots(nx, ny, 0.5, 0.5, az_t, el_t, [100.0, 100.0], 1.0, 400, rng))
    az_grid, el_grid = np.linspace(0, 60, 121), np.linspace(-30, 30, 121)
    peaks = pl.pick_peaks_2d(pl.planar_music_spectrum(r, nx, ny, 0.5, 0.5, az_grid, el_grid, 2), az_grid, el_grid, 2)
    found = sorted(peaks)
    assert np.allclose(found, sorted(zip(az_t, el_t)), atol=1.0)
    with pytest.raises(ValueError):
        pl.planar_music_spectrum(r, nx, ny, 0.5, 0.5, az_grid, el_grid, 0)

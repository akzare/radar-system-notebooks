import numpy as np
import pytest

from radar_sim.waveforms import (
    lfm_chirp,
    mainlobe_halfwidth,
    matched_filter_taps,
    peak_sidelobe_db,
    pulse_compress,
    width_3db,
    windowed_chirp,
)

FS, B, T = 400e6, 100e6, 5e-6  # fs = 4 B so the sinc main lobe and its sidelobes are sampled finely; TBP = 500


def _echo(delay, n=6000):
    tx = lfm_chirp(B, T, FS)
    rx = np.zeros(n, dtype=complex)
    rx[delay : delay + tx.size] = tx
    return tx, rx


def test_compression_peaks_at_the_true_delay_with_gain_equal_to_the_pulse_length():
    tx, rx = _echo(777)
    out = np.abs(pulse_compress(rx, tx))
    assert int(out.argmax()) == 777
    assert abs(out.max() - tx.size) < 1e-6  # unit-amplitude samples: coherent gain N


def test_compressed_width_and_sidelobes_follow_lfm_theory():
    tx, rx = _echo(1000)
    out = pulse_compress(rx, tx)
    expected_width = 0.886 * FS / B  # -3 dB width of a sinc of bandwidth B, in samples
    assert abs(width_3db(out) - expected_width) <= 1.0  # integer sample count, so allow one sample
    assert abs(peak_sidelobe_db(out, mainlobe_halfwidth=int(1.2 * FS / B)) - (-13.26)) < 1.0  # sinc sidelobe level


def test_taylor_weighting_trades_sidelobes_for_resolution():
    tx, rx = _echo(1000)
    plain = pulse_compress(rx, tx)
    tapered = pulse_compress(rx, windowed_chirp(tx, "taylor", sll=35))
    assert peak_sidelobe_db(tapered, int(2.5 * FS / B)) < -30.0
    assert width_3db(tapered) > width_3db(plain)


def test_time_reversed_filter_recipe_does_not_compress():
    # The common mistake: np.correlate(rx, conj(tx[::-1])). It convolves the echo with the chirp, so the output
    # is a long chirp with a few percent of the coherent gain, not a short pulse with the full gain.
    tx, rx = _echo(500, n=4000)
    wrong = np.correlate(rx, matched_filter_taps(tx), mode="same")
    right = pulse_compress(rx, tx)
    assert np.abs(wrong).max() < 0.1 * tx.size
    assert np.abs(right).max() > 0.99 * tx.size
    assert width_3db(wrong) > 10 * width_3db(right)


def test_convolution_with_the_matched_filter_taps_equals_pulse_compress_up_to_a_shift():
    tx, rx = _echo(200, n=5000)
    conv = np.convolve(rx, matched_filter_taps(tx))  # full convolution: peak at delay + len(tx) - 1
    assert np.allclose(conv[tx.size - 1 : tx.size - 1 + rx.size], pulse_compress(rx, tx), atol=1e-8)


def test_stacked_records_are_compressed_independently():
    tx, _ = _echo(0)
    rx = np.zeros((3, 5000), dtype=complex)
    for i, d in enumerate((100, 400, 900)):
        rx[i, d : d + tx.size] = tx
    out = np.abs(pulse_compress(rx, tx))
    assert out.argmax(axis=1).tolist() == [100, 400, 900]


def test_invalid_arguments_raise():
    with pytest.raises(ValueError):
        lfm_chirp(100e6, 1e-6, 50e6)  # fs below the bandwidth: aliased sweep
    with pytest.raises(ValueError):
        lfm_chirp(-1.0, 1e-6, 50e6)
    with pytest.raises(ValueError):
        pulse_compress(np.zeros(10), np.ones(20))


def test_mainlobe_halfwidth_is_the_distance_to_the_first_null():
    tx, rx = _echo(1000)
    plain = pulse_compress(rx, tx)
    assert abs(mainlobe_halfwidth(plain) - FS / B) <= 1  # first null of the sinc at 1 / B
    tapered = pulse_compress(rx, windowed_chirp(tx, "taylor", sll=35))
    assert mainlobe_halfwidth(tapered) > mainlobe_halfwidth(plain)
    # measured from the first null, the unweighted sidelobe is the textbook -13.3 dB
    assert abs(peak_sidelobe_db(plain, mainlobe_halfwidth(plain)) - (-13.26)) < 0.5


def test_peak_sidelobe_db_needs_a_sample_outside_the_main_lobe():
    # Three samples, the peak in the middle. Without a main lobe the highest other sample is 0.5: 20 log10(0.5) dB.
    x = np.array([0.5, 1.0, 0.25])
    assert peak_sidelobe_db(x, 0) == pytest.approx(20.0 * np.log10(0.5), abs=1e-12)
    # Audit B6: a main lobe that covers every sample leaves no sidelobe; a clear error instead of NumPy's.
    with pytest.raises(ValueError, match="no sidelobe"):
        peak_sidelobe_db(x, 1)

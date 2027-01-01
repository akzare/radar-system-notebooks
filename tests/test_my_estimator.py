"""Tests of examples/my_estimator.py: exact answers from exact data, and a short scored run.

Reference: noise-free data. With exact calibration captures (calibration.exact_calibration) of an array
with gain, phase and position errors but no coupling, the closed-form fit must recover the errors relative
to element 0, and MUSIC with the fitted array must return the true angles from an exact covariance, where
the nominal array does not.
"""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

from radar_sim import array as ar
from radar_sim import array_model as am
from radar_sim import calibration as cb
from radar_sim import doa
from radar_sim import doa_score as ds

# Load the example as a module (examples/ is not a package).
_SPEC = importlib.util.spec_from_file_location("my_estimator", Path(__file__).resolve().parents[1] / "examples" / "my_estimator.py")
example = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(example)


def _array():
    """An 8-element array with seeded gain, phase and position errors at the expected size, no coupling."""
    rng = np.random.default_rng(7)
    log_gain = rng.uniform(-1.0, 1.0, 8) * am.GAIN_RANGE_DB * am.NEPER_PER_DB
    phase = np.radians(rng.uniform(-1.0, 1.0, 8) * am.PHASE_RANGE_DEG)
    position = rng.uniform(-1.0, 1.0, 8) * am.POSITION_RANGE_WAVELENGTHS
    return am.ArrayModel(8, 0.5, log_gain=tuple(log_gain), phase=tuple(phase), position=tuple(position))


def test_the_fit_recovers_the_errors_relative_to_element_0():
    """Exact captures: gain, phase and position of every element, minus element 0's, to 1e-9."""
    model = _array()
    fitted = example.fit_gain_phase_position(cb.exact_calibration(model), 8)
    for name in ("log_gain", "phase", "position"):
        true = np.asarray(getattr(model, name))
        assert np.asarray(getattr(fitted, name)) == pytest.approx(true - true[0], abs=1e-9)
    assert fitted.coupling is None


def test_exact_data_gives_the_true_angles():
    """Two sources on an exact covariance: within 0.01 deg with the fitted array, more than 0.1 deg off without."""
    model = _array()
    angles = np.array([-7.3, 5.5])
    a = model.steering(angles)
    # Exact covariance: power 100 per source, noise power 1 per element.
    r = a @ np.diag([100.0, 100.0]) @ a.conj().T + np.eye(8)
    found = example.estimate(r, cb.exact_calibration(model), 2)
    assert np.sort(found) == pytest.approx(angles, abs=0.01)
    # The same data through the nominal array misses the directions.
    nominal = am.ArrayModel(8, 0.5)
    naive = doa.spectrum_doa(lambda t: ar.music_spectrum(r, 0.5, t, 2), 2, nominal)
    assert np.max(np.abs(np.sort(naive) - angles)) > 0.1


def test_a_short_scored_run(capsys):
    """The example runs through the scorer on the six recorded conditions and prints the table."""
    scores = ds.score_estimator(example.estimate, trials=2)
    assert [s.cell_id for s in scores] == list(ds.DEFAULT_CELLS)
    assert all(s.estimator.trials == 2 for s in scores)
    assert example.main(["--trials", "2"]) == 0
    assert "Calibrated maximum likelihood" in capsys.readouterr().out

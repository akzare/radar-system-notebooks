"""Tests of radar_sim.doa_diagnostic: the frozen catalog, the scene, each method's inputs, the shared
calibration fits, the data checks, and checkpoint and resume of real (small) runs.

References: the plan's cell counts and IDs (section 5.10); snapshots rebuilt by hand from the same streams;
recording stand-ins for the estimators and the bound; the fits computed directly, trial by trial; a fit
whose result drifts with the calls before it, as SciPy's 'lm' solver did; planted anomalies for the data
checks; and uninterrupted runs as the reference of stopped, damaged, killed and resumed runs, compared byte
for byte (performance.json excepted, plan section 2.2 item 13).
"""

import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest

from radar_sim import array as ar
from radar_sim import array_model as am
from radar_sim import checkpoint as ck
from radar_sim import doa_diagnostic as dd

# The package source folder, for the command-line runs in child processes.
SRC = Path(__file__).resolve().parents[1] / "src"
# Three cheap cells of both studies, for the real runs below.
SMALL = ("s1_c02_one_k020_snr+00", "s1_c02_two06.4_k020_snr+00", "s2_all_x1.0_one_snr+10")
SMALL_ARGS = ["--trials", "2", "--cells", ",".join(SMALL)]
# Their two calibration conditions; with 2 trials each has one fit task, which runs before the cells.
SMALL_CONDITIONS = ("s1_none_x0.0", "s2_all_x1.0")
# A command-line run whose measurement waits after every cell, so that it can be killed between two cells.
SLOW_RUN = (
    "import sys, time\n"
    "from radar_sim import doa_diagnostic as dd\n"
    "def slow(cell_id, settings, checkpoint=None):\n"
    "    out = dd.measure_cell(cell_id, settings, checkpoint)\n"
    "    time.sleep(1.5)\n"
    "    return out\n"
    "sys.exit(dd.main(sys.argv[1:], measure=slow))\n"
)


def _settings(trials=2):
    """Settings of the small runs."""
    return dd.DiagnosticSettings(trials=trials)


def _cells(ids=SMALL):
    """Catalog cells by ID."""
    return [dd.CELLS_BY_ID[c] for c in ids]


def _repeatable(folder):
    """Every output file except performance.json, as bytes by relative path."""
    out = {}
    for path in sorted(Path(folder).rglob("*")):
        if path.is_file() and path.name != "performance.json":
            out[path.relative_to(folder).as_posix()] = path.read_bytes()
    return out


def _env():
    """The environment of a child process, with the package source on its path."""
    env = dict(os.environ)
    parts = [str(SRC)] + [p for p in env.get("PYTHONPATH", "").split(os.pathsep) if p]
    env["PYTHONPATH"] = os.pathsep.join(parts)
    return env


def _cli(args):
    """Run the command-line tool in a child process (one BLAS thread, as in real use)."""
    return subprocess.run([sys.executable, "-m", "radar_sim.doa_diagnostic", *args], env=_env(), capture_output=True, text=True, timeout=900)


def _all_keys(obj):
    """Every dictionary key anywhere in a JSON value."""
    if isinstance(obj, dict):
        return [k for key, value in obj.items() for k in [key] + _all_keys(value)]
    if isinstance(obj, list):
        return [k for value in obj for k in _all_keys(value)]
    return []


def _counting(measured):
    """A measurement that records which cells it measured."""

    def measure(cell_id, settings, checkpoint=None):
        """The real measurement, recorded."""
        measured.append(cell_id)
        return dd.measure_cell(cell_id, settings, checkpoint)

    return measure


def _task_files(folder, fits):
    """The task files in a checkpoint folder: those of the fit tasks (fits=True) or of the cells (fits=False)."""
    return [p for p in Path(folder).glob("*" + ck.TASK_SUFFIX) if p.name.startswith(dd.FIT_PREFIX) == fits]


@pytest.fixture(scope="module")
def small_results():
    """Two trials of each small cell, measured in this process."""
    settings = {"trials": 2, "seed": dd.ROOT_SEED, "quick": False}
    return {cell_id: dd.measure_cell(cell_id, settings) for cell_id in SMALL}


@pytest.fixture(scope="module")
def inprocess_reference(tmp_path_factory):
    """An uninterrupted run of the small cells in this process."""
    out = tmp_path_factory.mktemp("inprocess") / "run"
    dd.run_diagnostic(out, _settings(), _cells(), progress=None, memory=False)
    return out


@pytest.fixture(scope="module")
def cli_reference(tmp_path_factory):
    """An uninterrupted command-line run of the small cells, in one worker."""
    out = tmp_path_factory.mktemp("cli") / "run"
    result = _cli([*SMALL_ARGS, "--workers", "1", "--output", str(out)])
    assert result.returncode == 0, result.stdout + result.stderr
    return out


def test_the_catalog_holds_the_frozen_cells():
    cells = dd.catalog()
    ids = [c.cell_id for c in cells]
    # Plan section 5.10: 252 + 96 cells, every ID unique and safe as a file name.
    assert len(cells) == 348 and len(set(ids)) == 348
    assert sum(c.study == 1 for c in cells) == 252 and sum(c.study == 2 for c in cells) == 96
    assert all(ck.KEY_PATTERN.fullmatch(i) for i in ids)
    for cell_id in ("s1_c02_one_k020_snr-20", "s1_c60_two12.8_k200_snr+20", "s1_c02_two06.4_k020_snr+00", "s2_all_x1.0_two12.8_snr+10", "s2_none_x0.0_one_snr+00", "s2_coupling_x0.5_one_snr+20"):
        assert cell_id in ids
    # Study 2 has 16 conditions: scale 0 once, then 5 error sets at 3 scales.
    assert len({c.condition for c in cells if c.study == 2}) == 16
    # Quick mode: 16 cells (12 of Study 1, 4 of Study 2).
    quick = dd.quick_catalog()
    assert len(quick) == 16 and sum(c.study == 1 for c in quick) == 12
    assert {c.condition for c in quick} == {"s1_none_x0.0", "s2_all_x1.0", "s2_none_x0.0"}
    assert all(c.width_deg == 2.0 and c.snr_db in (0.0, 10.0) for c in quick if c.study == 1)


def test_cells_settings_and_patterns_are_validated():
    with pytest.raises(ValueError):
        dd.Cell(True, "none", 0.0, 0.0, 20, 1, 0.0, 2.0)
    # 'all' needs a scale above 0; 'none' needs scale 0.
    with pytest.raises(ValueError):
        dd.Cell(2, "all", 0.0, 0.0, 100, 1, 0.0, 60.0)
    with pytest.raises(ValueError):
        dd.Cell(1, "none", 0.0, float("nan"), 20, 1, 0.0, 2.0)
    # Two sources need a separation.
    with pytest.raises(ValueError):
        dd.Cell(1, "none", 0.0, 0.0, 20, 2, 0.0, 2.0)
    with pytest.raises(ValueError):
        dd.Cell(1, "none", 0.0, 0.0, 201, 1, 0.0, 2.0)
    with pytest.raises(ValueError):
        dd.DiagnosticSettings(trials=True)
    with pytest.raises(ValueError):
        dd.DiagnosticSettings(trials=0)
    with pytest.raises(ValueError):
        dd.DiagnosticSettings(quick=1)
    # A pattern that matches no cell is refused.
    with pytest.raises(ValueError, match="matches no cell"):
        dd.select_cells(dd.catalog(), ["s9_*"])
    assert [c.cell_id for c in dd.select_cells(dd.catalog(), ["s2_all_x1.0_*"])] == list(
        c.cell_id for c in dd.catalog() if c.condition == "s2_all_x1.0"
    )


def test_streams_depend_only_on_study_trial_and_name():
    a = dd.trial_streams(5, 1, 3)
    b = dd.trial_streams(5, 1, 3)
    draws = [a[name].uniform() for name in dd.STREAMS]
    assert draws == [b[name].uniform() for name in dd.STREAMS]
    # Each stream is its own; other trials and studies get other numbers.
    assert len(set(draws)) == len(dd.STREAMS)
    assert dd.trial_streams(5, 1, 4)["angles"].uniform() != draws[0]
    assert dd.trial_streams(5, 2, 3)["angles"].uniform() != draws[0]


def test_common_random_numbers_across_the_cells_of_a_study():
    # Study 1: the same u behind the center, and the same calibration captures, in every cell.
    a = dd.trial_inputs(dd.CELLS_BY_ID["s1_c02_one_k020_snr-20"], 4, dd.ROOT_SEED)
    b = dd.trial_inputs(dd.CELLS_BY_ID["s1_c60_two12.8_k200_snr+20"], 4, dd.ROOT_SEED)
    assert a["center"] / 2.0 == pytest.approx(b["center"] / 60.0, abs=1e-15)
    assert np.array_equal(a["cal"].covariances, b["cal"].covariances)
    # Study 2: the same error draws, scaled: the gains at scale 2 are four times those at scale 0.5.
    g = dd.trial_inputs(dd.CELLS_BY_ID["s2_gain_x0.5_one_snr+00"], 2, dd.ROOT_SEED)["model"]
    m = dd.trial_inputs(dd.CELLS_BY_ID["s2_all_x2.0_two12.8_snr+20"], 2, dd.ROOT_SEED)["model"]
    assert np.allclose(np.array(m.log_gain), 4.0 * np.array(g.log_gain))
    # Types that are off leave no trace.
    assert g.phase is None and g.position is None and g.coupling is None and m.coupling is not None


def test_snapshots_are_signals_of_power_p_through_the_true_array_plus_unit_noise():
    cell = dd.CELLS_BY_ID["s2_all_x1.0_two12.8_snr+10"]
    inputs = dd.trial_inputs(cell, 7, dd.ROOT_SEED)
    # Rebuild the snapshots by hand from the same streams: 2 x 200 signals and 8 x 200 noise, first 100 used.
    s = dd.trial_streams(dd.ROOT_SEED, 2, 7)
    sig = (s["signals"].normal(size=(2, 200)) + 1j * s["signals"].normal(size=(2, 200))) / np.sqrt(2.0)
    noise = (s["noise"].normal(size=(8, 200)) + 1j * s["noise"].normal(size=(8, 200))) / np.sqrt(2.0)
    a = inputs["model"].steering(inputs["angles"])
    x = a @ (np.sqrt(10.0) * sig[:, :100]) + noise[:, :100]
    assert np.allclose(inputs["r"], x @ x.conj().T / 100)
    # Two sources 12.8 deg apart, symmetric about the center; 10 dB is power 10.
    assert inputs["angles"][1] - inputs["angles"][0] == pytest.approx(12.8, abs=1e-12)
    assert inputs["angles"].mean() == pytest.approx(inputs["center"], abs=1e-12)
    assert inputs["power"] == pytest.approx(10.0)
    # The calibration captures follow the calibration rule.
    assert inputs["cal"].angles_deg == (-40.0, 0.0, 40.0) and inputs["cal"].n_snapshots == 100


def _hermitian(seed):
    """A random 8 x 8 sample covariance (not persymmetric, so forward-backward averaging changes it)."""
    rng = np.random.default_rng(seed)
    z = rng.normal(size=(8, 30)) + 1j * rng.normal(size=(8, 30))
    return z @ z.conj().T / 30


def test_each_method_uses_its_array_model_and_covariance(monkeypatch):
    seen = []

    def fake_ml(r, model, k, *args, **kwargs):
        """Records what maximum likelihood received."""
        seen.append(("ml", model, r, None))
        return np.zeros(k)

    def fake_spectrum(spectrum, k, model, *args, **kwargs):
        """Records what the spectrum search received."""
        seen.append(("spectrum", model, None, spectrum))
        return np.zeros(k)

    monkeypatch.setattr(dd.doa, "ml_doa", fake_ml)
    monkeypatch.setattr(dd.doa, "spectrum_doa", fake_spectrum)
    r = _hermitian(1)
    config = am.ArrayErrorConfig(gain=True, phase=True, position=True, coupling=True)
    plain, reg, true = (am.draw_array_errors(config, np.random.default_rng(s)) for s in (1, 2, 3))
    grid = np.linspace(-80.0, 80.0, 33)
    # Plan section 5.4: the array model and the covariance of every method.
    expected = {
        "bartlett": ("spectrum", dd.IDEAL, ar.bartlett_spectrum(r, 0.5, grid)),
        "music": ("spectrum", dd.IDEAL, ar.music_spectrum(ar.forward_backward(r), 0.5, grid, 1)),
        "ml": ("ml", dd.IDEAL, None),
        "music_plain": ("spectrum", plain, ar.music_spectrum(r, 0.5, grid, 1, model=plain)),
        "music_reg": ("spectrum", reg, ar.music_spectrum(r, 0.5, grid, 1, model=reg)),
        "ml_plain": ("ml", plain, None),
        "ml_reg": ("ml", reg, None),
        "oracle": ("ml", true, None),
    }
    for name, (kind, model, values) in expected.items():
        seen.clear()
        dd.run_method(name, r, 1, plain, reg, true)
        assert len(seen) == 1, name
        got_kind, got_model, got_r, got_spectrum = seen[0]
        # The very model object of that method (identity, not just equal values).
        assert got_kind == kind and got_model is model, name
        if kind == "ml":
            # Maximum likelihood gets the sample covariance itself.
            assert got_r is r, name
        else:
            assert np.allclose(got_spectrum(grid), values), name


def test_the_bound_prior_is_the_squared_scale_times_sigma1(monkeypatch):
    seen = {}

    def fake_clb(model, angles, power, noise_power, snapshots, prior, *args, **kwargs):
        """Records the prior of the calibration-limited bound."""
        seen["prior"] = np.array(prior)
        return np.ones(len(angles))

    monkeypatch.setattr(dd.cb, "calibration_limited_crb", fake_clb)
    cell = dd.CELLS_BY_ID["s2_all_x2.0_one_snr+10"]
    dd.trial_bounds(cell, dd.trial_inputs(cell, 0, dd.ROOT_SEED))
    assert np.allclose(seen["prior"], 4.0 * dd.SIGMA1)
    # At scale 0 the calibration-limited bound is the Cramer-Rao bound itself, in deg^2.
    cell0 = dd.CELLS_BY_ID["s2_none_x0.0_one_snr+10"]
    inputs = dd.trial_inputs(cell0, 0, dd.ROOT_SEED)
    crb, clb = dd.trial_bounds(cell0, inputs)
    assert np.array_equal(crb, clb)
    assert np.allclose(crb, ar.stochastic_crb(8, 0.5, inputs["angles"], 10.0, 1.0, 100) * np.degrees(1.0) ** 2)


def test_fit_blocks_cover_every_trial_once_and_their_keys_name_them():
    # Blocks of at most FIT_BLOCK trials, in order, covering every trial exactly once (also at the edges).
    for trials in (1, 2, 49, 50, 51, 120, 1000):
        blocks = dd.fit_blocks(trials)
        covered = [t for first, last in blocks for t in range(first, last + 1)]
        assert covered == list(range(trials)), trials
        assert all(1 <= last - first + 1 <= dd.FIT_BLOCK for first, last in blocks), trials
    # The full run: 20 blocks of 50 trials for each of the 17 conditions (Study 1 once, Study 2 sixteen times).
    assert len(dd.fit_blocks(1000)) == 20 and dd.fit_blocks(1000)[-1] == (950, 999)
    keys = dd.fit_task_keys(dd.catalog(), 1000)
    assert len(keys) == 340 == len(set(keys)) and len(dd.CONDITION_CELLS) == 17
    assert all(ck.KEY_PATTERN.fullmatch(k) for k in keys)
    assert keys[0] == "fits_s1_none_x0.0_t0000-0049" and keys[-1] == "fits_s2_all_x2.0_t0950-0999"
    # A key reads back as its condition and trials; text of no catalog condition is refused.
    assert dd.parse_fit_key("fits_s2_all_x1.0_t0050-0099") == ("s2_all_x1.0", 50, 99)
    for bad in ("fits_s2_all_x3.0_t0000-0049", "fits_s1_none_x0.0_t0000", "s2_all_x1.0_one_snr+10"):
        with pytest.raises(ValueError):
            dd.parse_fit_key(bad)
    # No cell ID looks like a fit-task key, so the two steps of a run cannot take each other's files.
    assert not any(c.cell_id.startswith(dd.FIT_PREFIX) for c in dd.catalog())
    # The condition of a fit task is fitted with the first cell of that condition in the catalog.
    assert all(cell.condition == condition for condition, cell in dd.CONDITION_CELLS.items())


def test_the_fits_of_a_trial_are_those_of_its_captures_in_every_cell_of_its_condition():
    a, _ = dd.trial_fits(dd.CELLS_BY_ID["s2_all_x1.0_one_snr+00"], 3, dd.ROOT_SEED)
    b, _ = dd.trial_fits(dd.CELLS_BY_ID["s2_all_x1.0_two12.8_snr+20"], 3, dd.ROOT_SEED)
    # Same array and captures in every cell of a condition (common random numbers), so the same fits.
    assert json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)
    # Reference: both fits computed directly on the trial's captures.
    inputs = dd.trial_inputs(dd.CELLS_BY_ID["s2_all_x1.0_one_snr+00"], 3, dd.ROOT_SEED)
    truth = dd.cb.true_parameters(inputs["model"])
    for name, fit in (("plain", dd.cb.fit_plain(inputs["cal"])), ("reg", dd.fit_regularized_d2(inputs["cal"]))):
        record = a[name]
        # The array rebuilt from the recorded parameters is the fitted array, bit for bit.
        assert am.model_from_parameters(record["eta"], 8, 0.5) == fit.model, name
        assert record["converged"] == int(fit.success) and record["nfev"] == fit.n_evaluations, name
        assert record["condition"] == fit.report.condition_number, name
        assert record["error"] == float(np.max(np.abs((np.array(fit.eta) - truth) / dd.PRIOR_STD))), name


def test_each_trial_of_a_cell_gets_the_fits_of_its_own_trial(small_results):
    cell_id = "s2_all_x1.0_one_snr+10"
    tab = dd.cell_table(small_results[cell_id])
    for trial in range(2):
        # Reference: the trial's fits, computed directly.
        records, _ = dd.trial_fits(dd.CELLS_BY_ID[cell_id], trial, dd.ROOT_SEED)
        for prefix in ("plain", "reg"):
            for part in ("converged", "nfev", "condition", "error"):
                assert tab[f"{prefix}_{part}"][trial] == records[prefix][part], (trial, prefix, part)


def test_the_repeat_check_flags_fits_that_depend_on_earlier_work(monkeypatch):
    cell = dd.CELLS_BY_ID["s2_all_x1.0_one_snr+10"]
    # The real fits repeat bit for bit.
    assert dd.fit_block(cell, 0, 1, dd.ROOT_SEED)["repeatable"] == 1
    real = dd.trial_fits
    calls = []

    def drifting(c, trial, seed):
        """The real fits, with an evaluation count that grows with the calls before it (as 'lm' drifted)."""
        records, seconds = real(c, trial, seed)
        calls.append(trial)
        records["plain"]["nfev"] += len(calls)
        return records, seconds

    monkeypatch.setattr(dd, "trial_fits", drifting)
    assert dd.fit_block(cell, 0, 1, dd.ROOT_SEED)["repeatable"] == 0
    # A cell measured with such fits records it in every trial, and only the check "Fits repeatable" fails.
    tab = dd.cell_table(dd.measure_cell(cell.cell_id, {"trials": 2, "seed": dd.ROOT_SEED, "quick": False}))
    assert np.all(tab["fits_repeatable"] == 0)
    assert {c.name for c in dd.data_checks([cell], {cell.cell_id: tab}) if not c.passed} == {"Fits repeatable"}


def test_a_fit_task_result_is_validated(small_results):
    cell = dd.CELLS_BY_ID["s2_all_x1.0_one_snr+10"]
    key = dd.fit_key(cell.condition, 0, 1)
    value = json.loads(json.dumps(dd.fit_block(cell, 0, 1, dd.ROOT_SEED)))
    assert dd.validate_task(key, value, 2) is None
    # Another trial count (the block is not one of the run's), a missing trial, or a short parameter list.
    assert dd.validate_task(key, value, 3) is not None
    short = dict(value, rows=value["rows"][:1])
    assert dd.validate_task(key, short, 2) is not None
    value["rows"][1]["reg"]["eta"] = value["rows"][1]["reg"]["eta"][:-1]
    assert dd.validate_task(key, value, 2) == "a fit record has the wrong number of parameters"
    # A cell's key is checked as a cell.
    assert dd.validate_task(SMALL[0], small_results[SMALL[0]], 2) is None


def test_a_measured_cell_is_complete_and_passes_every_data_check(small_results):
    for cell_id, value in small_results.items():
        assert dd.validate_cell_result(cell_id, value, 2) is None
        # Every value is JSON-ready (the checkpoint stores JSON).
        json.dumps(value)
    tables = {k: dd.cell_table(v) for k, v in small_results.items()}
    assert [c.name for c in dd.data_checks(_cells(), tables) if not c.passed] == []
    # Both fits' convergence is recorded for every trial, and every fit task repeated its fits.
    for tab in tables.values():
        assert set(np.unique(tab["plain_converged"])) <= {0.0, 1.0}
        assert set(np.unique(tab["reg_converged"])) <= {0.0, 1.0}
        assert np.all(tab["fits_repeatable"] == 1)


def test_validation_refuses_incomplete_results(small_results):
    value = json.loads(json.dumps(small_results[SMALL[0]]))
    assert dd.validate_cell_result(SMALL[1], value, 2) == "it names another cell"
    assert dd.validate_cell_result(SMALL[0], value, 3) is not None
    value["rows"] = value["rows"][:1]
    assert dd.validate_cell_result(SMALL[0], value, 2) is not None


@pytest.mark.parametrize(
    "cell_id, column, change, check",
    [
        ("s2_all_x1.0_one_snr+10", "noise_power_ratio", lambda v: v + 0.5, "Realized SNR"),
        ("s2_all_x1.0_one_snr+10", "inputs_identical", lambda v: 0 * v, "Identical inputs"),
        ("s2_all_x1.0_one_snr+10", "err_phase_deg_max", lambda v: v + 20.0, "Array errors"),
        # A calibration-limited bound of 0 lies below every Cramer-Rao bound.
        ("s2_all_x1.0_one_snr+10", "clb_0", lambda v: 0.0 * v, "Bounds"),
        ("s2_all_x1.0_one_snr+10", "cal_snr_ratio", lambda v: v + 0.5, "Calibration"),
        ("s1_c02_one_k020_snr+00", "oracle_0", lambda v: v + 1e-9, "Study 1 oracle"),
        ("s1_c02_one_k020_snr+00", "center", lambda v: v + 10.0, "Angles"),
        ("s1_c02_one_k020_snr+00", "crb_0", lambda v: np.nan * v, "No NaN"),
        # The evaluation count, not the condition number: at zero coupling that is huge, and adding 1 would not change it.
        ("s1_c02_one_k020_snr+00", "plain_nfev", lambda v: v + 1.0, "Common random numbers"),
        # Fits from a fit task whose repeated fit differed.
        ("s1_c02_one_k020_snr+00", "fits_repeatable", lambda v: 0 * v, "Fits repeatable"),
    ],
)
def test_the_data_checks_catch_planted_anomalies(small_results, cell_id, column, change, check):
    tables = {k: dd.cell_table(v) for k, v in small_results.items()}
    tables[cell_id][column] = change(tables[cell_id][column])
    failed = {c.name for c in dd.data_checks(_cells(), tables) if not c.passed}
    assert check in failed


def test_a_run_fits_each_condition_once_and_its_cells_read_those_fits(tmp_path, monkeypatch, inprocess_reference):
    real = dd.trial_fits
    calls = []

    def counted(cell, trial, seed):
        """The real fits, recorded by condition and trial."""
        calls.append((cell.condition, trial))
        return real(cell, trial, seed)

    monkeypatch.setattr(dd, "trial_fits", counted)
    dd.run_diagnostic(tmp_path / "r", _settings(), _cells(), progress=None, memory=False)
    # Each trial of each condition once, then the block's first trial again (the repeat check); the cells fit nothing.
    expected = []
    for condition in SMALL_CONDITIONS:
        expected += [(condition, 0), (condition, 1), (condition, 0)]
    assert calls == expected
    assert _repeatable(tmp_path / "r") == _repeatable(inprocess_reference)


def test_a_stopped_run_resumes_to_byte_identical_outputs(tmp_path, inprocess_reference):
    settings, cells = _settings(), _cells()
    started = []

    def stop_at_second(cell_id, s, checkpoint=None):
        """The real measurement, stopped (as by Ctrl+C) when the second cell starts."""
        if started:
            raise KeyboardInterrupt
        started.append(cell_id)
        return dd.measure_cell(cell_id, s, checkpoint)

    with pytest.raises(KeyboardInterrupt):
        dd.run_diagnostic(tmp_path / "b", settings, cells, measure=stop_at_second, progress=None, memory=False)
    # Both fit tasks and one finished cell are kept; no output exists yet.
    assert not (tmp_path / "b").exists()
    assert len(_task_files(tmp_path / "b.checkpoint", fits=True)) == len(SMALL_CONDITIONS)
    assert len(_task_files(tmp_path / "b.checkpoint", fits=False)) == 1
    # Without resume the stopped run is refused, so its finished cells are never discarded by mistake.
    with pytest.raises(FileExistsError, match="--resume"):
        dd.run_diagnostic(tmp_path / "b", settings, cells, progress=None, memory=False)
    # Other settings cannot continue it.
    with pytest.raises(ck.FingerprintMismatch):
        dd.run_diagnostic(tmp_path / "b", _settings(trials=3), cells, resume=True, progress=None, memory=False)
    measured, lines = [], []
    dd.run_diagnostic(tmp_path / "b", settings, cells, resume=True, measure=_counting(measured), progress=lines.append, memory=False)
    # Nothing is fitted again, only the missing cells ran, the checkpoint is gone, and the outputs equal the uninterrupted run's.
    assert measured == [c.cell_id for c in cells[1:]]
    assert lines[:2] == ["resuming: 2 of 2 tasks were finished earlier, 0 to go", "resuming: 1 of 3 tasks were finished earlier, 2 to go"]
    assert not (tmp_path / "b.checkpoint").exists()
    assert _repeatable(tmp_path / "b") == _repeatable(inprocess_reference)


def test_a_damaged_fit_task_file_is_fitted_again(tmp_path, monkeypatch, inprocess_reference):
    settings, cells = _settings(), _cells()

    def stop_at_first(cell_id, s, checkpoint=None):
        """Stops the run (as by Ctrl+C) when the first cell starts, after every fit task."""
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        dd.run_diagnostic(tmp_path / "b", settings, cells, measure=stop_at_first, progress=None, memory=False)
    # Cut the fit task of the Study 2 condition in half, as a disk error might.
    path = tmp_path / "b.checkpoint" / (dd.fit_key("s2_all_x1.0", 0, 1) + ck.TASK_SUFFIX)
    text = path.read_text(encoding="utf-8")
    path.write_text(text[: len(text) // 2], encoding="utf-8")
    real = dd.trial_fits
    calls = []

    def counted(cell, trial, seed):
        """The real fits, recorded by condition and trial."""
        calls.append((cell.condition, trial))
        return real(cell, trial, seed)

    monkeypatch.setattr(dd, "trial_fits", counted)
    lines = []
    dd.run_diagnostic(tmp_path / "b", settings, cells, resume=True, progress=lines.append, memory=False)
    # It is reported and fitted again, alone, with the same result.
    assert any(line.startswith(f"damaged task file {path.name}") for line in lines)
    assert calls == [("s2_all_x1.0", 0), ("s2_all_x1.0", 1), ("s2_all_x1.0", 0)]
    assert _repeatable(tmp_path / "b") == _repeatable(inprocess_reference)


def test_a_damaged_task_file_is_measured_again(tmp_path, inprocess_reference):
    settings, cells = _settings(), _cells()
    started = []

    def stop_at_third(cell_id, s, checkpoint=None):
        """The real measurement, stopped when the third cell starts."""
        if len(started) == 2:
            raise KeyboardInterrupt
        started.append(cell_id)
        return dd.measure_cell(cell_id, s, checkpoint)

    with pytest.raises(KeyboardInterrupt):
        dd.run_diagnostic(tmp_path / "b", settings, cells, measure=stop_at_third, progress=None, memory=False)
    # Cut the first task file in half, as a disk error might.
    path = tmp_path / "b.checkpoint" / (cells[0].cell_id + ck.TASK_SUFFIX)
    text = path.read_text(encoding="utf-8")
    path.write_text(text[: len(text) // 2], encoding="utf-8")
    measured, lines = [], []
    dd.run_diagnostic(tmp_path / "b", settings, cells, resume=True, measure=_counting(measured), progress=lines.append, memory=False)
    # It is reported and measured again, with the same result.
    assert any(line.startswith(f"damaged task file {path.name}") for line in lines)
    assert measured == [cells[0].cell_id, cells[2].cell_id]
    assert _repeatable(tmp_path / "b") == _repeatable(inprocess_reference)


def test_a_failed_output_check_keeps_the_checkpoint_and_publishes_nothing(tmp_path, monkeypatch):
    def broken(*args):
        """An output that does not read back as written."""
        raise RuntimeError("an output does not read back")

    monkeypatch.setattr(dd, "verify_outputs", broken)
    with pytest.raises(RuntimeError):
        dd.run_diagnostic(tmp_path / "c", _settings(), _cells(SMALL[:1]), progress=None, memory=False)
    # No output under the real name; the finished cells and the partial outputs are kept.
    assert not (tmp_path / "c").exists()
    assert (tmp_path / "c.checkpoint").exists() and (tmp_path / "c.partial").exists()


def test_main_refuses_an_existing_output_and_a_pattern_that_matches_nothing(tmp_path, capsys):
    out = tmp_path / "run"
    out.mkdir()
    assert dd.main(["--output", str(out), "--trials", "2", "--cells", SMALL[0], "--workers", "1"]) == 2
    assert "already exists" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        dd.main(["--output", str(tmp_path / "x"), "--cells", "s9_*"])


def test_main_writes_the_outputs_and_a_manifest_without_timestamps_or_paths(tmp_path, capsys):
    out = tmp_path / "out_7f3a"
    chosen = (SMALL[0], SMALL[2])
    assert dd.main(["--output", str(out), "--trials", "2", "--cells", ",".join(chosen), "--workers", "1"]) == 0
    printed = capsys.readouterr().out
    # One progress line per fit task, then one per cell, with the count; the data checks pass.
    assert printed.startswith("2 fit tasks, then 2 cells x 2 trials, 1 workers")
    assert f"[1/2] {dd.fit_key('s1_none_x0.0', 0, 1)}: converged" in printed and ", repeatable (" in printed
    assert f"[1/2] {chosen[0]}: outliers" in printed and f"[2/2] {chosen[1]}: outliers" in printed
    assert "Data checks: all passed" in printed
    names = sorted(p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file())
    assert names == sorted(["manifest.json", "report.md", "performance.json"] + [f"cells/{c}.csv" for c in chosen])
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    text = json.dumps(manifest)
    # Nothing that differs between a resumed and an uninterrupted run: no path, no workers, no time.
    assert "out_7f3a" not in text and "--output" not in text and "--workers" not in text and "--resume" not in text
    assert not any(word in key.lower() for key in _all_keys(manifest) for word in ("time", "date"))
    assert manifest["command"] == f"python -m radar_sim.doa_diagnostic --trials 2 --cells {','.join(chosen)}"
    assert re.fullmatch(r"[0-9a-f]{64}", manifest["source_digest"])
    # The solver of both fits and the trials per fit task are recorded.
    assert manifest["calibration"]["solver"] == "trf" and manifest["calibration"]["fit_task_trials"] == 50
    report = (out / "report.md").read_text(encoding="utf-8")
    # The data checks come first.
    assert report.index("## Data checks") < report.index("## Calibration fits") < report.index("## Study 1")
    # Every row of the data-check table has three cells: the pipes in a limit such as "|c| <= w" are escaped.
    table = report.split("## Data checks\n\n", 1)[1].split("\n\n", 1)[0].splitlines()
    assert len(table) == 2 + len(dd.CELL_CHECKS) + 1
    assert all(len(re.findall(r"(?<!\\)\|", line)) == 4 for line in table)
    assert "| Angles | \\|c\\| <= w;" in report
    # Run times and memory go to performance.json only.
    perf = json.loads((out / "performance.json").read_text(encoding="utf-8"))
    assert set(perf["memory_peak_kib"]) == set(dd.MEMORY_CELLS)
    assert all(v > 0 for peaks in perf["memory_peak_kib"].values() for v in peaks.values())
    assert set(perf["seconds_per_trial"]) == set(chosen)
    assert set(perf["seconds_per_trial"][chosen[0]]) == set(dd.TIMED_PARTS)
    # The fits are timed once per condition, not in the cells.
    assert set(perf["fit_seconds_per_trial"]) == set(SMALL_CONDITIONS)
    assert all(set(parts) == set(dd.FIT_TIMED_PARTS) for parts in perf["fit_seconds_per_trial"].values())
    assert not set(dd.FIT_TIMED_PARTS) & set(dd.TIMED_PARTS)


def test_the_number_of_workers_does_not_change_the_results(tmp_path, cli_reference):
    out = tmp_path / "two_workers"
    result = _cli([*SMALL_ARGS, "--workers", "2", "--output", str(out)])
    assert result.returncode == 0, result.stdout + result.stderr
    assert _repeatable(out) == _repeatable(cli_reference)


def test_a_killed_run_resumes_to_the_outputs_of_an_uninterrupted_run(tmp_path, cli_reference):
    out = tmp_path / "killed"
    args = [*SMALL_ARGS, "--workers", "1", "--output", str(out)]
    proc = subprocess.Popen([sys.executable, "-c", SLOW_RUN, *args], env=_env(), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    checkpoint = tmp_path / "killed.checkpoint"
    deadline = time.monotonic() + 300
    try:
        # Wait for the first finished cell (the fit tasks come first), then kill the process without warning
        # (as a crash or a reboot would).
        while not _task_files(checkpoint, fits=False):
            assert proc.poll() is None, "the run ended before its first cell was saved"
            assert time.monotonic() < deadline, "no cell was saved in time"
            time.sleep(0.05)
    finally:
        proc.kill()
        proc.wait(timeout=60)
    assert not out.exists()
    done = len(_task_files(checkpoint, fits=False))
    assert 1 <= done < len(SMALL)
    assert len(_task_files(checkpoint, fits=True)) == len(SMALL_CONDITIONS)
    # The same command with --resume fits nothing again and measures only the missing cells.
    result = _cli([*args, "--resume"])
    assert result.returncode == 0, result.stdout + result.stderr
    assert "resuming: 2 of 2 tasks were finished earlier, 0 to go" in result.stdout
    assert f"resuming: {done} of {len(SMALL)} tasks were finished earlier" in result.stdout
    assert not checkpoint.exists()
    assert _repeatable(out) == _repeatable(cli_reference)

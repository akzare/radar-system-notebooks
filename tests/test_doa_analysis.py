"""Tests of radar_sim.doa_analysis on synthetic run folders whose metrics are known in advance.

The synthetic runs are written with the diagnostic's own writer (doa_diagnostic.write_outputs), so the
analysis reads exactly the files a real run writes. Their values are chosen to give every metric a closed
form: each method has a fixed error in every trial, the bounds are fixed numbers, and a few outliers, a
missing estimate and an unconverged fit are planted. The gate rules are also tested at their limits on
hand-made metrics.

doa_diagnostic.TRIALS is patched to 10 here, so a 10-trial run of every catalog cell counts as a full run
and the gate is read (1,000 trials would make the synthetic runs slow).
"""

import json
import math
import re

import numpy as np
import pytest

from radar_sim import doa_analysis as da
from radar_sim import doa_diagnostic as dd
from radar_sim import doa_metrics as dm

# Trials per cell of the synthetic runs (the patched full-run trial count).
T = 10
# u = c / w of each trial: symmetric about 0, so the mean-center check passes; the same u in every cell.
U = np.linspace(-0.9, 0.9, T)
# Error (deg) of each method in every trial: method 5b is 1 deg off, the oracle 0.5 deg.
ERROR = {"bartlett": 0.8, "music": 0.7, "ml": 0.6, "music_plain": 0.9, "music_reg": 0.85, "ml_plain": 1.2, "ml_reg": 1.0, "oracle": 0.5}
# The error (deg) of a planted outlier, above the 6.4 deg limit.
FAR = 10.0
# Bound of every source (deg^2): the Cramer-Rao bound, and the calibration-limited bound with array errors.
CRB = 0.04
CLB = 0.25
# Planted: three outliers of method 2 in one gate cell; one of two estimates of method 4a in another.
OUTLIER_CELL, OUTLIER_METHOD, OUTLIER_TRIALS = "s2_all_x1.0_one_snr+00", "music", (0, 1, 2)
MISSING_CELL, MISSING_METHOD, MISSING_TRIAL = "s2_all_x1.0_two12.8_snr+00", "music_plain", 4
# The plain fit does not converge in this trial, in every condition.
UNCONVERGED_TRIAL = 3


@pytest.fixture(autouse=True)
def ten_trials_are_a_full_run(monkeypatch):
    """In every test, a run of 10 trials per cell counts as full."""
    monkeypatch.setattr(dd, "TRIALS", T)


def _method_error(cell, method, trial):
    """The planted error (deg) of one method in one trial of one cell."""
    if cell.study == 1:
        # Method 1 is an outlier below 0 dB, so its threshold is 0 dB on every Study 1 curve.
        if method == "bartlett" and cell.snr_db < 0:
            return FAR
        # In Study 1 the oracle equals method 3 exactly (a data check).
        if method == "oracle":
            return ERROR["ml"]
    if cell.cell_id == OUTLIER_CELL and method == OUTLIER_METHOD and trial in OUTLIER_TRIALS:
        return FAR
    return ERROR[method]


def _fake_cell(cell):
    """A cell result in measure_cell's format: it passes every data check and gives known metrics."""
    config = dd.error_config(cell)
    rows = []
    for t in range(T):
        # The center from the shared u; two sources symmetric about it.
        center = float(cell.width_deg * U[t])
        half = cell.separation_deg / 2.0
        truth = [center] if cell.sources == 1 else [center - half, center + half]
        values = {
            "trial": t,
            "true_0": truth[0],
            "true_1": truth[1] if cell.sources == 2 else math.nan,
            "center": center,
            "inside_span": int(all(abs(a) <= dd.CALIBRATED_SPAN_DEG for a in truth)),
            # Realized powers exactly at their settings.
            "signal_power_ratio": 1.0,
            "noise_power_ratio": 1.0,
            "cal_rule_ok": 1,
            "cal_snr_ratio": 1.0,
            "input_digest": "0123456789abcdef",
            "inputs_identical": 1,
        }
        for name, switch in dd.ERROR_SWITCH.items():
            # A type that is on: half its range at most, and exactly the expected mean square (sW)^2 / 3.
            w = config.scale * dd.ERROR_RANGES[name] if getattr(config, switch) else 0.0
            values[f"err_{name}_max"] = 0.5 * w
            values[f"err_{name}_ms"] = w**2 / 3.0
        for fit, converged in (("plain", int(t != UNCONVERGED_TRIAL)), ("reg", 1)):
            # The same fit values in every cell of a condition (common random numbers).
            values[f"{fit}_converged"] = converged
            values[f"{fit}_nfev"] = 20 + t
            values[f"{fit}_condition"] = 50.0 + t
            values[f"{fit}_error"] = 0.1 * (t + 1)
        # Every fit task repeated its fits bit for bit.
        values["fits_repeatable"] = 1
        # No array errors: the calibration-limited bound is the Cramer-Rao bound.
        clb = CLB if cell.scale > 0 else CRB
        for j in range(dd.MAX_SOURCES):
            values[f"crb_{j}"] = CRB if j < cell.sources else math.nan
            values[f"clb_{j}"] = clb if j < cell.sources else math.nan
        for method in dd.METHODS:
            e = _method_error(cell, method, t)
            est = [a + e for a in truth]
            if cell.cell_id == MISSING_CELL and method == MISSING_METHOD and t == MISSING_TRIAL:
                # Only one of the two estimates was found.
                est = est[:1]
            values[f"{method}_found"] = len(est)
            values[f"{method}_0"] = est[0]
            values[f"{method}_1"] = est[1] if len(est) == 2 else math.nan
        rows.append([values[c] for c in dd.COLUMNS])
    seconds = {part: 0.001 * T for part in dd.TIMED_PARTS}
    return {"cell": cell.cell_id, "columns": list(dd.COLUMNS), "rows": rows, "timing": {"trials": T, "seconds": seconds}}


def _write_run(folder, cells, settings=None, change=None):
    """Write a synthetic run folder with the diagnostic's own writer; change(results) can plant anomalies first."""
    settings = settings or dd.DiagnosticSettings(trials=T)
    cells = tuple(cells)
    results = {cell.cell_id: _fake_cell(cell) for cell in cells}
    if change is not None:
        change(results)
    manifest = dd.build_manifest(settings, cells)
    performance = dd.build_performance(results, {}, 1, None, 0.0)
    folder.mkdir(parents=True)
    dd.write_outputs(folder, manifest, "synthetic run\n", results, performance)
    return folder


def _gate_cells():
    """The six gate cells, in catalog order."""
    return [dd.CELLS_BY_ID[c] for c in da.GATE_CELLS]


def _snapshot(folder):
    """Every file of a folder as bytes, by relative path."""
    return {p.relative_to(folder).as_posix(): p.read_bytes() for p in sorted(folder.rglob("*")) if p.is_file()}


def _noisy(results):
    """Plant a realized noise power 50 % above its setting in every trial of one cell."""
    i = dd.COLUMNS.index("noise_power_ratio")
    for row in results["s2_all_x1.0_one_snr+10"]["rows"]:
        row[i] = 1.5


@pytest.fixture(scope="module")
def full_run(tmp_path_factory):
    """A synthetic 10-trial run of every catalog cell."""
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(dd, "TRIALS", T)
        return _write_run(tmp_path_factory.mktemp("full") / "run", dd.catalog())


@pytest.fixture(scope="module")
def full_analysis(full_run):
    """The analysis of the full synthetic run."""
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(dd, "TRIALS", T)
        return da.analyze([full_run])


def test_the_gate_is_frozen_on_the_six_cells_with_all_errors_at_scale_1():
    assert da.GATE_CELLS == (
        "s2_all_x1.0_one_snr+00",
        "s2_all_x1.0_one_snr+10",
        "s2_all_x1.0_one_snr+20",
        "s2_all_x1.0_two12.8_snr+00",
        "s2_all_x1.0_two12.8_snr+10",
        "s2_all_x1.0_two12.8_snr+20",
    )
    assert da.GATE_METHOD == "ml_reg"


@pytest.mark.parametrize(
    "ratio, low, diff, diff_low, rmse_room, outlier_room",
    [
        # Both RMSE limits met: 1.5 exactly, lower limit above 1.2.
        (1.5, 1.21, 0.0, 0.0, True, False),
        # Just below 1.5.
        (1.49, 1.3, 0.0, 0.0, False, False),
        # The lower limit must be above 1.2, not equal to it.
        (2.0, 1.2, 0.0, 0.0, False, False),
        # Outlier rule: 5 points above the oracle exactly, the difference's interval above 0.
        (1.0, 0.9, 0.05, 0.001, False, True),
        # 4.9 points are not enough.
        (1.0, 0.9, 0.049, 0.01, False, False),
        # NaN fails the RMSE rule; an interval that touches 0 fails the outlier rule.
        (math.nan, math.nan, 0.06, 0.0, False, False),
    ],
)
def test_the_gate_rules_at_their_limits(ratio, low, diff, diff_low, rmse_room, outlier_room):
    # Five cells without room, and one cell with the values under test.
    plain = {"bound_ratio": 1.0, "bound_ratio_ci": [0.9, 1.1], "rate_minus_oracle": 0.0, "rate_minus_oracle_ci": [0.0, 0.0]}
    metrics = {cell_id: {"ml_reg": dict(plain)} for cell_id in da.GATE_CELLS}
    metrics[da.GATE_CELLS[2]]["ml_reg"] = {"bound_ratio": ratio, "bound_ratio_ci": [low, 3.0], "rate_minus_oracle": diff, "rate_minus_oracle_ci": [diff_low, 0.2]}
    gate = da.gate_result(metrics, True, [])
    row = gate["cells"][2]
    assert row["cell"] == da.GATE_CELLS[2]
    assert (row["rmse_room"], row["outlier_room"]) == (rmse_room, outlier_room)
    # The gate passes when any cell has room.
    assert gate["passed"] is (rmse_room or outlier_room)
    # A run that cannot decide gives no decision at all.
    assert da.gate_result(metrics, False, ["a reason"])["passed"] is None


def test_a_full_run_is_read_and_its_metrics_have_their_closed_forms(full_analysis):
    a = full_analysis
    assert all(check["passed"] for check in a["data_checks"])
    assert a["full_run"] is True and a["gate"]["readable"] is True and a["gate"]["reasons"] == []
    # Method 5b: error 1 deg over a bound of 0.25 deg^2 gives an RMSE ratio of exactly 2 in every cell and resample.
    assert a["gate"]["passed"] is True and len(a["gate"]["cells"]) == 6
    for row in a["gate"]["cells"]:
        assert row["bound_ratio"] == pytest.approx(2.0, rel=1e-9)
        assert row["bound_ratio_ci"] == pytest.approx([2.0, 2.0], rel=1e-9)
        assert row["rmse_room"] is True and row["outlier_room"] is False and row["room"] is True
    m = a["cells"]["s2_all_x1.0_two12.8_snr+10"]["methods"]["ml_reg"]
    assert m["rmse_deg"] == pytest.approx(1.0, rel=1e-9) and m["bias_deg"] == pytest.approx(1.0, rel=1e-9)
    # 1 deg over the oracle's 0.5 deg, and over the Cramer-Rao bound of 0.04 deg^2: sqrt(1 / 0.04) = 5.
    assert m["oracle_ratio"] == pytest.approx(2.0, rel=1e-9) and m["crb_ratio"] == pytest.approx(5.0, rel=1e-9)
    assert m["outliers"] == 0 and m["kept"] == T
    # Planted outliers: 3 of 10, with the Wilson interval, 0.3 above the oracle; the RMSE uses the other 7.
    o = a["cells"][OUTLIER_CELL]["methods"][OUTLIER_METHOD]
    assert (o["outliers"], o["kept"]) == (3, 7) and o["outlier_rate"] == pytest.approx(0.3)
    assert o["outlier_rate_ci"] == pytest.approx(list(dm.wilson_interval(3, 10)))
    assert o["rate_minus_oracle"] == pytest.approx(0.3) and o["rmse_deg"] == pytest.approx(0.7, rel=1e-9)
    # A missing estimate makes its trial an outlier.
    assert a["cells"][MISSING_CELL]["methods"][MISSING_METHOD]["outliers"] == 1


def test_thresholds_calibration_and_span_of_the_full_run(full_analysis):
    a = full_analysis
    # 12 Study 1 curves (2 widths, 3 source sets, 2 snapshot counts) times 8 methods.
    assert len(a["thresholds"]) == 96
    for entry in a["thresholds"]:
        if entry["method"] == "bartlett":
            # Outliers below 0 dB only: the threshold is 0 dB in the data and in every resample.
            assert (entry["threshold_db"], entry["label"], entry["interval_db"]) == (0.0, "+0 dB", [0.0, 0.0])
        else:
            assert entry["label"] == "at or below -20 dB"
    # One calibration entry per condition: Study 1, and the 16 conditions of Study 2.
    assert len(a["calibration"]) == 17
    for entry in a["calibration"].values():
        # The plain fit did not converge in one trial of ten; the regularized fit always did.
        assert entry["plain"]["converged"] == T - 1 and entry["reg"]["converged"] == T
        assert entry["plain"]["converged_ci"] == pytest.approx(list(dm.wilson_interval(T - 1, T)))
        # Condition numbers 50 to 59: the 5th and 95th percentiles by nearest rank.
        assert entry["plain"]["condition_percentiles"][0] == 50.0 and entry["plain"]["condition_percentiles"][2] == 59.0
    # Width 60: centers -54, -42, -30, ..., 54 deg, so 6 of 10 trials have their sources inside +/-40 deg.
    span = a["span"]["s2_all_x1.0_one_snr+10"]
    assert span["share_inside"] == pytest.approx(0.6)
    assert (span["inside"]["trials"], span["outside"]["trials"]) == (6, 4)
    assert span["inside"]["rmse_deg"] == pytest.approx(1.0, rel=1e-9)
    # Width-60 cells only: 126 in Study 1, 96 in Study 2.
    assert len(a["span"]) == 222
    # The sanity rows of plan section 5.8, and the run times of the run.
    assert len(a["sanity"]) == 7
    assert a["performance"][0]["available"] is True and set(a["performance"][0]["seconds_per_trial"]) == {"study1", "study2"}


def test_the_report_opens_with_the_gate(full_analysis):
    text = da.render_markdown(full_analysis)
    assert text.index("## Gate") < text.index("## Data checks") < text.index("## Study 1")
    assert "**Gate PASSES.**" in text
    # Every row of the data-check table has three cells: the pipes in a limit such as "|c| <= w" are escaped.
    table = text.split("## Data checks (recomputed from the per-trial results)\n\n", 1)[1].split("\n\n", 1)[0].splitlines()
    assert len(table) == 2 + len(dd.CELL_CHECKS) + 1
    assert all(len(re.findall(r"(?<!\\)\|", line)) == 4 for line in table)
    # The fits' times get their own table, once per condition.
    assert "The fits, once per condition:" in text
    # The known limits follow the data checks and precede the studies' tables; the current version has none.
    assert text.index("## Data checks") < text.index("## Known limits") < text.index("## Study 1")
    limits = text.split("## Known limits", 1)[1].split("\n## ", 1)[0]
    assert "None known for this benchmark version." in limits


def test_a_failed_data_check_keeps_the_gate_unread(tmp_path):
    run = _write_run(tmp_path / "run", dd.catalog(), change=_noisy)
    a = da.analyze([run])
    failed = [c["name"] for c in a["data_checks"] if not c["passed"]]
    assert failed == ["Realized SNR"]
    # Complete in every other respect, but not read.
    assert a["full_run"] is True
    assert a["gate"]["readable"] is False and a["gate"]["passed"] is None
    assert a["gate"]["reasons"] == ["a data check failed"]
    assert "**Not read**, because a data check failed." in da.render_markdown(a)


def test_partial_and_quick_runs_are_not_read(tmp_path):
    partial = da.analyze([_write_run(tmp_path / "partial", _gate_cells())])
    assert partial["gate"]["reasons"] == ["342 of the 348 cells are missing"] and partial["gate"]["passed"] is None
    quick = da.analyze([_write_run(tmp_path / "quick", _gate_cells(), settings=dd.DiagnosticSettings(trials=T, quick=True))])
    assert quick["gate"]["reasons"] == ["it is a --quick run", "342 of the 348 cells are missing"]
    other_seed = da.analyze([_write_run(tmp_path / "seed", _gate_cells(), settings=dd.DiagnosticSettings(trials=T, seed=7))])
    assert other_seed["gate"]["reasons"][0] == f"it uses seed 7, not the frozen {dd.ROOT_SEED}"
    # A data check that fails is a reason of its own, also next to others.
    noisy = da.analyze([_write_run(tmp_path / "noisy", _gate_cells(), change=_noisy)])
    assert noisy["gate"]["reasons"] == ["342 of the 348 cells are missing", "a data check failed"]


def test_runs_of_the_same_experiment_merge_into_the_full_run(tmp_path, full_analysis):
    study1 = _write_run(tmp_path / "s1", [c for c in dd.catalog() if c.study == 1])
    study2 = _write_run(tmp_path / "s2", [c for c in dd.catalog() if c.study == 2])
    merged = da.analyze([study2, study1])
    assert merged["gate"]["passed"] is True
    # The same metrics as from one run (NaN does not equal itself, so the JSON texts are compared).
    assert json.dumps(merged["cells"], sort_keys=True) == json.dumps(full_analysis["cells"], sort_keys=True)
    assert list(merged["cells"]) == [c.cell_id for c in dd.catalog()]


def test_runs_that_overlap_or_differ_are_not_merged(tmp_path):
    a = _write_run(tmp_path / "a", _gate_cells()[:3])
    b = _write_run(tmp_path / "b", _gate_cells()[2:])
    with pytest.raises(ValueError, match="more than one run"):
        da.analyze([a, b])
    c = _write_run(tmp_path / "c", _gate_cells()[3:], settings=dd.DiagnosticSettings(trials=T, seed=7))
    with pytest.raises(ValueError, match="differ in 'settings'"):
        da.analyze([a, c])


def test_a_run_of_another_benchmark_or_with_missing_rows_is_refused(tmp_path):
    run = _write_run(tmp_path / "run", _gate_cells())
    # One row less in one cell.
    path = run / "cells" / f"{da.GATE_CELLS[0]}.csv"
    lines = path.read_text(encoding="utf-8").splitlines(keepends=True)
    path.write_text("".join(lines[:-1]), encoding="utf-8")
    with pytest.raises(ValueError, match="rows"):
        da.analyze([run])
    # Another benchmark version.
    other = _write_run(tmp_path / "other", _gate_cells())
    manifest = json.loads((other / "manifest.json").read_text(encoding="utf-8"))
    manifest["benchmark_version"] = "d2-v0"
    (other / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="is not a run of radar_sim.doa_diagnostic with benchmark d2-v2 or d2-v3"):
        da.analyze([other])


def test_a_cell_file_whose_trials_are_not_0_to_t_minus_1_in_order_is_refused(tmp_path):
    """Audit C4: the paired bootstrap matches trials by row, so row t of every cell file must be trial t."""
    # The unchanged run is read.
    run = _write_run(tmp_path / "run", _gate_cells())
    assert da.load_run(run).tables
    path = run / "cells" / f"{da.GATE_CELLS[0]}.csv"
    original = path.read_text(encoding="utf-8")
    # Line 0 is the header; line t + 1 holds trial t.
    lines = original.splitlines(keepends=True)
    # Two trials swapped: every row intact, only their order wrong.
    swapped = lines.copy()
    swapped[1], swapped[2] = swapped[2], swapped[1]
    # One trial repeated in place of the last: the right number of rows, but trial T - 1 is missing.
    repeated = lines.copy()
    repeated[T] = repeated[T - 1]
    # One trial renumbered: its row says trial T instead of trial 0.
    renumbered = lines.copy()
    renumbered[1] = f"{T}" + renumbered[1][renumbered[1].index(","):]
    for changed in (swapped, repeated, renumbered):
        path.write_text("".join(changed), encoding="utf-8")
        with pytest.raises(ValueError, match=f"does not hold trials 0 to {T - 1} in order"):
            da.analyze([run])
    # Restored, the run is read again.
    path.write_text(original, encoding="utf-8")
    assert da.analyze([run])["gate"]["readable"] is False


def test_main_writes_only_its_two_files_and_never_overwrites(tmp_path, capsys):
    run = _write_run(tmp_path / "run", _gate_cells())
    before = _snapshot(run)
    assert da.main([str(run)]) == 0
    assert "Gate: not read." in capsys.readouterr().out
    after = _snapshot(run)
    # Two new files; every other file byte for byte as before.
    assert set(after) - set(before) == {"analysis.md", "analysis.json"}
    assert {k: after[k] for k in before} == before
    # analysis.json reads back (Python's json reads its NaN values).
    assert json.loads(after["analysis.json"].decode("utf-8"))["tool"] == da.TOOL
    # A second analysis into the same folder is refused and changes nothing.
    assert da.main([str(run)]) == 2
    assert _snapshot(run) == after
    # Several runs have no folder of their own: --output is needed.
    with pytest.raises(SystemExit):
        da.main([str(run), str(run)])
    out = tmp_path / "elsewhere"
    assert da.main([str(run), "--output", str(out)]) == 0
    assert sorted(p.name for p in out.iterdir()) == ["analysis.json", "analysis.md"]
    assert _snapshot(run) == after


def test_a_d2_v2_run_is_read_and_its_report_states_audit_c1(tmp_path):
    """The recorded main run is d2-v2, made before the audit C1 fix; d2-v3 differs from it only in that fix."""
    assert da.BENCHMARK_VERSIONS == ("d2-v2", "d2-v3") and dd.BENCHMARK_VERSION == "d2-v3"
    assert set(da.KNOWN_LIMITS) == set(da.BENCHMARK_VERSIONS)
    run = _write_run(tmp_path / "run", _gate_cells())
    manifest = json.loads((run / "manifest.json").read_text(encoding="utf-8"))
    manifest["benchmark_version"] = "d2-v2"
    (run / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    a = da.analyze([run])
    assert a["benchmark_version"] == "d2-v2"
    # C1 is stated for methods 1, 2, 4a and 4b of a d2-v2 run, with the note that the run predates the fix.
    limits = da.render_markdown(a).split("## Known limits", 1)[1].split("\n## ", 1)[0]
    assert "Audit C1, methods 1, 2, 4a and 4b: this d2-v2 run was made before the C1 fix." in limits
    assert "the gate is not affected" in limits and "Benchmark d2-v3 has the fix." in limits

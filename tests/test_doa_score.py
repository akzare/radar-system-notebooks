"""Tests of radar_sim.doa_score: the same trials, the benchmark's metrics, and what reaches the estimator.

References: a recomputation of every score with plain loops (no doa_metrics); method 5b's numbers in the
recorded analysis of benchmark d2-v2, typed in from its analysis.json; tampered copies of the packaged
extract; and a synthetic run folder for the extraction.
"""

import csv
import dataclasses
import hashlib
import json
import math
import shutil

import numpy as np
import pytest

from radar_sim import calibration as cb
from radar_sim import doa_diagnostic as dd
from radar_sim import doa_score as ds

# Method 5b in analysis.json of the recorded run d2-v2: (RMSE in deg, ratio to the bound); no outliers.
RECORDED_5B = {
    "s2_all_x1.0_one_snr+00": (0.27839478855797045, 1.0205524877091818),
    "s2_all_x1.0_one_snr+10": (0.09058120067855896, 1.0442123627203466),
    "s2_all_x1.0_one_snr+20": (0.043150743370056546, 1.134631422020365),
    "s2_all_x1.0_two12.8_snr+00": (0.5583565234150523, 0.9837275319891374),
    "s2_all_x1.0_two12.8_snr+10": (0.1823071424840041, 1.0437792780399338),
    "s2_all_x1.0_two12.8_snr+20": (0.08967367319044604, 1.2574526486325692),
}
# One cell of each source count.
ONE = "s2_all_x1.0_one_snr+00"
TWO = "s2_all_x1.0_two12.8_snr+20"


def _rows(cell_id):
    """The packaged extract of a cell, read with the csv module alone: one dict of text per trial."""
    with (ds.PACKAGED_FOLDER / "cells" / f"{cell_id}.csv").open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def _brute_force(rows, answers, k):
    """(outliers, RMSE, ratio to the bound) with plain loops: sorted pairs, 6.4 deg limit, pooled sums."""
    outliers, squares, count, bounds = 0, 0.0, 0, 0.0
    for row, answer in zip(rows, answers):
        truth = sorted(float(row[f"true_{j}"]) for j in range(k))
        # A missed source makes the trial an outlier.
        if len(answer) < k:
            outliers += 1
            continue
        errors = [e - t for e, t in zip(sorted(answer), truth)]
        if any(abs(e) > 6.4 for e in errors):
            outliers += 1
            continue
        squares += sum(e * e for e in errors)
        count += k
        bounds += sum(float(row[f"clb_{j}"]) for j in range(k))
    return outliers, math.sqrt(squares / count), math.sqrt(squares / bounds)


def test_the_packaged_reference_gives_the_recorded_5b_scores():
    """The extract holds 1,000 trials per cell and reproduces method 5b's recorded RMSE and ratio."""
    assert ds.DEFAULT_CELLS == tuple(RECORDED_5B)
    for cell_id, (rmse, ratio) in RECORDED_5B.items():
        score = ds.reference_score(cell_id)
        assert (score.trials, score.outliers) == (1000, 0)
        assert score.rmse_deg == pytest.approx(rmse, rel=1e-12)
        assert score.bound_ratio == pytest.approx(ratio, rel=1e-12)


def test_scores_equal_a_plain_recomputation():
    """A fake estimator with planted errors: small offsets, a 7 deg miss and a missed source, every 4 trials."""
    n = 8
    for cell_id in (ONE, TWO):
        rows = _rows(cell_id)[:n]
        k = dd.CELLS_BY_ID[cell_id].sources
        answers = []

        def fake(covariance, calibration, n_sources):
            """Returns the recorded true angles with a planted error (the test knows them; the scorer does not pass them)."""
            t = len(answers)
            truth = [float(rows[t][f"true_{j}"]) for j in range(n_sources)]
            if t % 4 == 0:
                answer = [a + 0.1 for a in truth]
            elif t % 4 == 1:
                answer = [a - 0.2 for a in truth]
            elif t % 4 == 2:
                # An outlier: the first source 7 deg off.
                answer = [truth[0] + 7.0] + truth[1:]
            else:
                # A missed source.
                answer = truth[:-1]
            answers.append(answer)
            return answer

        (score,) = ds.score_estimator(fake, cells=[cell_id], trials=n)
        outliers, rmse, ratio = _brute_force(rows, answers, k)
        assert (score.estimator.trials, score.estimator.outliers) == (n, outliers) == (n, n // 2)
        assert score.estimator.rmse_deg == pytest.approx(rmse, rel=1e-12)
        assert score.estimator.bound_ratio == pytest.approx(ratio, rel=1e-12)
        # Method 5b on the same eight trials, from its recorded estimates.
        recorded = [[float(row[f"ml_reg_{j}"]) for j in range(int(float(row["ml_reg_found"])))] for row in rows]
        outliers, rmse, ratio = _brute_force(rows, recorded, k)
        assert score.reference.outliers == outliers
        assert score.reference.rmse_deg == pytest.approx(rmse, rel=1e-12)
        assert score.reference.bound_ratio == pytest.approx(ratio, rel=1e-12)


def test_the_estimator_gets_only_the_covariance_the_calibration_and_the_count():
    """Three positional arguments, never the true array or angles; an estimator that finds nothing scores NaN."""
    calls = []

    def recorder(*args, **kwargs):
        """Keeps what it receives and finds no source."""
        calls.append((args, kwargs))
        return []

    # One cell ID alone also works.
    (score,) = ds.score_estimator(recorder, cells=TWO, trials=3)
    rows = _rows(TWO)
    assert len(calls) == 3
    for t, (args, kwargs) in enumerate(calls):
        assert kwargs == {} and len(args) == 3
        covariance, calibration, n_sources = args
        # The recorded covariance of trial t.
        assert isinstance(covariance, np.ndarray) and covariance.shape == (8, 8) and np.iscomplexobj(covariance)
        assert dd.covariance_digest(covariance) == rows[t]["input_digest"]
        # The calibration captures and nothing else: three fields, the rule's angles and snapshots.
        assert isinstance(calibration, cb.CalibrationData)
        assert [f.name for f in dataclasses.fields(calibration)] == ["angles_deg", "covariances", "n_snapshots"]
        assert calibration.angles_deg == (-40.0, 0.0, 40.0) and calibration.n_snapshots == 100
        assert calibration.covariances.shape == (3, 8, 8)
        assert type(n_sources) is int and n_sources == 2
    # Every trial missed its sources: all outliers, RMSE and ratio undefined.
    assert score.estimator.outliers == 3 and math.isnan(score.estimator.rmse_deg) and math.isnan(score.estimator.bound_ratio)


def _tampered_copy(tmp_path, cell_id, trial, column, value):
    """A copy of the packaged extract (a valid run folder) with one recorded field changed."""
    folder = tmp_path / "reference"
    shutil.copytree(ds.PACKAGED_FOLDER, folder)
    path = folder / "cells" / f"{cell_id}.csv"
    rows = list(csv.reader(path.open(encoding="utf-8", newline="")))
    rows[trial + 1][rows[0].index(column)] = value
    with path.open("w", encoding="utf-8", newline="") as stream:
        csv.writer(stream, lineterminator="\n").writerows(rows)
    return folder


def test_a_trial_that_differs_from_the_record_stops_the_scoring(tmp_path):
    """A changed digest or true angle in the record means other trials: the scorer refuses to score them."""
    def nothing(covariance, calibration, n_sources):
        """Finds no source."""
        return []

    # The untouched copy is accepted.
    folder = _tampered_copy(tmp_path / "a", ONE, 1, "trial", "1")
    assert ds.score_estimator(nothing, cells=[ONE], trials=3, run_dir=folder)[0].estimator.trials == 3
    folder = _tampered_copy(tmp_path / "b", ONE, 1, "input_digest", "0123456789abcdef")
    with pytest.raises(ValueError, match="differs"):
        ds.score_estimator(nothing, cells=[ONE], trials=3, run_dir=folder)
    # A true angle changed in its last digit.
    angle = _rows(TWO)[2]["true_1"]
    folder = _tampered_copy(tmp_path / "c", TWO, 2, "true_1", repr(float(np.nextafter(float(angle), 100.0))))
    with pytest.raises(ValueError, match="differs"):
        ds.score_estimator(nothing, cells=[TWO], trials=3, run_dir=folder)


def test_answers_out_of_the_contract_are_refused():
    """More angles than sources, NaN, or angles beyond +/-90 deg stop the scoring with a clear message."""
    for answer, message in (([1.0, 2.0], "at most 1"), ([math.nan], "finite"), ([95.0], "finite and from -90")):
        with pytest.raises(ValueError, match=message):
            ds.score_estimator(lambda r, cal, k, answer=answer: answer, cells=[ONE], trials=2)
    with pytest.raises(ValueError):
        ds.score_estimator("not a function", cells=[ONE], trials=2)


def test_trial_counts_cells_and_benchmarks_are_checked(tmp_path):
    """Only 1 to 1,000 trials; only known cells the reference holds; only benchmarks d2-v2 and d2-v3."""
    for trials in (0, 1001, True, 2.5):
        with pytest.raises(ValueError):
            ds.reference_score(ONE, trials=trials)
    assert ds.reference_score(ONE, trials=1000) == ds.reference_score(ONE)
    with pytest.raises(ValueError, match="unknown cell"):
        ds.reference_score("s2_all_x1.0_three_snr+00")
    # A real cell that the package does not hold.
    with pytest.raises(ValueError, match="the package holds"):
        ds.reference_score("s2_all_x2.0_one_snr+00")
    # A run folder of another benchmark version.
    folder = tmp_path / "old"
    shutil.copytree(ds.PACKAGED_FOLDER, folder)
    (folder / "manifest.json").write_text(json.dumps({"benchmark_version": "d2-v1"}), encoding="utf-8")
    with pytest.raises(ValueError, match="d2-v1"):
        ds.reference_score(ONE, run_dir=folder)


def test_scores_are_validated():
    """MethodScore: integer counts (no bools), outliers within trials, NaN exactly when no trial is left."""
    assert ds.MethodScore(10, 10, math.nan, math.nan).outlier_rate == 1.0
    for args in ((True, 0, 0.1, 1.0), (10, False, 0.1, 1.0), (0, 0, 0.1, 1.0), (10, 11, 0.1, 1.0), (10, 10, 0.1, 1.0), (10, 0, math.nan, 1.0), (10, 0, math.inf, 1.0), (10, 0, -0.1, 1.0), (10, 0, 0.1, "1")):
        with pytest.raises(ValueError):
            ds.MethodScore(*args)
    good = ds.MethodScore(10, 0, 0.1, 1.0)
    with pytest.raises(ValueError):
        ds.CellScore(TWO, "d2-v2", good, ds.MethodScore(9, 0, 0.1, 1.0))
    with pytest.raises(ValueError):
        ds.CellScore("s9_nothing", "d2-v2", good, good)
    with pytest.raises(ValueError):
        ds.CellScore(TWO, "d2-v1", good, good)


def test_the_table_shows_the_estimator_beside_5b():
    """One row per cell: trials, then RMSE, outlier percentage and ratio, first the estimator's, then 5b's."""
    score = ds.CellScore(TWO, "d2-v2", ds.MethodScore(1000, 125, 0.5, 2.0), ds.MethodScore(1000, 0, 0.0897, 1.2574526486325692))
    text = ds.format_scores([score])
    assert "benchmark d2-v2" in text and ds.SCORE_VERSION in text
    assert "Array: every error type at the expected size" in text
    (row,) = [line for line in text.splitlines() if line.startswith("2 sources 12.8 deg apart, SNR 20 dB")]
    assert row.split()[-9:] == ["1000", "0.500", "12.5", "%", "2.00", "0.0897", "0.0", "%", "1.26"]


def _synthetic_run(folder, cell_ids, trials=3):
    """A run folder with a manifest and cell files whose every field is a distinct text."""
    (folder / "cells").mkdir(parents=True)
    (folder / "manifest.json").write_text(json.dumps({"benchmark_version": "d2-v2", "git_commit": "abc123"}), encoding="utf-8")
    for cell_id in cell_ids:
        rows = [list(dd.COLUMNS)] + [[f"{c}-{cell_id}-{t}" for c in dd.COLUMNS] for t in range(trials)]
        with (folder / "cells" / f"{cell_id}.csv").open("w", encoding="utf-8", newline="") as stream:
            csv.writer(stream, lineterminator="\n").writerows(rows)


def test_the_extract_copies_the_reference_columns_as_text(tmp_path):
    """Every reference column, every trial, as the same text; a manifest naming the source; never over a folder."""
    run = tmp_path / "run"
    _synthetic_run(run, [ONE, TWO])
    out = tmp_path / "extract"
    ds.extract_reference(run, out, cells=[ONE, TWO])
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["benchmark_version"] == "d2-v2" and manifest["source_commit"] == "abc123"
    assert manifest["columns"] == list(ds.REFERENCE_COLUMNS)
    for cell_id in (ONE, TWO):
        source = run / "cells" / f"{cell_id}.csv"
        assert manifest["cells"][cell_id] == {"trials": 3, "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest()}
        with source.open(encoding="utf-8", newline="") as stream:
            expected = [[row[c] for c in ds.REFERENCE_COLUMNS] for row in csv.DictReader(stream)]
        with (out / "cells" / f"{cell_id}.csv").open(encoding="utf-8", newline="") as stream:
            written = list(csv.reader(stream))
        assert written[0] == list(ds.REFERENCE_COLUMNS)
        assert written[1:] == expected
    # A second extraction into the same folder is refused, and so is a run of another benchmark.
    with pytest.raises(ValueError, match="exists"):
        ds.extract_reference(run, out, cells=[ONE])
    (run / "manifest.json").write_text(json.dumps({"benchmark_version": "d2-v1"}), encoding="utf-8")
    with pytest.raises(ValueError):
        ds.extract_reference(run, tmp_path / "other", cells=[ONE])
    assert not (tmp_path / "other").exists()

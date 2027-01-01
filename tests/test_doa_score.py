"""Tests of radar_sim.doa_score: the same trials, the benchmark's metrics, and what reaches the estimator.

References: a recomputation of every score with plain loops (no doa_metrics); method 5b's numbers in the
recorded analysis of benchmark d2-v2, typed in from its analysis.json; trials rebuilt with another seed,
trial or random draw, or moved by rounding-sized amounts; tampered copies of the packaged extract; and a
synthetic run folder for the extraction.

Nothing here needs bit-identical floating point between machines: recorded numbers are compared with a
relative tolerance, and a covariance only with a rebuild in the same process.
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
    assert len(calls) == 3
    for t, (args, kwargs) in enumerate(calls):
        assert kwargs == {} and len(args) == 3
        covariance, calibration, n_sources = args
        # The covariance of trial t as the benchmark builds it: equal, up to rounding, to a rebuild here.
        assert isinstance(covariance, np.ndarray) and covariance.shape == (8, 8) and np.iscomplexobj(covariance)
        rebuilt = dd.trial_inputs(dd.CELLS_BY_ID[TWO], t, dd.ROOT_SEED)["r"]
        assert np.linalg.norm(covariance - rebuilt) <= 1e-12 * np.linalg.norm(rebuilt)
        # The calibration captures and nothing else: three fields, the rule's angles and snapshots.
        assert isinstance(calibration, cb.CalibrationData)
        assert [f.name for f in dataclasses.fields(calibration)] == ["angles_deg", "covariances", "n_snapshots"]
        assert calibration.angles_deg == (-40.0, 0.0, 40.0) and calibration.n_snapshots == 100
        assert calibration.covariances.shape == (3, 8, 8)
        assert type(n_sources) is int and n_sources == 2
    # Every trial missed its sources: all outliers, RMSE and ratio undefined.
    assert score.estimator.outliers == 3 and math.isnan(score.estimator.rmse_deg) and math.isnan(score.estimator.bound_ratio)


def _nothing(covariance, calibration, n_sources):
    """An estimator that finds no source."""
    return []


def test_rounding_between_machines_is_accepted(monkeypatch):
    """A rebuild that differs from the record only by rounding, as on another machine, is scored.

    Each rebuilt number moves by more than the rounding seen between machines (the bound by at most 2e-13):
    the covariance by 1e-13 relative, which changes its digest, and the realized powers, the source power
    and the calibration captures by 1e-12 relative.
    """
    # The benchmark's own rebuild, kept for the stand-in and for the comparison below.
    original = dd.trial_inputs

    def rounded(cell, trial, seed):
        """The benchmark's trial with its numbers moved by rounding-sized relative amounts."""
        inputs = original(cell, trial, seed)
        # The covariance by 1e-13, the realized signal and noise powers by 1e-12.
        inputs["r"] = inputs["r"] * (1.0 + 1e-13)
        inputs["signal_ratio"] = inputs["signal_ratio"] * (1.0 + 1e-12)
        inputs["noise_ratio"] = inputs["noise_ratio"] * (1.0 - 1e-12)
        # The source power moves the bound; the captures move the realized calibration SNR.
        inputs["power"] = inputs["power"] * (1.0 + 1e-12)
        cal = inputs["cal"]
        inputs["cal"] = cb.CalibrationData(cal.angles_deg, cal.covariances * (1.0 + 1e-12), cal.n_snapshots)
        return inputs

    received = []

    def recorder(covariance, calibration, n_sources):
        """Keeps the covariance it receives and finds no source."""
        received.append(covariance)
        return []

    # The scorer rebuilds through the stand-in; three trials of a one-source and a two-source cell are scored.
    monkeypatch.setattr(dd, "trial_inputs", rounded)
    scores = ds.score_estimator(recorder, cells=[ONE, TWO], trials=3)
    assert [s.estimator.trials for s in scores] == [3, 3]
    # The estimator got the moved covariances: close to the benchmark's, but with other digests.
    assert len(received) == 6
    for i, covariance in enumerate(received):
        # Calls 0 to 2 are the first cell's trials, 3 to 5 the second's.
        cell_id, t = (ONE, TWO)[i // 3], i % 3
        exact = original(dd.CELLS_BY_ID[cell_id], t, dd.ROOT_SEED)["r"]
        assert dd.covariance_digest(covariance) != dd.covariance_digest(exact)
        assert np.linalg.norm(covariance - exact) <= 1e-12 * np.linalg.norm(exact)


def _swap_stream(name):
    """A stand-in for dd.trial_streams with one named stream replaced by an unrelated generator."""
    # The benchmark's own streams, of which the stand-in replaces one.
    original = dd.trial_streams

    def swapped(seed, study, trial):
        """The trial's streams, the named one replaced: another draw of that part of the trial only."""
        streams = original(seed, study, trial)
        # A fixed seed unrelated to the benchmark's seed sequence.
        streams[name] = np.random.default_rng(99)
        return streams

    return swapped


# What a change of the rebuild moves: another seed or trial moves every checked number, another draw of one
# stream only the numbers that depend on it (the calibration captures are simulated through the true array).
EVERY_NUMBER = ["true angles", "signal_power_ratio", "noise_power_ratio", "cal_snr_ratio", "bound"]
CHANGES = [
    ("seed", EVERY_NUMBER),
    ("trial", EVERY_NUMBER),
    ("angles", ["true angles", "bound"]),
    ("signals", ["signal_power_ratio"]),
    ("noise", ["noise_power_ratio"]),
    ("array_errors", ["cal_snr_ratio", "bound"]),
    ("calibration", ["cal_snr_ratio"]),
]


def test_every_random_draw_has_a_case():
    """The cases after seed and trial are the benchmark's five streams, each once."""
    assert sorted(change for change, _ in CHANGES[2:]) == sorted(dd.STREAMS)


@pytest.mark.parametrize("change, expected", CHANGES)
@pytest.mark.parametrize("cell_id", [ONE, TWO])
def test_another_seed_trial_or_draw_is_named(monkeypatch, cell_id, change, expected):
    """A rebuild with another seed, trial or draw of one stream is named by the numbers it moves."""
    # Trial 5 of the packaged record.
    cell = dd.CELLS_BY_ID[cell_id]
    table, _ = ds.load_reference(cell_id)
    t = 5
    # The recorded trial itself reproduces every number.
    assert ds.trial_differences(cell_id, t, dd.trial_inputs(cell, t, dd.ROOT_SEED), table) == []
    if change == "seed":
        # The same trial of another seed.
        inputs = dd.trial_inputs(cell, t, dd.ROOT_SEED + 1)
    elif change == "trial":
        # The next trial, compared with row t of the record.
        inputs = dd.trial_inputs(cell, t + 1, dd.ROOT_SEED)
    else:
        # The same trial with one stream drawn anew.
        monkeypatch.setattr(dd, "trial_streams", _swap_stream(change))
        inputs = dd.trial_inputs(cell, t, dd.ROOT_SEED)
    assert ds.trial_differences(cell_id, t, inputs, table) == expected


def test_the_scoring_stops_at_a_trial_that_differs(monkeypatch):
    """Another noise draw: the scorer names the number that differs, at trial 0, before calling the estimator."""
    calls = []

    def counter(covariance, calibration, n_sources):
        """Counts its calls and finds no source."""
        calls.append(n_sources)
        return []

    # Every rebuilt trial gets another noise draw, so the first one already differs from the record.
    monkeypatch.setattr(dd, "trial_streams", _swap_stream("noise"))
    with pytest.raises(ValueError, match=r"trial 0: .* in noise_power_ratio \(relative tolerance 1e-09\)"):
        ds.score_estimator(counter, cells=[ONE], trials=3)
    # The estimator never saw the differing trial.
    assert calls == []


def _tampered_copy(tmp_path, cell_id, trial, column, value):
    """A copy of the packaged extract (a valid run folder) with one recorded field changed."""
    folder = tmp_path / "reference"
    shutil.copytree(ds.PACKAGED_FOLDER, folder)
    path = folder / "cells" / f"{cell_id}.csv"
    with path.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.reader(stream))
    # Row 0 is the header, so trial t is row t + 1.
    rows[trial + 1][rows[0].index(column)] = value
    with path.open("w", encoding="utf-8", newline="") as stream:
        csv.writer(stream, lineterminator="\n").writerows(rows)
    return folder


@pytest.mark.parametrize(
    "cell_id, column, name",
    [
        (TWO, "true_1", "true angles"),
        (ONE, "signal_power_ratio", "signal_power_ratio"),
        (ONE, "noise_power_ratio", "noise_power_ratio"),
        (ONE, "cal_snr_ratio", "cal_snr_ratio"),
        (TWO, "clb_0", "bound"),
    ],
)
def test_a_recorded_number_is_compared_to_a_relative_1e_9(tmp_path, cell_id, column, name):
    """The record side: a recorded number moved by 1e-12 relative is rounding and accepted; by 1e-6 it is refused."""
    value = float(_rows(cell_id)[1][column])
    moved = repr(value * (1.0 + 1e-12))
    # The small change is a real change of the recorded text.
    assert moved != repr(value)
    folder = _tampered_copy(tmp_path / "small", cell_id, 1, column, moved)
    assert ds.score_estimator(_nothing, cells=[cell_id], trials=2, run_dir=folder)[0].estimator.trials == 2
    folder = _tampered_copy(tmp_path / "large", cell_id, 1, column, repr(value * (1.0 + 1e-6)))
    with pytest.raises(ValueError, match=f"trial 1: .* in {name} "):
        ds.score_estimator(_nothing, cells=[cell_id], trials=2, run_dir=folder)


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

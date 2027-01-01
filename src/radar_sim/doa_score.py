"""Score any direction-of-arrival estimator on the recorded trials of the D2 benchmark, beside method 5b.

    from radar_sim import doa_score

    def my_estimator(covariance, calibration, n_sources):
        ...  # return at most n_sources angles in degrees

    print(doa_score.format_scores(doa_score.score_estimator(my_estimator)))

The estimator is called once per trial as ``estimator(covariance, calibration, n_sources)``:

* covariance: the trial's 8 x 8 complex sample covariance, from 100 snapshots of the 8-element line array
  with half-wavelength spacing, whose elements have gain, phase, position and coupling errors;
* calibration: the trial's ``calibration.CalibrationData``, three captures of one source at -40, 0 and +40
  degrees, 20 dB, 100 snapshots each: the only information about those errors (plan section 2.3);
* n_sources: the number of sources, 1 or 2.

It returns the directions in degrees, from -90 to +90, at most n_sources of them; fewer means a missed
source. It never receives the true array or the true angles.

Same trials: each trial is rebuilt from the benchmark's seed (``doa_diagnostic.trial_inputs``) and must
reproduce numbers of the recorded run to a relative tolerance (``SAME_TRIAL_RTOL``), or the scoring stops:
its true angles, its realized signal, noise and calibration powers over their settings, and its
calibration-limited bound, one check for each random draw of the trial (``trial_differences``). Results
agree between machines up to rounding, so the covariance itself is not compared: the benchmark's digest of
it shows that every method of one run got the same matrix, but it changes with the last bit, and the last
bits differ between machines. Same metrics: those of the benchmark (``doa_metrics``). A trial is an outlier
when a source is missed or any error exceeds 6.4 degrees; the RMSE and the ratio to the calibration-limited
bound use the other trials, pooled over sources.

Reference: the recorded estimates of method 5b (maximum likelihood with the regularized calibration fit)
and the recorded bounds, on the same trials. The package holds them for the six cells with every error
type at the expected size (``DEFAULT_CELLS``), extracted from benchmark d2-v2 by ``extract_reference``;
a local run folder of the benchmark gives any of its 348 cells.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import doa_diagnostic as dd
from . import doa_metrics as dm

# Version of this scorer: a change of its rules or of its reference gets a new ID. score-v1 compared the
# covariance's digest, which needs bit-identical floating point and failed on other machines.
SCORE_VERSION = "score-v2"
TOOL = "radar_sim.doa_score"
# The reference method: 5b, calibrated maximum likelihood (regularized fit).
REFERENCE_METHOD = "ml_reg"
# Benchmarks whose trials, bounds and method 5b are the same: d2-v3 changed spectrum methods only (C1).
REFERENCE_VERSIONS = ("d2-v2", dd.BENCHMARK_VERSION)
# The extract that ships with the package, in the layout of a run folder (manifest.json, cells/).
PACKAGED_BENCHMARK = "d2-v2"
PACKAGED_FOLDER = Path(__file__).resolve().parent / "reference" / PACKAGED_BENCHMARK
# Every error type at the expected size: one source, or two 12.8 degrees apart, at SNR 0, 10 and 20 dB.
DEFAULT_CELLS = tuple(f"s2_all_x1.0_{label}_snr{snr:+03d}" for label in ("one", "two12.8") for snr in (0, 10, 20))
# The columns of a cell file that scoring needs: the true angles and the bounds (deg^2) in sorted order, the
# realized powers that check the trial's signal, noise and calibration draws, and method 5b's estimates.
REFERENCE_COLUMNS = (
    "trial",
    "true_0",
    "true_1",
    "signal_power_ratio",
    "noise_power_ratio",
    "cal_snr_ratio",
    "clb_0",
    "clb_1",
    "ml_reg_found",
    "ml_reg_0",
    "ml_reg_1",
)
# Relative tolerance of the same-trial check. Between machines the recorded numbers were reproduced to about
# 2e-13; another draw moves them by far more (a realized power typically by a few percent).
SAME_TRIAL_RTOL = 1e-9


@dataclass(frozen=True)
class MethodScore:
    """One method's score in one cell, by the benchmark's rules.

    Parameters
    ----------
    trials : int
        Trials scored, at least 1.
    outliers : int
        Trials with a missed source or an error above 6.4 degrees.
    rmse_deg : float
        RMSE over the other trials, pooled over sources (degrees); NaN only when every trial is an outlier.
    bound_ratio : float
        sqrt(sum of squared errors / sum of the calibration-limited bounds) over the same trials; NaN
        likewise.
    """

    trials: int
    outliers: int
    rmse_deg: float
    bound_ratio: float

    def __post_init__(self) -> None:
        """Validate the counts and values with clear ValueError messages."""
        # Counts: real integers, not bools.
        for name in ("trials", "outliers"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
                raise ValueError(f"{name} must be an integer")
        if self.trials < 1 or not 0 <= self.outliers <= self.trials:
            raise ValueError("trials must be at least 1, and outliers between 0 and trials")
        for name in ("rmse_deg", "bound_ratio"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"{name} must be a number")
            # Undefined (NaN) exactly when no trial is left; otherwise finite and not negative.
            if self.outliers == self.trials:
                if not math.isnan(value):
                    raise ValueError(f"{name} must be NaN when every trial is an outlier")
            elif not (math.isfinite(value) and value >= 0):
                raise ValueError(f"{name} must be finite and not negative")
        # Plain Python numbers, so scores print and compare simply.
        object.__setattr__(self, "trials", int(self.trials))
        object.__setattr__(self, "outliers", int(self.outliers))
        object.__setattr__(self, "rmse_deg", float(self.rmse_deg))
        object.__setattr__(self, "bound_ratio", float(self.bound_ratio))

    @property
    def outlier_rate(self) -> float:
        """Outliers over trials, from 0 to 1."""
        return self.outliers / self.trials


@dataclass(frozen=True)
class CellScore:
    """An estimator's score and method 5b's score on the same trials of one cell.

    Parameters
    ----------
    cell_id : str
        A cell of the benchmark's catalog.
    benchmark_version : str
        The benchmark the recorded trials come from.
    estimator : MethodScore
        The scored estimator.
    reference : MethodScore
        Method 5b on the same trials.
    """

    cell_id: str
    benchmark_version: str
    estimator: MethodScore
    reference: MethodScore

    def __post_init__(self) -> None:
        """Validate the cell, the benchmark and that both scores use the same number of trials."""
        if self.cell_id not in dd.CELLS_BY_ID:
            raise ValueError(f"unknown cell {self.cell_id!r}")
        if self.benchmark_version not in REFERENCE_VERSIONS:
            raise ValueError(f"benchmark_version must be one of {REFERENCE_VERSIONS}")
        if not (isinstance(self.estimator, MethodScore) and isinstance(self.reference, MethodScore)):
            raise ValueError("estimator and reference must be MethodScore values")
        if self.estimator.trials != self.reference.trials:
            raise ValueError("the estimator and the reference must be scored on the same trials")


def _cell(cell_id: str):
    """The catalog's Cell of a cell ID, or ValueError."""
    if cell_id not in dd.CELLS_BY_ID:
        raise ValueError(f"unknown cell {cell_id!r}; cell IDs look like {DEFAULT_CELLS[0]!r}")
    return dd.CELLS_BY_ID[cell_id]


def _benchmark_version(folder: Path) -> str:
    """The benchmark version in a folder's manifest.json, checked against REFERENCE_VERSIONS."""
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    version = manifest.get("benchmark_version")
    if version not in REFERENCE_VERSIONS:
        raise ValueError(f"{folder} holds benchmark {version!r}; the scorer reads only {REFERENCE_VERSIONS}")
    return version


def _read_reference_file(path: Path) -> dict:
    """The REFERENCE_COLUMNS of one cell file as float arrays by name; the file's other columns are skipped.

    Reads the packaged extract and a run's full cell file alike.

    Parameters
    ----------
    path : Path
        The cell's CSV file.
    """
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.reader(stream)
        # The header names the columns; a missing one is reported by name.
        header = next(reader, [])
        missing = [name for name in REFERENCE_COLUMNS if name not in header]
        if missing:
            raise ValueError(f"{path} lacks the columns {missing}")
        # Where each reference column sits in this file.
        positions = [header.index(name) for name in REFERENCE_COLUMNS]
        values = {name: [] for name in REFERENCE_COLUMNS}
        for line in reader:
            for name, position in zip(REFERENCE_COLUMNS, positions):
                # float() reads 'nan' too: the second source of a one-source cell.
                values[name].append(float(line[position]))
    table = {}
    for name, column in values.items():
        table[name] = np.array(column, dtype=float)
    return table


def load_reference(cell_id: str, run_dir=None) -> tuple:
    """(the reference columns of one cell as arrays, the benchmark version), from the package or a run folder.

    Float arrays by column name, NaN for the second source of a one-source cell.

    Parameters
    ----------
    cell_id : str
        The cell.
    run_dir : str or Path, optional
        A recorded run folder of the benchmark (manifest.json and cells/); None reads the packaged extract.
    """
    _cell(cell_id)
    folder = PACKAGED_FOLDER if run_dir is None else Path(run_dir)
    version = _benchmark_version(folder)
    path = folder / "cells" / f"{cell_id}.csv"
    if not path.is_file():
        # The package holds the six default cells only.
        held = f"; the package holds {', '.join(DEFAULT_CELLS)}" if run_dir is None else ""
        raise ValueError(f"no recorded trials for {cell_id} in {folder}{held}")
    # The reference columns as floats, from the packaged extract or a run's full cell file.
    table = _read_reference_file(path)
    # Trials 0 to T-1 in order, as the benchmark writes them, so row t is trial t.
    if table["trial"].tolist() != [float(t) for t in range(table["trial"].size)]:
        raise ValueError(f"{path}: the trials are not 0 to T-1 in order")
    return table, version


def _trial_count(trials, table: dict) -> int:
    """The number of trials to score: all recorded ones for None, else the first ``trials`` of them."""
    recorded = int(table["trial"].size)
    if trials is None:
        return recorded
    if isinstance(trials, bool) or not isinstance(trials, (int, np.integer)) or not 1 <= trials <= recorded:
        raise ValueError(f"trials must be an integer from 1 to {recorded}, or None for all")
    return int(trials)


def _columns(table: dict, prefix: str, k: int, n: int) -> np.ndarray:
    """Columns prefix_0 .. prefix_{k-1} of the first n trials, shape (n, k)."""
    return np.column_stack([table[f"{prefix}_{j}"][:n] for j in range(k)])


def summarize(estimates, found, truth, bounds) -> MethodScore:
    """A method's score over T trials by the benchmark's rules (``doa_metrics``).

    Parameters
    ----------
    estimates : array (T, k)
        Estimated angles (deg), NaN where a source was missed.
    found : array (T,)
        Number of angles each trial returned.
    truth : array (T, k)
        True angles (deg), sorted.
    bounds : array (T, k)
        Calibration-limited bound of each source (deg^2), in the order of the sorted true angles.
    """
    # Sorted estimates minus sorted true angles: the benchmark's matching rule.
    errors = dm.matched_errors(estimates, truth)
    flags = dm.outliers(errors, found)
    # The RMSE and the ratio to the bound use the trials that are not outliers.
    keep = ~flags
    return MethodScore(int(flags.size), int(flags.sum()), dm.rmse(errors, keep), dm.bound_ratio(errors, bounds, keep))


def _reference_score(cell, table: dict, n: int) -> MethodScore:
    """Method 5b's recorded score on the first n trials of a cell."""
    k = cell.sources
    estimates = _columns(table, REFERENCE_METHOD, k, n)
    found = table[f"{REFERENCE_METHOD}_found"][:n]
    return summarize(estimates, found, _columns(table, "true", k, n), _columns(table, "clb", k, n))


def reference_score(cell_id: str, trials=None, run_dir=None) -> MethodScore:
    """Method 5b's recorded score on the first ``trials`` trials of a cell (all for None), without rebuilding them.

    Parameters are those of ``score_estimator``, for one cell.
    """
    table, _ = load_reference(cell_id, run_dir)
    return _reference_score(_cell(cell_id), table, _trial_count(trials, table))


def _close(rebuilt, recorded) -> bool:
    """Whether two numbers or arrays agree to SAME_TRIAL_RTOL of the larger magnitude, element by element.

    Different shapes never agree, and neither does NaN.
    """
    # Both as 1-D float arrays, so a number and a list of angles compare alike.
    rebuilt = np.atleast_1d(np.asarray(rebuilt, dtype=float))
    recorded = np.atleast_1d(np.asarray(recorded, dtype=float))
    if rebuilt.shape != recorded.shape:
        return False
    # |a - b| <= rtol max(|a|, |b|): the same test either way round; any comparison with NaN is False.
    scale = np.maximum(np.abs(rebuilt), np.abs(recorded))
    return bool(np.all(np.abs(rebuilt - recorded) <= SAME_TRIAL_RTOL * scale))


def trial_differences(cell_id: str, trial: int, inputs: dict, table: dict) -> list:
    """The recorded numbers that a rebuilt trial does not reproduce to SAME_TRIAL_RTOL, by name; empty if none.

    One check per random draw of the trial (``doa_diagnostic.trial_streams``): the true angles check the
    angle draw; signal_power_ratio and noise_power_ratio, the realized powers over their settings, the
    signal and noise draws; cal_snr_ratio, the realized calibration SNR over its setting, the calibration
    draw; the calibration-limited bound the array-error draw. Together they fix the trial's covariance up
    to rounding.

    Parameters
    ----------
    cell_id : str
        The cell.
    trial : int
        The trial, which is row ``trial`` of the table.
    inputs : dict
        The rebuilt trial (``doa_diagnostic.trial_inputs``).
    table : dict
        The cell's recorded columns (``load_reference``).
    """
    # The cell (ValueError if unknown), its source count, and the trial's row in the table.
    cell = _cell(cell_id)
    k = cell.sources
    t = trial
    # The bound as the benchmark computed it, from the rebuilt true array, angles and source power (deg^2).
    _, bound = dd.trial_bounds(cell, inputs)
    # (name, rebuilt value, recorded value); angles and bounds of the cell's k sources only.
    checks = [
        ("true angles", inputs["angles"], [table[f"true_{j}"][t] for j in range(k)]),
        ("signal_power_ratio", inputs["signal_ratio"], table["signal_power_ratio"][t]),
        ("noise_power_ratio", inputs["noise_ratio"], table["noise_power_ratio"][t]),
        ("cal_snr_ratio", dd.calibration_snr_ratio(inputs["cal"], inputs["model"]), table["cal_snr_ratio"][t]),
        ("bound", bound, [table[f"clb_{j}"][t] for j in range(k)]),
    ]
    # The names of the numbers that disagree, in the order above.
    differences = []
    for name, rebuilt, recorded in checks:
        if not _close(rebuilt, recorded):
            differences.append(name)
    return differences


def _checked_angles(result, n_sources: int, where: str) -> np.ndarray:
    """An estimator's answer as a 1-D float array, after checking its count, values and range."""
    angles = np.atleast_1d(np.asarray(result, dtype=float))
    if angles.ndim != 1 or angles.size > n_sources:
        raise ValueError(f"{where}: the estimator must return at most {n_sources} angles, got shape {angles.shape}")
    if not np.all(np.isfinite(angles)) or np.any(np.abs(angles) > 90.0):
        raise ValueError(f"{where}: the angles must be finite and from -90 to +90 degrees")
    return angles


def score_estimator(estimator, cells=DEFAULT_CELLS, trials=None, run_dir=None, progress=None) -> tuple:
    """Score an estimator on the recorded trials of some cells, beside method 5b: one CellScore per cell.

    Parameters
    ----------
    estimator : callable
        estimator(covariance, calibration, n_sources) -> angles in degrees (see the module docstring).
    cells : sequence of str
        Cell IDs; the default is the six cells with every error type at the expected size.
    trials : int, optional
        Score the first this many trials of each cell; None scores all recorded trials (1,000).
    run_dir : str or Path, optional
        A recorded run folder of the benchmark, for cells the package does not hold.
    progress : callable, optional
        Called with one line of text per finished cell, for example ``print``.
    """
    if not callable(estimator):
        raise ValueError("estimator must be a function of (covariance, calibration, n_sources)")
    # One cell ID given alone counts as a list of one.
    cell_ids = (cells,) if isinstance(cells, str) else tuple(cells)
    scores = []
    for cell_id in cell_ids:
        cell = _cell(cell_id)
        table, version = load_reference(cell_id, run_dir)
        n = _trial_count(trials, table)
        k = cell.sources
        truth = _columns(table, "true", k, n)
        # The estimator's angles, NaN where it returned fewer than k, and how many it returned.
        estimates = np.full((n, k), np.nan)
        found = np.zeros(n, dtype=int)
        start = time.perf_counter()
        for t in range(n):
            # The trial as the benchmark built it: same seed, same streams.
            inputs = dd.trial_inputs(cell, t, dd.ROOT_SEED)
            # The same trial as recorded, up to rounding: every random draw checked through recorded numbers.
            differences = trial_differences(cell_id, t, inputs, table)
            if differences:
                raise ValueError(
                    f"{cell_id}, trial {t}: the rebuilt trial differs from the recorded one in {', '.join(differences)} "
                    f"(relative tolerance {SAME_TRIAL_RTOL:g}), so the scores would not be comparable"
                )
            # Only the covariance, the calibration captures and the source count reach the estimator.
            angles = _checked_angles(estimator(inputs["r"], inputs["cal"], k), k, f"{cell_id}, trial {t}")
            estimates[t, : angles.size] = angles
            found[t] = angles.size
        mine = summarize(estimates, found, truth, _columns(table, "clb", k, n))
        scores.append(CellScore(cell_id, version, mine, _reference_score(cell, table, n)))
        if progress is not None:
            progress(f"{describe_sources(cell)}: {n} trials scored in {time.perf_counter() - start:.1f} s")
    return tuple(scores)


def describe_array(cell) -> str:
    """The array condition of a cell in plain words, for example 'every error type at the expected size'."""
    if cell.scale == 0:
        return "a perfect array"
    kind = "every error type" if cell.errors == "all" else f"{cell.errors} errors only"
    size = "the expected size" if cell.scale == 1 else f"{cell.scale:g} times the expected size"
    return f"{kind} at {size}"


def describe_sources(cell) -> str:
    """The sources and SNR of a cell in plain words, with the snapshots and width where not 100 and 60 degrees."""
    text = "1 source" if cell.sources == 1 else f"2 sources {cell.separation_deg:g} deg apart"
    text += f", SNR {cell.snr_db:g} dB"
    if cell.snapshots != 100:
        text += f", {cell.snapshots} snapshots"
    if cell.width_deg != 60:
        text += f", within +/-{cell.width_deg:g} deg"
    return text


def _fields(score: MethodScore) -> list:
    """RMSE (deg), outlier percentage and RMSE / bound of a score, as text (n/a where undefined)."""
    # Three significant digits, trailing zeros kept (0.700, not 0.7).
    rmse = "n/a" if math.isnan(score.rmse_deg) else f"{score.rmse_deg:#.3g}"
    ratio = "n/a" if math.isnan(score.bound_ratio) else f"{score.bound_ratio:.2f}"
    return [rmse, f"{100.0 * score.outlier_rate:.1f} %", ratio]


def format_scores(scores) -> str:
    """A plain-text table of CellScore values: the estimator beside method 5b, one line per cell.

    Parameters
    ----------
    scores : sequence of CellScore
        From ``score_estimator``.
    """
    scores = tuple(scores)
    versions = sorted({s.benchmark_version for s in scores})
    lines = [
        f"Recorded trials of benchmark {', '.join(versions) or '-'}, scored by {TOOL} {SCORE_VERSION}.",
        "Outlier: a missed source or an error above 6.4 degrees. RMSE and RMSE / bound use the other trials.",
    ]
    # Column widths: the longest condition, then fixed widths for the numbers.
    names = [describe_sources(dd.CELLS_BY_ID[s.cell_id]) for s in scores]
    width = max([len("Condition")] + [len(name) for name in names])
    number_widths = (10, 9, 8)
    group = sum(number_widths) + 2 * len(number_widths)
    lines.append("")
    lines.append(" " * (width + 8) + "Your estimator".ljust(group) + "Calibrated maximum likelihood")
    header = "Condition".ljust(width) + "  Trials"
    for _ in range(2):
        header += "".join(f"  {title:>{w}}" for title, w in zip(("RMSE (deg)", "Outliers", "/ bound"), number_widths))
    lines.append(header)
    array = None
    for score, name in zip(scores, names):
        cell = dd.CELLS_BY_ID[score.cell_id]
        # A line naming the array condition whenever it changes.
        if describe_array(cell) != array:
            array = describe_array(cell)
            lines.append(f"Array: {array}")
        row = name.ljust(width) + f"  {score.estimator.trials:>6d}"
        for method in (score.estimator, score.reference):
            row += "".join(f"  {text:>{w}}" for text, w in zip(_fields(method), number_widths))
        lines.append(row)
    return "\n".join(lines) + "\n"


def extract_reference(run_dir, output_dir, cells=DEFAULT_CELLS) -> None:
    """Copy the reference columns of some cells of a recorded run into a new folder, as text, with a manifest.

    The packaged extract was written by ``extract_reference("data/track_d/d2-v2", <new folder>)``: each
    field is the recorded text itself, so no value is rounded. The manifest names the benchmark, the
    run's commit and the SHA-256 of each source file. An existing output folder is refused.

    Parameters
    ----------
    run_dir : str or Path
        The recorded run folder (manifest.json and cells/).
    output_dir : str or Path
        The new folder.
    cells : sequence of str
        Cell IDs.
    """
    run_dir, output_dir = Path(run_dir), Path(output_dir)
    if output_dir.exists():
        raise ValueError(f"{output_dir} exists; it is never overwritten")
    version = _benchmark_version(run_dir)
    run_manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    texts, sources = {}, {}
    for cell_id in cells:
        _cell(cell_id)
        raw = (run_dir / "cells" / f"{cell_id}.csv").read_bytes()
        rows = list(csv.reader(io.StringIO(raw.decode("utf-8"), newline="")))
        # Where each reference column sits in the run's file (ValueError if one is missing).
        index = [rows[0].index(name) for name in REFERENCE_COLUMNS]
        out = io.StringIO()
        # LF line ends, as the benchmark writes its files.
        writer = csv.writer(out, lineterminator="\n")
        for row in rows:
            writer.writerow([row[i] for i in index])
        texts[cell_id] = out.getvalue()
        sources[cell_id] = {"trials": len(rows) - 1, "source_sha256": hashlib.sha256(raw).hexdigest()}
    manifest = {
        "tool": TOOL,
        "score_version": SCORE_VERSION,
        "benchmark_version": version,
        "source_commit": run_manifest.get("git_commit"),
        "source": "cells/<cell_id>.csv of the recorded run; these columns copied as text",
        "columns": list(REFERENCE_COLUMNS),
        "cells": sources,
    }
    # Written only after every cell was read, so a failure leaves no half-made folder.
    (output_dir / "cells").mkdir(parents=True)
    for cell_id, text in texts.items():
        (output_dir / "cells" / f"{cell_id}.csv").write_bytes(text.encode("utf-8"))
    (output_dir / "manifest.json").write_bytes((json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode("utf-8"))

"""Stage D2 measurement tool: the classical DOA diagnostic of Track D (plan sections 5 and 5.10).

Run it as ``python -m radar_sim.doa_diagnostic --output data/track_d/d2-v3``. It measures every cell of
Study 1 (threshold, perfect array) and Study 2 (array errors) with the eight methods of plan section 5.4,
and writes the per-trial results, a manifest and a report that opens with the data checks into a new run
folder. It computes no intervals and no gate: ``python -m radar_sim.doa_analysis`` does that from the run
folder.

The run has two steps, and every finished task of both is kept at once in ``<output>.checkpoint/``
(``radar_sim.checkpoint``); a stopped run continues with the same command plus ``--resume``:

1. Fit tasks: the two calibration fits of every trial, once per calibration condition (study, error set,
   scale), in blocks of FIT_BLOCK trials. All cells of a condition share the trial's captures (common
   random numbers), so they share its fits too: computing them once keeps them identical in every cell
   and saves most of the run time. Each fit task fits its first trial again at the end and records
   whether the second fit is bit-identical to the first (the data check "Fits repeatable").
2. Cell tasks: one task per cell. Each reads its condition's fits from the checkpoint.

The random streams depend only on the study, the trial number and the stream's name (plan section 5.10),
so the results depend neither on the order of the tasks nor on the number of workers, and a resumed run is
byte-identical to an uninterrupted one, except for ``performance.json`` (run times and memory).

Units: angles in degrees, powers linear (noise power 1 per element), bounds in deg^2, times in seconds.
"""

from __future__ import annotations

import os
import sys

from .checkpoint import BLAS_THREAD_VARIABLES

# One BLAS thread in this process too (plan section 2.2 item 13). The variables only act if they are set
# before NumPy is first loaded, which is the case for 'python -m radar_sim.doa_diagnostic' (the package's
# __init__ loads no NumPy). Inside a program that has loaded NumPy already they would change nothing here
# and would only leak into its child processes, so they are left alone then. Worker processes always get
# one thread (radar_sim.checkpoint.run_tasks).
if "numpy" not in sys.modules:
    for _name in BLAS_THREAD_VARIABLES:
        os.environ[_name] = "1"

import argparse  # noqa: E402  (imported after the BLAS variables on purpose)
import csv  # noqa: E402
import fnmatch  # noqa: E402
import hashlib  # noqa: E402
import io  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import platform  # noqa: E402
import re  # noqa: E402
import subprocess  # noqa: E402
import time  # noqa: E402
import tracemalloc  # noqa: E402
from dataclasses import asdict, dataclass  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Optional  # noqa: E402

import numpy as np  # noqa: E402
import scipy  # noqa: E402

from . import __version__  # noqa: E402
from . import array as ar  # noqa: E402
from . import array_model as am  # noqa: E402
from . import calibration as cb  # noqa: E402
from . import doa  # noqa: E402
from . import doa_metrics as dm  # noqa: E402
from .checkpoint import Checkpoint, FingerprintMismatch, checkpoint_dir, format_duration, publish, run_tasks  # noqa: E402

# ---------------------------------------------------------------- frozen settings (plan section 5.10)
# Benchmark version, recorded in every output; changing any setting below needs a new one. d2-v3
# (2027-01-01): the audit C1 fix in doa.spectrum_doa, which changes methods 1, 2, 4a and 4b; settings, cells,
# columns and checks as in d2-v2. d2-v2 (2026-12-31), the recorded main run, made before that fix: fits once
# per condition with the 'trf' solver and the "Fits repeatable" check. d2-v1 fitted in every cell with 'lm',
# whose plain fit depended on the process's earlier work (see CHANGELOG.md).
BENCHMARK_VERSION = "d2-v3"
# The tool's module name, as in its command line.
TOOL = "radar_sim.doa_diagnostic"
# The array: 8 elements at half-wavelength spacing.
N_ELEMENTS = 8
SPACING = 0.5
# Noise power per element (linear); the SNR is the source power over it.
NOISE_POWER = 1.0
# Root seed of every random stream; trials per cell of the full run and of --quick.
ROOT_SEED = 20261231
TRIALS = 1000
QUICK_TRIALS = 10
# Trials per fit task (a block of about a minute at worst), and the prefix of fit-task keys.
FIT_BLOCK = 50
FIT_PREFIX = "fits_"
# Every trial draws signals and noise at the largest size; a cell uses the first rows and columns.
MAX_SOURCES = 2
MAX_SNAPSHOTS = 200
# Named random streams of a trial, in their fixed order (a new stream would be appended at the end).
STREAMS = ("angles", "signals", "noise", "array_errors", "calibration")
# The methods of plan section 5.4, in report order: 1, 2, 3, 4a, 4b, 5a, 5b, 6.
METHODS = ("bartlett", "music", "ml", "music_plain", "music_reg", "ml_plain", "ml_reg", "oracle")
# Their labels in the reports.
METHOD_LABELS = {
    "bartlett": "1 Bartlett",
    "music": "2 MUSIC",
    "ml": "3 ML",
    "music_plain": "4a MUSIC plain",
    "music_reg": "4b MUSIC reg.",
    "ml_plain": "5a ML plain",
    "ml_reg": "5b ML reg.",
    "oracle": "6 oracle",
}
# Study 1: SNR grid (dB), snapshot counts, source sets (count, separation in deg) and center widths (deg).
STUDY1_SNRS = tuple(float(v) for v in range(-20, 21, 2))
STUDY1_SNAPSHOTS = (20, 200)
STUDY1_SOURCES = ((1, 0.0), (2, 6.4), (2, 12.8))
STUDY1_WIDTHS = (2.0, 60.0)
# Study 2: error sets, error scales, SNRs (dB), snapshots, source sets and center width (deg).
ERROR_SETS = ("gain", "phase", "position", "coupling", "all")
STUDY2_SCALES = (0.5, 1.0, 2.0)
STUDY2_SNRS = (0.0, 10.0, 20.0)
STUDY2_SNAPSHOTS = 100
STUDY2_SOURCES = ((1, 0.0), (2, 12.8))
STUDY2_WIDTH = 60.0
# Sources within this angle (deg) lie inside the calibrated span of -40 to +40 degrees.
CALIBRATED_SPAN_DEG = 40.0
# Statistical data checks pass within this many standard errors.
CHECK_SE = 5.0
# Scale-1 range of each error type in its reporting unit (dB, deg, wavelength, |c|), plan section 4.5.
ERROR_RANGES = {"gain_db": am.GAIN_RANGE_DB, "phase_deg": am.PHASE_RANGE_DEG, "position": am.POSITION_RANGE_WAVELENGTHS, "coupling": am.COUPLING_MAX}
# Values of each type per array: one per element, one per neighbour pair for coupling.
ERROR_COUNTS = {"gain_db": N_ELEMENTS, "phase_deg": N_ELEMENTS, "position": N_ELEMENTS, "coupling": N_ELEMENTS - 1}
# The switch of ArrayErrorConfig that turns each type on.
ERROR_SWITCH = {"gain_db": "gain", "phase_deg": "phase", "position": "position", "coupling": "coupling"}
# Trial 0 of these two-source cells, one per study, is measured in the memory pass.
MEMORY_CELLS = ("s1_c02_two06.4_k200_snr+10", "s2_all_x1.0_two12.8_snr+10")
# deg^2 per rad^2, to convert the Cramer-Rao bound.
DEG2_PER_RAD2 = math.degrees(1.0) ** 2
# The ideal array of methods 1 to 3.
IDEAL = am.ArrayModel(N_ELEMENTS, SPACING)
# The scale-1 prior of the regularized fit and of the bound, and its standard deviations.
SIGMA1 = am.scale1_prior_covariance(N_ELEMENTS)
PRIOR_STD = am.scale1_prior_std(N_ELEMENTS)
# Calibration source power (linear): the calibration rule's SNR above the noise power.
CALIBRATION_POWER = NOISE_POWER * 10.0 ** (cb.CALIBRATION_SNR_DB / 10.0)

# Columns of the per-trial results, in file order; see the D2 section of ML_RADAR_ALGORITHM_AND_MODEL.md.
BASE_COLUMNS = (
    "trial",
    "true_0",
    "true_1",
    "center",
    "inside_span",
    "signal_power_ratio",
    "noise_power_ratio",
    "cal_rule_ok",
    "cal_snr_ratio",
    "err_gain_db_max",
    "err_gain_db_ms",
    "err_phase_deg_max",
    "err_phase_deg_ms",
    "err_position_max",
    "err_position_ms",
    "err_coupling_max",
    "err_coupling_ms",
    "plain_converged",
    "plain_nfev",
    "plain_condition",
    "plain_error",
    "reg_converged",
    "reg_nfev",
    "reg_condition",
    "reg_error",
    "fits_repeatable",
    "crb_0",
    "crb_1",
    "clb_0",
    "clb_1",
    "input_digest",
    "inputs_identical",
)
# Per method: the number of estimates found and the two estimate slots (NaN where empty).
METHOD_COLUMNS = tuple(f"{m}_{part}" for m in METHODS for part in ("found", "0", "1"))
COLUMNS = BASE_COLUMNS + METHOD_COLUMNS
# The calibration-fit columns, equal in every cell of a condition (common random numbers).
FIT_COLUMNS = tuple(c for c in BASE_COLUMNS if c.startswith(("plain_", "reg_")))
# Parts of a cell's trial that are timed, and of a fit task's trial; their times go to performance.json only.
TIMED_PARTS = METHODS + ("bounds", "trial")
FIT_TIMED_PARTS = ("fit_plain", "fit_regularized")


# ---------------------------------------------------------------- cells
@dataclass(frozen=True)
class Cell:
    """One cell of the diagnostic: one combination of the factors of plan section 5.10.

    Parameters
    ----------
    study : int
        1 (threshold, perfect array) or 2 (array errors).
    errors : str
        'none' or one of ERROR_SETS.
    scale : float
        Error scale; 0 exactly when errors is 'none'.
    snr_db : float
        SNR per source and per element (dB).
    snapshots : int
        Snapshots per trial, 1 to MAX_SNAPSHOTS.
    sources : int
        Number of sources, 1 or 2.
    separation_deg : float
        Separation of the two sources (deg); 0 for one source.
    width_deg : float
        The center angle is uniform within +/- this width (deg).
    """

    study: int
    errors: str
    scale: float
    snr_db: float
    snapshots: int
    sources: int
    separation_deg: float
    width_deg: float

    def __post_init__(self) -> None:
        """Validate the factors with clear ValueError messages (bools refused, NaN and infinity refused)."""
        # Whole numbers: real integers, not bools.
        for name in ("study", "snapshots", "sources"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int):
                raise ValueError(f"{name} must be an integer")
        # Real numbers: finite.
        for name in ("scale", "snr_db", "separation_deg", "width_deg"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError(f"{name} must be a finite number")
        if self.study not in (1, 2):
            raise ValueError("study must be 1 or 2")
        if self.errors not in ("none",) + ERROR_SETS:
            raise ValueError(f"errors must be 'none' or one of {ERROR_SETS}")
        # 'none' and scale 0 go together: both mean the perfect array.
        if (self.errors == "none") != (self.scale == 0):
            raise ValueError("scale must be 0 exactly when errors is 'none'")
        # One source has no separation; two sources have a positive one.
        if self.sources not in (1, 2) or (self.sources == 1) != (self.separation_deg == 0) or self.separation_deg < 0:
            raise ValueError("one source has separation 0, two sources a positive separation")
        if not 1 <= self.snapshots <= MAX_SNAPSHOTS:
            raise ValueError(f"snapshots must be from 1 to {MAX_SNAPSHOTS}")
        if self.width_deg <= 0 or self.scale < 0:
            raise ValueError("the width must be positive and the scale not negative")

    @property
    def label(self) -> str:
        """The source set: 'one', or 'two' with the separation (for example 'two06.4')."""
        return "one" if self.sources == 1 else f"two{self.separation_deg:04.1f}"

    @property
    def cell_id(self) -> str:
        """A unique ID that is safe as a file name: 's1_c02_one_k020_snr-20' or 's2_all_x1.0_two12.8_snr+10'."""
        if self.study == 1:
            # Study 1: center width, source set, snapshots, SNR.
            return f"s1_c{self.width_deg:02.0f}_{self.label}_k{self.snapshots:03d}_snr{self.snr_db:+03.0f}"
        # Study 2: error set, scale, source set, SNR (snapshots and width are fixed).
        return f"s2_{self.errors}_x{self.scale:.1f}_{self.label}_snr{self.snr_db:+03.0f}"

    @property
    def condition(self) -> str:
        """The calibration condition (study, errors, scale): the cells of one condition share their arrays and fits."""
        return f"s{self.study}_{self.errors}_x{self.scale:.1f}"

    def as_dict(self) -> dict:
        """The cell's factors and ID, JSON-ready (for the manifest)."""
        return dict(asdict(self), cell_id=self.cell_id)


def catalog() -> tuple:
    """Every cell of the full run, in a fixed order: Study 1 (252 cells), then Study 2 (96 cells)."""
    cells = []
    # Study 1: width, then source set, then snapshots, then SNR (one threshold curve per run of SNRs).
    for width in STUDY1_WIDTHS:
        for k, separation in STUDY1_SOURCES:
            for snapshots in STUDY1_SNAPSHOTS:
                for snr in STUDY1_SNRS:
                    cells.append(Cell(1, "none", 0.0, snr, snapshots, k, separation, width))
    # Study 2: scale 0 once, then every error set at every scale.
    conditions = [("none", 0.0)]
    for errors in ERROR_SETS:
        for scale in STUDY2_SCALES:
            conditions.append((errors, scale))
    for errors, scale in conditions:
        for k, separation in STUDY2_SOURCES:
            for snr in STUDY2_SNRS:
                cells.append(Cell(2, errors, scale, snr, STUDY2_SNAPSHOTS, k, separation, STUDY2_WIDTH))
    return tuple(cells)


def quick_catalog() -> tuple:
    """The 16 cells of --quick (plan section 5.10), in catalog order: a smoke run, not for analysis."""
    out = []
    for cell in catalog():
        # Study 1: width 2 deg, SNR 0 and 10 dB, both snapshot counts, every source set.
        if cell.study == 1 and cell.width_deg == 2.0 and cell.snr_db in (0.0, 10.0):
            out.append(cell)
        # Study 2: all errors at scale 1, and scale 0; 10 dB; both source sets.
        if cell.study == 2 and cell.snr_db == 10.0 and cell.condition in ("s2_all_x1.0", "s2_none_x0.0"):
            out.append(cell)
    return tuple(out)


# Every cell of the catalog by its ID (the quick cells are among them).
CELLS_BY_ID = {cell.cell_id: cell for cell in catalog()}


def select_cells(cells, patterns) -> tuple:
    """The cells whose ID matches any of the patterns (shell style, e.g. 's2_all_*'), in their given order.

    Parameters
    ----------
    cells : sequence of Cell
        The candidate cells.
    patterns : sequence of str
        Patterns; each must match at least one cell. No patterns select every cell.
    """
    if not patterns:
        return tuple(cells)
    # A pattern that matches nothing is almost surely a typing error: refuse it.
    for pattern in patterns:
        if not any(fnmatch.fnmatchcase(cell.cell_id, pattern) for cell in cells):
            raise ValueError(f"the cell pattern {pattern!r} matches no cell")
    chosen = []
    for cell in cells:
        # Keep a cell if any pattern matches its ID (case-sensitive).
        if any(fnmatch.fnmatchcase(cell.cell_id, pattern) for pattern in patterns):
            chosen.append(cell)
    return tuple(chosen)


# ---------------------------------------------------------------- fit tasks (the run's first step)
def condition_cells(cells) -> dict:
    """The first cell of every calibration condition among the cells, by condition, in first-seen order.

    Every cell of a condition gives the same arrays and captures (common random numbers), so its first
    cell stands for the condition in the fit tasks.

    Parameters
    ----------
    cells : sequence of Cell
        The cells.
    """
    out = {}
    for cell in cells:
        # setdefault keeps the first cell of each condition.
        out.setdefault(cell.condition, cell)
    return out


# The cell that stands for each condition of the catalog in its fit tasks.
CONDITION_CELLS = condition_cells(catalog())
# A fit-task key: condition, first trial, last trial (for example 'fits_s2_all_x1.0_t0050-0099').
FIT_KEY_PATTERN = re.compile(r"fits_(s[12]_[a-z]+_x[0-9]+\.[0-9])_t([0-9]+)-([0-9]+)")


def fit_key(condition: str, first: int, last: int) -> str:
    """The key of the fit task of trials first to last (both included) of one condition.

    Parameters
    ----------
    condition : str
        The condition (Cell.condition).
    first, last : int
        First and last trial of the block.
    """
    return f"{FIT_PREFIX}{condition}_t{first:04d}-{last:04d}"


def parse_fit_key(key: str) -> tuple:
    """(condition, first trial, last trial) of a fit-task key; ValueError for any other text.

    Parameters
    ----------
    key : str
        A task key.
    """
    # The whole key must match, and its condition must be one of the catalog's.
    match = FIT_KEY_PATTERN.fullmatch(key)
    if match is None or match.group(1) not in CONDITION_CELLS:
        raise ValueError(f"not a fit-task key: {key!r}")
    return match.group(1), int(match.group(2)), int(match.group(3))


def fit_blocks(trials: int) -> tuple:
    """(first, last) trial of every fit task of a run: blocks of FIT_BLOCK trials, the last one possibly shorter.

    Parameters
    ----------
    trials : int
        Trials per cell of the run.
    """
    # Consecutive blocks from trial 0; the last block ends at the run's last trial.
    return tuple((first, min(first + FIT_BLOCK, trials) - 1) for first in range(0, trials, FIT_BLOCK))


def fit_task_keys(cells, trials: int) -> tuple:
    """Every fit-task key of a run: each condition of its cells, block by block.

    Parameters
    ----------
    cells : sequence of Cell
        The run's cells.
    trials : int
        Trials per cell.
    """
    keys = []
    # Condition by condition, in the cells' order, then block by block.
    for condition in condition_cells(cells):
        for first, last in fit_blocks(trials):
            keys.append(fit_key(condition, first, last))
    return tuple(keys)


@dataclass(frozen=True)
class DiagnosticSettings:
    """The settings of one run that change its results (its cells are listed in the manifest).

    Parameters
    ----------
    trials : int
        Trials per cell (1000 for the full run).
    seed : int
        Root seed of every random stream.
    quick : bool
        True for a --quick smoke run.
    """

    trials: int = TRIALS
    seed: int = ROOT_SEED
    quick: bool = False

    def __post_init__(self) -> None:
        """Validate: integers that are not bools, at least one trial, a seed in [0, 2^63), quick a bool."""
        for name in ("trials", "seed"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int):
                raise ValueError(f"{name} must be an integer")
        if self.trials < 1:
            raise ValueError("trials must be at least 1")
        # SeedSequence takes any non-negative integer; this range keeps the manifest simple.
        if not 0 <= self.seed < 2**63:
            raise ValueError("seed must be in [0, 2^63)")
        if not isinstance(self.quick, bool):
            raise ValueError("quick must be True or False")


# ---------------------------------------------------------------- one trial
def trial_streams(seed: int, study: int, trial: int) -> dict:
    """The five named generators of one trial: stream j is SeedSequence(seed, spawn_key=(study, trial, j)).

    They depend only on the study, the trial and the stream, never on the cell, the order of the tasks or
    the workers (plan section 5.10).

    Parameters
    ----------
    seed : int
        Root seed.
    study : int
        1 or 2.
    trial : int
        Trial number, from 0.
    """
    streams = {}
    for j, name in enumerate(STREAMS):
        # The stream's own seed: the root seed and the key (study, trial, stream index).
        streams[name] = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(study, trial, j)))
    return streams


def error_config(cell: Cell) -> am.ArrayErrorConfig:
    """The array-error switches and scale of a cell ('none' turns every type off at scale 0).

    Parameters
    ----------
    cell : Cell
        The cell.
    """
    switches = {}
    for kind in ("gain", "phase", "position", "coupling"):
        # A type is on when the cell's error set is that type or 'all'.
        switches[kind] = cell.errors == "all" or cell.errors == kind
    return am.ArrayErrorConfig(**switches, scale=float(cell.scale))


def trial_angles(cell: Cell, rng) -> tuple:
    """(center, sorted true angles) of one trial: c = w u with u uniform on [-1, 1]; two sources at c -/+ sep/2.

    Parameters
    ----------
    cell : Cell
        The cell (width, sources, separation).
    rng : numpy.random.Generator
        The trial's angle stream.
    """
    # One uniform number per trial, scaled by the cell's width: the same u in every cell of a study.
    center = cell.width_deg * rng.uniform(-1.0, 1.0)
    if cell.sources == 1:
        return center, np.array([center])
    # Two sources, symmetric about the center.
    half = cell.separation_deg / 2.0
    return center, np.array([center - half, center + half])


def trial_snapshots(model, angles_deg, power: float, snapshots: int, signals_rng, noise_rng) -> tuple:
    """Snapshots X = A S + N through the true array, and the realized source and noise powers over their settings.

    Signals and noise come from their own streams, always drawn at the largest size (2 sources, 200
    snapshots) with unit power; a cell uses the first rows and columns (common random numbers).

    Parameters
    ----------
    model : ArrayModel
        The true array.
    angles_deg : array
        True source angles (deg).
    power : float
        Power of every source (linear).
    snapshots : int
        Snapshots K.
    signals_rng, noise_rng : numpy.random.Generator
        The trial's signal and noise streams.

    Returns
    -------
    (X of shape (8, K), realized source power over its setting, realized noise power over its setting)
    """
    shape_s = (MAX_SOURCES, MAX_SNAPSHOTS)
    shape_n = (N_ELEMENTS, MAX_SNAPSHOTS)
    # Unit-power complex Gaussian draws: real part, then imaginary part, half the power each.
    base_s = (signals_rng.normal(size=shape_s) + 1j * signals_rng.normal(size=shape_s)) / np.sqrt(2.0)
    base_n = (noise_rng.normal(size=shape_n) + 1j * noise_rng.normal(size=shape_n)) / np.sqrt(2.0)
    # The cell's part: its sources (rows) and snapshots (columns).
    unit_s = base_s[: len(angles_deg), :snapshots]
    unit_n = base_n[:, :snapshots]
    # Steering matrix of the true array, one column per source.
    a = model.steering(np.asarray(angles_deg, dtype=float))
    # Signals of power p (amplitude sqrt(p)) through the array, plus noise of power sigma^2 per element.
    x = a @ (np.sqrt(power) * unit_s) + np.sqrt(NOISE_POWER) * unit_n
    # Realized powers of the unit draws, which are the realized powers over their settings.
    return x, float(np.mean(np.abs(unit_s) ** 2)), float(np.mean(np.abs(unit_n) ** 2))


def error_summary(model) -> dict:
    """Largest magnitude and mean square of each error type of the true array, in dB, deg, wavelength and |c|.

    Parameters
    ----------
    model : ArrayModel
        The true array; absent error types count as zero.
    """
    n = model.n_elements
    values = {}
    # Gain: neper back to dB of amplitude.
    values["gain_db"] = np.zeros(n) if model.log_gain is None else np.asarray(model.log_gain) / am.NEPER_PER_DB
    # Phase: radian to degree.
    values["phase_deg"] = np.zeros(n) if model.phase is None else np.degrees(np.asarray(model.phase))
    # Position deviation: wavelengths.
    values["position"] = np.zeros(n) if model.position is None else np.asarray(model.position)
    # Coupling: the magnitude of each neighbour coefficient.
    values["coupling"] = np.zeros(n - 1) if model.coupling is None else np.abs(np.asarray(model.coupling))
    out = {}
    for name, v in values.items():
        # Largest magnitude (checked against the range) and mean square (checked against (sW)^2 / 3).
        out[f"err_{name}_max"] = float(np.max(np.abs(v)))
        out[f"err_{name}_ms"] = float(np.mean(v**2))
    return out


def calibration_snr_ratio(cal, model) -> float:
    """Mean over the captures of (lambda_1 - sigma^2) / (p ||a||^2): the realized calibration SNR over its setting.

    Parameters
    ----------
    cal : CalibrationData
        The trial's calibration captures.
    model : ArrayModel
        The true array.
    """
    # Largest eigenvalue and noise estimate of every capture.
    _, l1, s2 = cb.principal_components(cal)
    # The expected signal eigenvalue p ||a||^2 of each capture, through the true array.
    a = model.steering(np.asarray(cal.angles_deg, dtype=float))
    expected = CALIBRATION_POWER * np.sum(np.abs(a) ** 2, axis=0)
    return float(np.mean((l1 - s2) / expected))


def covariance_digest(r) -> str:
    """A short digest (16 hex digits of SHA-256) of a covariance matrix, to show that every method got the same one.

    Parameters
    ----------
    r : array
        The covariance a method received.
    """
    # The bytes of a contiguous copy, so equal matrices always give equal digests.
    return hashlib.sha256(np.ascontiguousarray(r).tobytes()).hexdigest()[:16]


def run_method(name: str, r, k: int, plain_model, reg_model, true_model) -> np.ndarray:
    """Angle estimates (deg, sorted) of one method of plan section 5.4; fewer than k if a spectrum has fewer peaks.

    Parameters
    ----------
    name : str
        One of METHODS.
    r : array
        The trial's sample covariance (8 x 8).
    k : int
        Number of sources.
    plain_model, reg_model : ArrayModel
        The arrays fitted by the plain and by the regularized calibration.
    true_model : ArrayModel
        The true array (the oracle's).
    """
    if name == "bartlett":
        # 1: Bartlett spectrum with the ideal array.
        return doa.spectrum_doa(lambda t: ar.bartlett_spectrum(r, SPACING, t), k, IDEAL)
    if name == "music":
        # 2: MUSIC with the ideal array on the forward-backward averaged covariance (no coherent sources in D2).
        r_fb = ar.forward_backward(r)
        return doa.spectrum_doa(lambda t: ar.music_spectrum(r_fb, SPACING, t, k), k, IDEAL)
    if name == "ml":
        # 3: maximum likelihood with the ideal array.
        return doa.ml_doa(r, IDEAL, k)
    if name in ("music_plain", "music_reg"):
        # 4a, 4b: MUSIC with a calibrated array, on the sample covariance (plan section 8 item 1).
        fitted = plain_model if name == "music_plain" else reg_model
        return doa.spectrum_doa(lambda t: ar.music_spectrum(r, SPACING, t, k, model=fitted), k, fitted)
    if name in ("ml_plain", "ml_reg"):
        # 5a, 5b: maximum likelihood with a calibrated array; 5b is the classical side of the gate.
        calibrated = plain_model if name == "ml_plain" else reg_model
        return doa.ml_doa(r, calibrated, k)
    if name == "oracle":
        # 6: maximum likelihood with the true array (possible only in simulation).
        return doa.ml_doa(r, true_model, k)
    raise ValueError(f"unknown method {name!r}")


def estimate(name: str, r, k: int, plain_model, reg_model, true_model) -> tuple:
    """One method's estimates padded to MAX_SOURCES with NaN, the number found, and the digest of its input.

    Parameters are those of ``run_method``.
    """
    # Digest of the covariance exactly as this method receives it.
    received = covariance_digest(r)
    est = np.asarray(run_method(name, r, k, plain_model, reg_model, true_model), dtype=float)
    # Fixed width: empty slots are NaN.
    padded = np.full(MAX_SOURCES, np.nan)
    padded[: est.size] = est
    return padded, int(est.size), received


def _timed(fn, *args):
    """(fn(*args), its wall time in seconds)."""
    start = time.perf_counter()
    out = fn(*args)
    return out, time.perf_counter() - start


def array_and_captures(cell: Cell, streams: dict) -> tuple:
    """(true array, calibration captures) of one trial, from the trial's own two streams for them.

    Parameters
    ----------
    cell : Cell
        Any cell of the condition (error set and scale).
    streams : dict
        The trial's streams (``trial_streams``).
    """
    # The true array: drawn errors in Study 2; every type off (the ideal array) in Study 1 and at scale 0.
    model = am.draw_array_errors(error_config(cell), streams["array_errors"], N_ELEMENTS, SPACING)
    # New calibration data of the true array in every trial, by the calibration rule (plan section 2.3).
    cal = cb.simulate_calibration(model, streams["calibration"], NOISE_POWER)
    return model, cal


def trial_inputs(cell: Cell, trial: int, seed: int) -> dict:
    """What all methods of a trial share: true array, angles, the snapshots' covariance, calibration data and checks.

    Parameters
    ----------
    cell : Cell
        The cell.
    trial : int
        Trial number.
    seed : int
        Root seed.
    """
    # The trial's streams depend on the study and the trial only (common random numbers across cells).
    streams = trial_streams(seed, cell.study, trial)
    center, angles = trial_angles(cell, streams["angles"])
    # The true array and its calibration captures, each from its own stream.
    model, cal = array_and_captures(cell, streams)
    # Source power from the SNR per element.
    power = NOISE_POWER * 10.0 ** (cell.snr_db / 10.0)
    x, signal_ratio, noise_ratio = trial_snapshots(model, angles, power, cell.snapshots, streams["signals"], streams["noise"])
    return {
        "center": center,
        "angles": angles,
        "model": model,
        "power": power,
        "r": ar.sample_covariance(x),
        "signal_ratio": signal_ratio,
        "noise_ratio": noise_ratio,
        "cal": cal,
    }


def fit_regularized_d2(cal):
    """The regularized fit as D2 runs it: the scale-1 prior and the noise weights of the captures (plan section 4.6)."""
    return cb.fit_regularized(cal, SIGMA1, cb.noise_weights(cal))


def trial_bounds(cell: Cell, inputs: dict) -> tuple:
    """(Cramer-Rao bound for the true array, calibration-limited bound) in deg^2, per source in sorted order.

    The calibration-limited bound uses the prior of the scale under test, s^2 Sigma_1 (plan section 8
    item 14); at scale 0 it is the Cramer-Rao bound itself.

    Parameters
    ----------
    cell : Cell
        The cell.
    inputs : dict
        The trial's inputs (``trial_inputs``).
    """
    angles, model, power = inputs["angles"], inputs["model"], inputs["power"]
    # Known-array bound, in rad^2 from array.stochastic_crb, converted to deg^2.
    crb = ar.stochastic_crb(N_ELEMENTS, SPACING, angles, power, NOISE_POWER, cell.snapshots, model=model) * DEG2_PER_RAD2
    if cell.scale == 0:
        # No array errors: nothing to calibrate, so the two bounds are the same.
        return crb, crb.copy()
    # Prior of the errors under test: the scale-1 covariance times the square of the scale.
    prior = cell.scale**2 * SIGMA1
    # Unknown array: information from that prior, the calibration captures and the trial (already in deg^2).
    clb = cb.calibration_limited_crb(model, angles, power, NOISE_POWER, cell.snapshots, prior)
    return crb, clb


def _fit_record(fit, truth) -> dict:
    """What the cells need of one fit, JSON-ready: its parameters, convergence flag, evaluations, condition
    number, and largest parameter error in units of ``scale1_prior_std``.

    That unit is the per-element scale-1 standard deviation sigma of each error type, as in D1's condition
    numbers. Gain, phase and position are fitted relative to element 0, so their own prior standard
    deviation is sqrt(2) sigma; the coupling parts have sigma itself (audit C3).

    Parameters
    ----------
    fit : CalibrationFit
        The fit.
    truth : array
        The true calibration parameters.
    """
    return {
        # The fitted parameters: a cell rebuilds the fitted array from them (floats survive JSON exactly).
        "eta": [float(v) for v in fit.eta],
        # The solver's own convergence flag (plan section 5.9: recorded for every trial).
        "converged": int(bool(fit.success)),
        "nfev": int(fit.n_evaluations),
        # Condition number of the fit's own objective at its solution (plan section 4.6).
        "condition": float(fit.report.condition_number),
        # Largest parameter error, each parameter in units of the per-element scale-1 standard deviation of
        # its type (PRIOR_STD); a relative gain, phase or position parameter has sqrt(2) times that as its
        # own prior standard deviation (audit C3).
        "error": float(np.max(np.abs((np.asarray(fit.eta) - truth) / PRIOR_STD))),
    }


def trial_fits(cell: Cell, trial: int, seed: int) -> tuple:
    """Both calibration fits of one trial of a condition, as records ({'plain', 'reg'}), and their wall times (s).

    Parameters
    ----------
    cell : Cell
        Any cell of the condition (they all give the same array and captures).
    trial : int
        Trial number.
    seed : int
        Root seed.
    """
    # Only the array and the captures are needed, drawn from the trial's streams exactly as in trial_inputs.
    model, cal = array_and_captures(cell, trial_streams(seed, cell.study, trial))
    # Both fits on the same captures; a fit that did not converge is used as it is.
    plain, t_plain = _timed(cb.fit_plain, cal)
    reg, t_reg = _timed(fit_regularized_d2, cal)
    # The parameters a perfect fit would find, to measure each fit's error.
    truth = cb.true_parameters(model)
    return {"plain": _fit_record(plain, truth), "reg": _fit_record(reg, truth)}, {"fit_plain": t_plain, "fit_regularized": t_reg}


def fit_block(cell: Cell, first: int, last: int, seed: int) -> dict:
    """Both fits of trials first to last of the cell's condition, then those of the first trial once more.

    The repeat comes after the other fits of the block, so it would show a fit that depends on what the
    process computed before (as SciPy's 'lm' solver did on the plain fit, see calibration.py).

    Parameters
    ----------
    cell : Cell
        Any cell of the condition.
    first, last : int
        First and last trial (both included).
    seed : int
        Root seed.

    Returns
    -------
    {'condition', 'first', 'last', 'rows', 'repeatable', 'timing'}, JSON-ready: rows[i] holds the records
    of trial first + i; repeatable is 1 if the repeated fits are bit-identical to the first ones, else 0.
    """
    # One pair of fit records per trial, in trial order.
    rows = []
    # Seconds of each fit summed over the block's trials.
    totals = {part: 0.0 for part in FIT_TIMED_PARTS}
    for trial in range(first, last + 1):
        # Both fits of this trial, and their times.
        records, seconds = trial_fits(cell, trial, seed)
        rows.append(records)
        for part, value in seconds.items():
            totals[part] += value
    # The repeat check: the same fits again; the exact JSON texts must agree (every bit of every number).
    again, _ = trial_fits(cell, first, seed)
    same = json.dumps(again, sort_keys=True) == json.dumps(rows[0], sort_keys=True)
    repeatable = int(same)
    # JSON-ready: the checkpoint saves it as one task file.
    return {"condition": cell.condition, "first": first, "last": last, "rows": rows, "repeatable": repeatable, "timing": {"trials": last - first + 1, "seconds": totals}}


def measure_fit_task(key: str, settings: dict) -> dict:
    """Both fits of one block of trials of one condition: the task function of the run's first step.

    Parameters
    ----------
    key : str
        The fit-task key (``fit_key``).
    settings : dict
        ``asdict(DiagnosticSettings)``.
    """
    # The validated settings, then the condition and the trials that the key names.
    s = DiagnosticSettings(**settings)
    condition, first, last = parse_fit_key(key)
    # The condition's first catalog cell stands for all of its cells (the same arrays and captures).
    return fit_block(CONDITION_CELLS[condition], first, last, s.seed)


def validate_fit_result(key: str, value, trials: int) -> Optional[str]:
    """None if value is a complete result of fit task key, else a short reason.

    Parameters
    ----------
    key : str
        The fit-task key.
    value : object
        A task result (from a worker or from a checkpoint file).
    trials : int
        Trials per cell of the run.
    """
    try:
        condition, first, last = parse_fit_key(key)
    except ValueError:
        # A key of another kind, or of no condition of the catalog.
        return "not a fit-task key"
    # The block must be one of the blocks of this run's trial count.
    if (first, last) not in fit_blocks(trials):
        return "its trials are not a block of this run"
    # The six fields of fit_block's result, and nothing else.
    if not isinstance(value, dict) or set(value) != {"condition", "first", "last", "rows", "repeatable", "timing"}:
        return "not a fit-task result"
    # It names exactly the key's condition and trials.
    if value["condition"] != condition or value["first"] != first or value["last"] != last:
        return "it names other trials"
    # The repeat flag is 0 or 1.
    if value["repeatable"] not in (0, 1):
        return "its repeat flag is malformed"
    # Timing: the block's trial count and one total per fit.
    timing = value["timing"]
    if not isinstance(timing, dict) or timing.get("trials") != last - first + 1 or not isinstance(timing.get("seconds"), dict):
        return "its timing is malformed"
    if set(timing["seconds"]) != set(FIT_TIMED_PARTS):
        return "its timing has other parts"
    # One pair of records per trial of the block.
    rows = value["rows"]
    if not isinstance(rows, list) or len(rows) != last - first + 1:
        return f"it does not have {last - first + 1} trials"
    # Every trial: both records, each with its parameters and four numbers.
    for row in rows:
        if not isinstance(row, dict) or set(row) != {"plain", "reg"}:
            return "a trial is malformed"
        for record in row.values():
            if not isinstance(record, dict) or set(record) != {"eta", "converged", "nfev", "condition", "error"}:
                return "a fit record is malformed"
            if not isinstance(record["eta"], list) or len(record["eta"]) != PRIOR_STD.size:
                return "a fit record has the wrong number of parameters"
    return None


def validate_task(key: str, value, trials: int) -> Optional[str]:
    """Either kind of task of a run: a fit task by its key's prefix, otherwise a cell.

    Parameters are those of ``validate_fit_result``.
    """
    # Fit-task keys start with FIT_PREFIX; no cell ID does.
    if key.startswith(FIT_PREFIX):
        return validate_fit_result(key, value, trials)
    return validate_cell_result(key, value, trials)


def _block_trials(block: dict) -> list:
    """The per-trial fits of one fit-task result, each with the task's repeat flag: [{'plain', 'reg', 'repeatable'}]."""
    return [{"plain": row["plain"], "reg": row["reg"], "repeatable": block["repeatable"]} for row in block["rows"]]


def condition_fits(checkpoint: Checkpoint, condition: str, trials: int) -> list:
    """Both fits of every trial of one condition, read from the run's fit tasks in the checkpoint, by trial.

    Parameters
    ----------
    checkpoint : Checkpoint
        The run's checkpoint, holding every fit task of the condition.
    condition : str
        The condition.
    trials : int
        Trials per cell.
    """

    def validate(key, value):
        """A complete fit-task result of this run, or the reason why not."""
        return validate_fit_result(key, value, trials)

    # The blocks in trial order give the trials in order.
    out = []
    for first, last in fit_blocks(trials):
        # A missing or damaged fit task stops the cell: it cannot be measured without its fits.
        out += _block_trials(checkpoint.read(fit_key(condition, first, last), validate=validate))
    return out


def run_trial(cell: Cell, trial: int, seed: int, fits: dict) -> tuple:
    """One trial of one cell: (its row, in COLUMNS order; the wall time of each timed part in seconds).

    Parameters
    ----------
    cell : Cell
        The cell.
    trial : int
        Trial number.
    seed : int
        Root seed.
    fits : dict
        The trial's two fits, computed once for its condition: {'plain', 'reg', 'repeatable'} (``fit_block``).
    """
    start = time.perf_counter()
    inputs = trial_inputs(cell, trial, seed)
    angles, model, r, k = inputs["angles"], inputs["model"], inputs["r"], cell.sources
    cal = inputs["cal"]
    # The fitted arrays, rebuilt from the fitted parameters exactly as the fits built them.
    plain_model = am.model_from_parameters(fits["plain"]["eta"], N_ELEMENTS, SPACING)
    reg_model = am.model_from_parameters(fits["reg"]["eta"], N_ELEMENTS, SPACING)
    seconds = {}
    values = {
        "trial": trial,
        "true_0": float(angles[0]),
        # A one-source cell pads the second angle with NaN.
        "true_1": float(angles[1]) if k == 2 else math.nan,
        "center": float(inputs["center"]),
        # Every source inside the calibrated span of +/-40 degrees.
        "inside_span": int(bool(np.all(np.abs(angles) <= CALIBRATED_SPAN_DEG))),
        "signal_power_ratio": inputs["signal_ratio"],
        "noise_power_ratio": inputs["noise_ratio"],
        # The captures follow the calibration rule: the three angles and 100 snapshots.
        "cal_rule_ok": int(cal.angles_deg == cb.CALIBRATION_ANGLES_DEG and cal.n_snapshots == cb.CALIBRATION_SNAPSHOTS),
        "cal_snr_ratio": calibration_snr_ratio(cal, model),
        "input_digest": covariance_digest(r),
    }
    values.update(error_summary(model))
    # Each fit's convergence flag, evaluations, condition number and error (plan section 5.9: every trial).
    for prefix in ("plain", "reg"):
        for part in ("converged", "nfev", "condition", "error"):
            values[f"{prefix}_{part}"] = fits[prefix][part]
    # 1 if the fit task behind these fits repeated its first fit bit for bit.
    values["fits_repeatable"] = fits["repeatable"]
    # Every method gets the same sample covariance; the digest each one received is compared below.
    digests = []
    for name in METHODS:
        (padded, found, received), seconds[name] = _timed(estimate, name, r, k, plain_model, reg_model, model)
        digests.append(received)
        values[f"{name}_found"] = found
        values[f"{name}_0"] = float(padded[0])
        values[f"{name}_1"] = float(padded[1])
    values["inputs_identical"] = int(all(d == values["input_digest"] for d in digests))
    (crb, clb), seconds["bounds"] = _timed(trial_bounds, cell, inputs)
    for j in range(MAX_SOURCES):
        # One bound per source; NaN padding for the missing second source.
        values[f"crb_{j}"] = float(crb[j]) if j < k else math.nan
        values[f"clb_{j}"] = float(clb[j]) if j < k else math.nan
    seconds["trial"] = time.perf_counter() - start
    # The row in the fixed column order.
    return [values[c] for c in COLUMNS], seconds


def measure_cell(cell_id: str, settings: dict, checkpoint: Optional[Checkpoint] = None) -> dict:
    """Measure every trial of one cell: the task function of the run's second step (module level, for workers).

    Parameters
    ----------
    cell_id : str
        The cell's ID.
    settings : dict
        ``asdict(DiagnosticSettings)``.
    checkpoint : Checkpoint, optional
        The run's checkpoint, whose fit tasks hold this cell's fits. Without it (direct use, tests) the cell
        fits its condition itself, in the same blocks, which gives the same fits.

    Returns
    -------
    {'cell', 'columns', 'rows', 'timing'}, JSON-ready; rows in trial order.
    """
    s = DiagnosticSettings(**settings)
    cell = CELLS_BY_ID[cell_id]
    if checkpoint is not None:
        # The fits of the cell's condition, computed once by the run's first step.
        fits = condition_fits(checkpoint, cell.condition, s.trials)
    else:
        # Direct use: the same blocks, fitted here.
        fits = []
        for first, last in fit_blocks(s.trials):
            fits += _block_trials(fit_block(cell, first, last, s.seed))
    rows = []
    # Seconds summed over the trials, per timed part.
    totals = {part: 0.0 for part in TIMED_PARTS}
    for trial in range(s.trials):
        row, seconds = run_trial(cell, trial, s.seed, fits[trial])
        rows.append(row)
        for part, value in seconds.items():
            totals[part] += value
    return {"cell": cell_id, "columns": list(COLUMNS), "rows": rows, "timing": {"trials": s.trials, "seconds": totals}}


def validate_cell_result(key: str, value, trials: int) -> Optional[str]:
    """None if value is a complete result of cell key with the given number of trials, else a short reason.

    Parameters
    ----------
    key : str
        The cell ID.
    value : object
        A task result (from a worker or from a checkpoint file).
    trials : int
        Trials per cell.
    """
    # The four fields of measure_cell's result, and nothing else.
    if not isinstance(value, dict) or set(value) != {"cell", "columns", "rows", "timing"}:
        return "not a cell result"
    if value["cell"] != key:
        return "it names another cell"
    if value["columns"] != list(COLUMNS):
        return "it has other columns"
    # Timing: the trial count and one total per timed part.
    timing = value["timing"]
    if not isinstance(timing, dict) or timing.get("trials") != trials or not isinstance(timing.get("seconds"), dict):
        return "its timing is malformed"
    if set(timing["seconds"]) != set(TIMED_PARTS):
        return "its timing has other parts"
    rows = value["rows"]
    if not isinstance(rows, list) or len(rows) != trials:
        return f"it does not have {trials} trials"
    # Every row: the right length and its own trial number first.
    for t, row in enumerate(rows):
        if not isinstance(row, list) or len(row) != len(COLUMNS) or row[0] != t:
            return f"trial {t} is malformed"
    return None


# ---------------------------------------------------------------- tables, outliers and data checks
def cell_table(value) -> dict:
    """The per-trial results of one cell as arrays by column (floats; the digest column as strings).

    Parameters
    ----------
    value : dict
        A cell result (``measure_cell``) or the same read from its CSV file (``read_cell_csv``).
    """
    columns = list(value["columns"])
    rows = value["rows"]
    table = {}
    for i, name in enumerate(columns):
        # Column i of every row.
        data = [row[i] for row in rows]
        # The digest stays text; everything else becomes a float array (NaN included).
        table[name] = np.array(data, dtype=object) if name == "input_digest" else np.array(data, dtype=float)
    return table


def method_errors(cell: Cell, table: dict, method: str) -> np.ndarray:
    """Matched errors (deg) of one method in one cell, shape (T, k), NaN for missing estimates.

    Parameters
    ----------
    cell : Cell
        The cell.
    table : dict
        Its per-trial table.
    method : str
        One of METHODS.
    """
    k = cell.sources
    # Estimates and true angles of the k sources, one row per trial.
    est = np.column_stack([table[f"{method}_{j}"] for j in range(k)])
    truth = np.column_stack([table[f"true_{j}"] for j in range(k)])
    return dm.matched_errors(est, truth)


def method_outliers(cell: Cell, table: dict, method: str) -> np.ndarray:
    """Outlier flag of every trial of one method in one cell (plan section 5.10).

    Parameters are those of ``method_errors``.
    """
    return dm.outliers(method_errors(cell, table, method), table[f"{method}_found"])


@dataclass(frozen=True)
class CheckResult:
    """Result of one data check over all cells.

    Parameters
    ----------
    name : str
        Check name.
    limit : str
        Its frozen limit, in words.
    passed : bool
        True if every cell passed.
    failures : tuple
        (cell ID, detail) of every failing cell.
    """

    name: str
    limit: str
    passed: bool
    failures: tuple


def _check_no_nan(cell: Cell, tab: dict) -> Optional[str]:
    """No NaN outside the padding; estimate slots filled exactly up to the number found; bounds finite and positive."""
    k = cell.sources
    # Padding of a one-source cell: its second true angle and second bounds.
    padding = {"true_1", "crb_1", "clb_1"} if k == 1 else set()
    for name in BASE_COLUMNS:
        if name == "input_digest" or name in padding:
            continue
        if np.any(np.isnan(tab[name])):
            return f"NaN in {name}"
    for m in METHODS:
        found = tab[f"{m}_found"]
        if np.any((found < 0) | (found > k)):
            return f"{m} found an impossible number of estimates"
        for j in range(MAX_SOURCES):
            # Slot j is filled exactly when the method found more than j estimates.
            filled = ~np.isnan(tab[f"{m}_{j}"])
            if np.any(filled != (j < found)):
                return f"{m} slot {j} does not match the number found"
    for j in range(k):
        for bound in ("crb", "clb"):
            v = tab[f"{bound}_{j}"]
            if not np.all(np.isfinite(v) & (v > 0)):
                return f"{bound}_{j} is not finite and positive"
    return None


def _check_angles(cell: Cell, tab: dict) -> Optional[str]:
    """|c| <= w, the separation equal to its setting, and the mean of c / w within 5 SE of 0 (SE = 1/sqrt(3T))."""
    t = tab["center"].size
    # The tiny tolerance absorbs the rounding of w u.
    if np.any(np.abs(tab["center"]) > cell.width_deg * (1 + 1e-12)):
        return "a center lies outside the width"
    if cell.sources == 2:
        if np.any(np.abs(tab["true_1"] - tab["true_0"] - cell.separation_deg) > 1e-9):
            return "a separation differs from its setting"
    elif np.any(tab["true_0"] != tab["center"]):
        return "the source is not at the center"
    # u = c / w is uniform on [-1, 1]: mean 0, variance 1/3.
    z = np.mean(tab["center"] / cell.width_deg) * math.sqrt(3.0 * t)
    return None if abs(z) <= CHECK_SE else f"mean center at {z:.1f} SE"


def _check_snr(cell: Cell, tab: dict) -> Optional[str]:
    """Realized source and noise powers within 5 SE of their settings (SE = 1/sqrt(kKT) and 1/sqrt(8KT))."""
    t = tab["trial"].size
    # |z|^2 of a unit complex Gaussian has mean 1 and variance 1: k K values per trial for the sources.
    zs = (np.mean(tab["signal_power_ratio"]) - 1.0) * math.sqrt(cell.sources * cell.snapshots * t)
    # And 8 K values per trial for the noise.
    zn = (np.mean(tab["noise_power_ratio"]) - 1.0) * math.sqrt(N_ELEMENTS * cell.snapshots * t)
    if abs(zs) > CHECK_SE:
        return f"source power at {zs:.1f} SE"
    return None if abs(zn) <= CHECK_SE else f"noise power at {zn:.1f} SE"


def _check_array_errors(cell: Cell, tab: dict) -> Optional[str]:
    """Zero for types that are off; within s W and with mean square (sW)^2/3 within 5 SE for types that are on."""
    config = error_config(cell)
    t = tab["trial"].size
    for name, switch in ERROR_SWITCH.items():
        mx, ms = tab[f"err_{name}_max"], tab[f"err_{name}_ms"]
        if not getattr(config, switch) or config.scale == 0:
            # A type that is off leaves no trace in the true array.
            if np.any(mx != 0) or np.any(ms != 0):
                return f"{name} errors present although off"
            continue
        # The range at this scale.
        w = config.scale * ERROR_RANGES[name]
        if np.any(mx > w * (1 + 1e-12)):
            return f"{name} error outside its range"
        # x uniform on [-w, w] (or |c| uniform on [0, w]): E x^2 = w^2/3, var x^2 = 4 w^4 / 45; M values per array.
        se = w**2 * math.sqrt(4.0 / 45.0) / math.sqrt(ERROR_COUNTS[name] * t)
        z = (np.mean(ms) - w**2 / 3.0) / se
        if abs(z) > CHECK_SE:
            return f"{name} mean square at {z:.1f} SE"
    return None


def _check_calibration(cell: Cell, tab: dict) -> Optional[str]:
    """Captures by the calibration rule, and their realized SNR within 5 SE of the setting (SE = 1/sqrt(300T))."""
    t = tab["trial"].size
    if np.any(tab["cal_rule_ok"] != 1):
        return "a calibration capture breaks the rule"
    # Three captures of 100 snapshots per trial: 300 unit-variance power samples.
    z = (np.mean(tab["cal_snr_ratio"]) - 1.0) * math.sqrt(300.0 * t)
    return None if abs(z) <= CHECK_SE else f"calibration SNR at {z:.1f} SE"


def _check_inputs(cell: Cell, tab: dict) -> Optional[str]:
    """Every method of every trial received the same sample covariance."""
    return None if np.all(tab["inputs_identical"] == 1) else "a method received another covariance"


def _check_study1_oracle(cell: Cell, tab: dict) -> Optional[str]:
    """In Study 1 the oracle equals method 3 exactly, because the true array is the ideal one."""
    if cell.study != 1:
        return None
    for part in ("found", "0", "1"):
        # equal_nan: an empty slot of both counts as equal.
        if not np.array_equal(tab[f"oracle_{part}"], tab[f"ml_{part}"], equal_nan=True):
            return "the oracle differs from method 3"
    return None


def _check_bounds(cell: Cell, tab: dict) -> Optional[str]:
    """The calibration-limited bound is at least the Cramer-Rao bound (to 1e-9, relative), and equal to it at scale 0."""
    for j in range(cell.sources):
        crb, clb = tab[f"crb_{j}"], tab[f"clb_{j}"]
        if cell.scale == 0 and not np.array_equal(crb, clb):
            return "at scale 0 the two bounds differ"
        if np.any(clb < crb * (1 - 1e-9)):
            return "the calibration-limited bound is below the Cramer-Rao bound"
    return None


def _check_fits_repeatable(cell: Cell, tab: dict) -> Optional[str]:
    """Every trial's fits come from a fit task whose repeated first fit was bit-identical (fit_block)."""
    # The trials whose fits come from a fit task that failed its repeat.
    bad = int(np.sum(tab["fits_repeatable"] != 1))
    if bad:
        return f"{bad} trials come from fit tasks whose repeated fit differed"
    return None


# The per-cell data checks with their frozen limits (plan section 5.10; "Fits repeatable" added in d2-v2).
CELL_CHECKS = (
    ("No NaN", "none outside the padding; every bound finite and positive", _check_no_nan),
    ("Angles", "|c| <= w; separation equal to its setting to 1e-9 deg; mean c/w within 5 SE of 0", _check_angles),
    ("Realized SNR", "source and noise powers within 5 SE of their settings", _check_snr),
    ("Array errors", "zero when off; within s times the range, mean square within 5 SE, when on", _check_array_errors),
    ("Calibration", "captures at -40, 0, +40 deg with 100 snapshots; realized SNR within 5 SE", _check_calibration),
    ("Identical inputs", "every method received the same sample covariance", _check_inputs),
    ("Study 1 oracle", "equal to method 3 exactly", _check_study1_oracle),
    ("Bounds", "calibration-limited bound >= Cramer-Rao bound; equal at scale 0", _check_bounds),
    ("Fits repeatable", "each fit task fits its first trial twice with bit-identical results", _check_fits_repeatable),
)
# The check across cells.
COMMON_CHECK = ("Common random numbers", "c/w equal in every cell of a study; fits equal in every cell of a condition")


def _check_common_draws(cells, tables) -> list:
    """Common random numbers: c / w equal in every cell of a study, the fits equal in every cell of a condition.

    Parameters
    ----------
    cells : sequence of Cell
        The run's cells.
    tables : dict
        Per-trial table of every cell, by cell ID.
    """
    failures = []
    # The first cell of each study and of each condition is the reference of the others.
    first_u = {}
    first_fits = {}
    for cell in cells:
        tab = tables[cell.cell_id]
        # The uniform number u behind each trial's center.
        u = tab["center"] / cell.width_deg
        ref = first_u.setdefault(cell.study, u)
        if ref.shape != u.shape or np.max(np.abs(ref - u)) > 1e-12:
            failures.append((cell.cell_id, "its centers differ from the study's other cells"))
            continue
        # Same captures and same array in every cell of a condition, so exactly the same fits.
        fits = np.column_stack([tab[c] for c in FIT_COLUMNS])
        ref_fits = first_fits.setdefault(cell.condition, fits)
        if not np.array_equal(ref_fits, fits):
            failures.append((cell.cell_id, "its calibration fits differ from the condition's other cells"))
    return failures


def data_checks(cells, tables) -> tuple:
    """Every data check of plan section 5.10 over all cells: one CheckResult per check.

    Parameters
    ----------
    cells : sequence of Cell
        The run's cells.
    tables : dict
        Per-trial table of every cell, by cell ID.
    """
    out = []
    for name, limit, check in CELL_CHECKS:
        failures = []
        for cell in cells:
            # None means the cell passes; otherwise a short detail.
            detail = check(cell, tables[cell.cell_id])
            if detail is not None:
                failures.append((cell.cell_id, detail))
        out.append(CheckResult(name, limit, not failures, tuple(failures)))
    common = _check_common_draws(cells, tables)
    out.append(CheckResult(COMMON_CHECK[0], COMMON_CHECK[1], not common, tuple(common)))
    return tuple(out)


# ---------------------------------------------------------------- files
def _csv_value(v):
    """A CSV field: integers and text as they are, floats by their shortest exact repr ('nan' and 'inf' included)."""
    if isinstance(v, float):
        # float() first: under NumPy 2 a NumPy float would print as 'np.float64(...)'.
        return repr(float(v))
    return v


def cell_csv_text(value) -> str:
    """The per-trial CSV text of one cell: a header line, then one line per trial (LF line ends).

    Parameters
    ----------
    value : dict
        A cell result.
    """
    out = io.StringIO()
    # LF line ends: the same bytes on every system.
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(value["columns"])
    for row in value["rows"]:
        writer.writerow([_csv_value(v) for v in row])
    return out.getvalue()


def read_cell_csv(path) -> dict:
    """Read one cell's CSV back as {'columns', 'rows'}: floats, and the digest as text.

    Parameters
    ----------
    path : str or Path
        The CSV file.
    """
    with Path(path).open(encoding="utf-8", newline="") as stream:
        reader = csv.reader(stream)
        columns = next(reader)
        # The one text column.
        digest = columns.index("input_digest")
        rows = []
        for line in reader:
            # float() reads 'nan' and 'inf' as well.
            rows.append([v if i == digest else float(v) for i, v in enumerate(line)])
    return {"columns": columns, "rows": rows}


def git_commit() -> str:
    """The git commit of the package's repository (40 hex digits), or 'unknown' outside a repository or without git."""
    try:
        # Asked from the package folder, so the answer is the repository this code comes from.
        out = subprocess.run(["git", "rev-parse", "HEAD"], cwd=str(Path(__file__).resolve().parent), capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        return "unknown"
    text = out.stdout.strip()
    return text if out.returncode == 0 and re.fullmatch(r"[0-9a-f]{40}", text) else "unknown"


def source_digest() -> str:
    """SHA-256 over the names and bytes of the package's Python files: any change of the code changes it."""
    digest = hashlib.sha256()
    for path in sorted(Path(__file__).resolve().parent.glob("*.py")):
        # Name and content, separated, so moving text between files changes the digest too.
        digest.update(path.name.encode("utf-8") + b"\0" + path.read_bytes() + b"\0")
    return digest.hexdigest()


def canonical_command(settings: DiagnosticSettings, patterns) -> str:
    """The command that gives these results, without --output, --workers and --resume (they change no result).

    Parameters
    ----------
    settings : DiagnosticSettings
        The run's settings.
    patterns : sequence of str
        The --cells patterns, if any.
    """
    parts = ["python", "-m", TOOL]
    if settings.quick:
        parts.append("--quick")
    # Options only where they differ from their defaults, so equal runs have equal commands.
    if settings.trials != (QUICK_TRIALS if settings.quick else TRIALS):
        parts += ["--trials", str(settings.trials)]
    if settings.seed != ROOT_SEED:
        parts += ["--seed", str(settings.seed)]
    if patterns:
        parts += ["--cells", ",".join(patterns)]
    return " ".join(parts)


def build_manifest(settings: DiagnosticSettings, cells, patterns=()) -> dict:
    """The run's manifest, which is also its checkpoint fingerprint: settings, cells, code and versions, no timestamps.

    Parameters
    ----------
    settings : DiagnosticSettings
        The run's settings.
    cells : sequence of Cell
        The run's cells.
    patterns : sequence of str
        The --cells patterns, if any.
    """
    return {
        "tool": TOOL,
        "benchmark_version": BENCHMARK_VERSION,
        "command": canonical_command(settings, patterns),
        "settings": asdict(settings),
        # The frozen scene of plan section 5.10.
        "scene": {
            "n_elements": N_ELEMENTS,
            "spacing_wavelengths": SPACING,
            "noise_power": NOISE_POWER,
            "max_sources": MAX_SOURCES,
            "max_snapshots": MAX_SNAPSHOTS,
            "calibrated_span_deg": CALIBRATED_SPAN_DEG,
        },
        "streams": list(STREAMS),
        "methods": list(METHODS),
        "columns": list(COLUMNS),
        # The calibration rule of plan section 2.3 and the regularized fit's settings.
        "calibration": {
            "angles_deg": list(cb.CALIBRATION_ANGLES_DEG),
            "snr_db": cb.CALIBRATION_SNR_DB,
            "snapshots": cb.CALIBRATION_SNAPSHOTS,
            "regularized_prior": "scale-1 prior Sigma_1 with the noise weights s_i^2",
            # SciPy's least-squares method of both fits (d2-v1 used 'lm'), and the trials per fit task.
            "solver": cb.SOLVER_METHOD,
            "fit_task_trials": FIT_BLOCK,
        },
        "bounds": {"calibration_limited_prior": "scale^2 * Sigma_1; the Cramer-Rao bound at scale 0"},
        # The frozen metric constants the analysis uses.
        "metrics": {
            "outlier_limit_deg": dm.OUTLIER_LIMIT_DEG,
            "threshold_rate": dm.THRESHOLD_RATE,
            "wilson_z": dm.WILSON_Z,
            "bootstrap_resamples": dm.BOOTSTRAP_RESAMPLES,
            "bootstrap_seed": dm.BOOTSTRAP_SEED,
        },
        "data_check_limits": {name: limit for name, limit, _ in CELL_CHECKS},
        "cells": [cell.as_dict() for cell in cells],
        # Code and environment: a resume with other code or versions is refused.
        "git_commit": git_commit(),
        "source_digest": source_digest(),
        "versions": {
            "radar_sim": __version__,
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "platform": f"{sys.platform}-{platform.machine()}",
        },
    }


def table_cell(text: str) -> str:
    """Text that is safe inside a Markdown table cell: each pipe character escaped (a limit may say |c| <= w).

    Parameters
    ----------
    text : str
        The cell's text.
    """
    return text.replace("|", "\\|")


def render_report(manifest: dict, cells, tables, checks) -> str:
    """report.md: the data checks first, then the fits' convergence, then every method's outlier rate per cell.

    It holds no run time, so a resumed run and an uninterrupted one give the same text.

    Parameters
    ----------
    manifest : dict
        The run's manifest.
    cells : sequence of Cell
        The run's cells.
    tables : dict
        Per-trial table of every cell.
    checks : tuple of CheckResult
        The data checks.
    """
    trials = manifest["settings"]["trials"]
    lines = [f"# D2 diagnostic ({manifest['benchmark_version']})", ""]
    lines.append(f"{len(cells)} cells, {trials} trials per cell, seed {manifest['settings']['seed']}. Command: `{manifest['command']}`.")
    if manifest["settings"]["quick"]:
        lines += ["", "**Quick run: a smoke test, not for analysis.**"]
    # Data checks first (plan section 5.9).
    lines += ["", "## Data checks", "", "| Check | Limit | Result |", "|---|---|---|"]
    for check in checks:
        result = "pass" if check.passed else f"**FAIL** in {len(check.failures)} cells"
        lines.append(f"| {check.name} | {table_cell(check.limit)} | {result} |")
    failed = [c for c in checks if not c.passed]
    if failed:
        # Up to five failing cells per check, so the cause can be found.
        lines += ["", "The gate is not read on this run (plan section 5.9). First failures:", ""]
        for check in failed:
            for cell_id, detail in check.failures[:5]:
                lines.append(f"- {check.name}: {cell_id}: {detail}")
    # The fits are the same in every cell of a condition (common random numbers): count them in its first cell.
    lines += ["", "## Calibration fits", "", "Converged fits out of the trials, per condition (the fits are the same in every cell of a condition).", ""]
    lines += ["| Condition | Plain fit converged | Regularized fit converged |", "|---|---|---|"]
    seen = set()
    for cell in cells:
        if cell.condition in seen:
            continue
        seen.add(cell.condition)
        tab = tables[cell.cell_id]
        lines.append(f"| {cell.condition} | {int(tab['plain_converged'].sum())} of {trials} | {int(tab['reg_converged'].sum())} of {trials} |")
    # Outlier rates of every method, one table per study.
    for study in (1, 2):
        chosen = [cell for cell in cells if cell.study == study]
        if not chosen:
            continue
        lines += ["", f"## Study {study}: outlier rate per method", ""]
        lines.append("| Cell | " + " | ".join(METHOD_LABELS[m] for m in METHODS) + " |")
        lines.append("|---|" + "---|" * len(METHODS))
        for cell in chosen:
            tab = tables[cell.cell_id]
            rates = [f"{np.mean(method_outliers(cell, tab, m)):.3f}" for m in METHODS]
            lines.append(f"| {cell.cell_id} | " + " | ".join(rates) + " |")
    lines += ["", "Intervals, RMSE, the ratios to the bounds and the gate: run `python -m radar_sim.doa_analysis` on this folder.", ""]
    return "\n".join(lines)


def memory_pass(seed: int, cell_ids=MEMORY_CELLS) -> dict:
    """Peak traced memory (KiB) of every method, both fits and the bounds, in trial 0 of each given cell.

    A separate short pass after the main run, so that tracemalloc does not slow the run (plan section 8 item 9).

    Parameters
    ----------
    seed : int
        Root seed.
    cell_ids : sequence of str
        The cells to measure.
    """
    out = {}
    for cell_id in cell_ids:
        cell = CELLS_BY_ID[cell_id]
        # The trial's inputs are made outside the traced parts.
        inputs = trial_inputs(cell, 0, seed)
        peaks = {}

        def traced(part, fn, *args):
            """Run fn(*args) under tracemalloc, keep its peak in KiB under part, and return its result."""
            tracemalloc.start()
            try:
                result = fn(*args)
                # get_traced_memory() returns (current, peak) in bytes.
                peaks[part] = tracemalloc.get_traced_memory()[1] / 1024.0
            finally:
                tracemalloc.stop()
            return result

        plain = traced("fit_plain", cb.fit_plain, inputs["cal"])
        reg = traced("fit_regularized", fit_regularized_d2, inputs["cal"])
        for name in METHODS:
            traced(name, run_method, name, inputs["r"], cell.sources, plain.model, reg.model, inputs["model"])
        traced("bounds", trial_bounds, cell, inputs)
        out[cell_id] = peaks
    return out


def _coupling_on(cell: Cell) -> bool:
    """True if the cell's condition has mutual coupling; without it the plain fit is nearly singular and slow (plan section 4.6)."""
    return bool(error_config(cell).coupling)


def estimate_full_run(results: dict, workers: int, fit_results: Optional[dict] = None) -> dict:
    """Estimated time of the full run (every cell and condition, 1000 trials) from this run's measured times.

    Cells: the mean time per trial by study and source count. Fits: the mean time per trial of both fits by
    study and by whether coupling is on. NaN for a group this run did not measure.

    Parameters
    ----------
    results : dict
        Cell results by ID (their 'timing').
    workers : int
        Worker processes, for the wall-time estimate.
    fit_results : dict, optional
        Fit-task results by key (their 'timing').
    """
    # Cells: seconds and trials per (study, number of sources).
    per_cell = {}
    for key, value in results.items():
        cell = CELLS_BY_ID[key]
        group = (cell.study, cell.sources)
        seconds, trials = per_cell.get(group, (0.0, 0))
        per_cell[group] = (seconds + value["timing"]["seconds"]["trial"], trials + value["timing"]["trials"])
    # Fits: seconds of both fits and trials per (study, coupling on).
    per_fit = {}
    for value in (fit_results or {}).values():
        cell = CONDITION_CELLS[value["condition"]]
        group = (cell.study, _coupling_on(cell))
        seconds, trials = per_fit.get(group, (0.0, 0))
        per_fit[group] = (seconds + sum(value["timing"]["seconds"].values()), trials + value["timing"]["trials"])
    cpu = 0.0
    # Every cell of the catalog at the mean time per trial of its group.
    for cell in catalog():
        seconds, trials = per_cell.get((cell.study, cell.sources), (math.nan, 1))
        cpu += TRIALS * seconds / trials
    # Every condition's fits once, at the mean time per trial of its group.
    for cell in CONDITION_CELLS.values():
        seconds, trials = per_fit.get((cell.study, _coupling_on(cell)), (math.nan, 1))
        cpu += TRIALS * seconds / trials
    basis = "cells: mean time per trial by study and source count; fits: by study and coupling on or off"
    return {"cpu_hours": cpu / 3600.0, "wall_hours": cpu / 3600.0 / workers, "workers": workers, "basis": basis}


def build_performance(results: dict, memory: dict, workers: int, argv, session_seconds: float, fit_results: Optional[dict] = None) -> dict:
    """performance.json: run times and memory. They are not repeatable, so they stay out of the other outputs.

    Parameters
    ----------
    results : dict
        Cell results by ID.
    memory : dict
        The memory pass.
    workers : int
        Worker processes of this invocation.
    argv : sequence of str or None
        This invocation's arguments.
    session_seconds : float
        Wall time of this invocation (s).
    fit_results : dict, optional
        Fit-task results by key.
    """
    cells = {}
    for key, value in results.items():
        t = value["timing"]["trials"]
        # Mean seconds per trial of every timed part (each method, the bounds, the whole trial).
        cells[key] = {part: s / t for part, s in value["timing"]["seconds"].items()}
    # Both fits' mean seconds per trial, per condition (all blocks of a condition together).
    sums = {}
    for value in (fit_results or {}).values():
        entry = sums.setdefault(value["condition"], {"trials": 0, "seconds": {part: 0.0 for part in FIT_TIMED_PARTS}})
        entry["trials"] += value["timing"]["trials"]
        for part, s in value["timing"]["seconds"].items():
            entry["seconds"][part] += s
    # Mean seconds per trial of each fit, per condition.
    fits = {condition: {part: s / e["trials"] for part, s in e["seconds"].items()} for condition, e in sums.items()}
    return {
        "benchmark_version": BENCHMARK_VERSION,
        "argv": None if argv is None else list(argv),
        "workers": workers,
        # The BLAS thread settings this process saw (workers always have 1).
        "blas_threads": {name: os.environ.get(name) for name in BLAS_THREAD_VARIABLES},
        "this_invocation_seconds": session_seconds,
        "seconds_per_trial": cells,
        "fit_seconds_per_trial": fits,
        "memory_peak_kib": memory,
        "estimate_full_run": estimate_full_run(results, workers, fit_results),
    }


def _write_text(path: Path, text: str) -> None:
    """Write UTF-8 text with LF line ends on every system."""
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        stream.write(text)


def write_outputs(folder: Path, manifest: dict, report: str, results: dict, performance: dict) -> None:
    """Write manifest.json, report.md, cells/<cell>.csv and performance.json into folder."""
    (folder / "cells").mkdir()
    _write_text(folder / "manifest.json", json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    _write_text(folder / "report.md", report)
    # One CSV per cell, named by its ID.
    for key, value in results.items():
        _write_text(folder / "cells" / f"{key}.csv", cell_csv_text(value))
    # Python's json writes NaN for an unknown estimate; json.loads reads it back.
    _write_text(folder / "performance.json", json.dumps(performance, indent=2, sort_keys=True) + "\n")


def verify_outputs(folder: Path, manifest: dict, report: str, results: dict) -> None:
    """Read every written file back and compare it with what was meant to be written; raise on any difference."""
    if json.loads((folder / "manifest.json").read_text(encoding="utf-8")) != manifest:
        raise RuntimeError("manifest.json does not read back as written")
    if (folder / "report.md").read_text(encoding="utf-8") != report:
        raise RuntimeError("report.md does not read back as written")
    # Exactly one CSV per cell, each with exactly its text.
    names = sorted(p.name for p in (folder / "cells").iterdir())
    if names != sorted(f"{key}.csv" for key in results):
        raise RuntimeError("the cells folder does not hold exactly one file per cell")
    for key, value in results.items():
        if (folder / "cells" / f"{key}.csv").read_text(encoding="utf-8") != cell_csv_text(value):
            raise RuntimeError(f"cells/{key}.csv does not read back as written")
    # performance.json must at least parse.
    json.loads((folder / "performance.json").read_text(encoding="utf-8"))


def summarize_cell(key: str, value) -> str:
    """The progress line's summary of a finished cell: the outliers of method 5b and of the oracle."""
    cell = CELLS_BY_ID[key]
    tab = cell_table(value)
    o5 = int(method_outliers(cell, tab, "ml_reg").sum())
    o6 = int(method_outliers(cell, tab, "oracle").sum())
    return f"outliers {o5} (5b) and {o6} (oracle) of {len(value['rows'])}"


def summarize_fits(key: str, value) -> str:
    """The progress line's summary of a finished fit task: both fits' convergence and the repeat check."""
    # Converged fits of each kind in the block, and the repeat flag in words.
    n = len(value["rows"])
    plain = sum(row["plain"]["converged"] for row in value["rows"])
    reg = sum(row["reg"]["converged"] for row in value["rows"])
    repeat = "repeatable" if value["repeatable"] else "NOT REPEATABLE"
    return f"converged {plain} (plain) and {reg} (regularized) of {n}, {repeat}"


# ---------------------------------------------------------------- run
def run_diagnostic(output_dir, settings: DiagnosticSettings, cells, patterns=(), workers: int = 1, resume: bool = False, measure=measure_cell, progress=print, argv=None, memory: bool = True) -> dict:
    """Fit every condition, measure every cell (continuing a checkpoint if asked), publish the checked outputs, drop the checkpoint.

    Parameters
    ----------
    output_dir : str or Path
        New run folder; it must not exist.
    settings : DiagnosticSettings
        Trials, seed, quick.
    cells : sequence of Cell
        The cells to measure.
    patterns : sequence of str
        The --cells patterns (recorded in the command).
    workers : int
        Worker processes (1: in this process).
    resume : bool
        Continue a stopped run from its checkpoint.
    measure : callable
        measure(cell_id, settings_dict, checkpoint) -> cell result; replaceable in tests (module level when
        workers > 1). The fit tasks always run first, with ``measure_fit_task``.
    progress : callable or None
        Receives the progress lines.
    argv : sequence of str, optional
        This invocation's arguments, for performance.json.
    memory : bool
        Run the memory pass.

    Returns
    -------
    {'checks': tuple of CheckResult, 'performance': dict}
    """
    output_dir = Path(output_dir)
    cells = tuple(cells)
    if not cells:
        raise ValueError("no cells to measure")
    # A finished run is never changed.
    if output_dir.exists():
        raise FileExistsError(f"output directory already exists (a finished run is never changed): {output_dir}")
    session_start = time.perf_counter()
    manifest = build_manifest(settings, cells, patterns)
    # The manifest is the fingerprint: a resumed run must have exactly the same one.
    checkpoint = Checkpoint.open(output_dir, manifest, resume)
    # The cells' keys, and every fit task of their conditions.
    keys = [cell.cell_id for cell in cells]
    fit_keys = list(fit_task_keys(cells, settings.trials))

    def validate(key, value):
        """A complete result (fit task or cell) of this run's trial count, or the reason why not."""
        return validate_task(key, value, settings.trials)

    # Step 1: both calibration fits of every trial, once per condition, in blocks; each block saved when done.
    fit_results = run_tasks(fit_keys, measure_fit_task, (asdict(settings),), checkpoint, workers=workers, progress=progress, summarize=summarize_fits, validate=validate, other_keys=keys)
    # Step 2: the cells, which read their condition's fits from the checkpoint; only the missing cells run.
    results = run_tasks(keys, measure, (asdict(settings), checkpoint), checkpoint, workers=workers, progress=progress, summarize=summarize_cell, validate=validate, other_keys=fit_keys)
    # Everything below is computed from the saved results only, so a resumed run gives the same files.
    tables = {key: cell_table(results[key]) for key in keys}
    checks = data_checks(cells, tables)
    report = render_report(manifest, cells, tables, checks)
    memory_result = memory_pass(settings.seed) if memory else {}
    performance = build_performance(results, memory_result, workers, argv, time.perf_counter() - session_start, fit_results)

    def write(folder):
        """Write every output into the partial folder."""
        write_outputs(folder, manifest, report, results, performance)

    def verify(folder):
        """Check every output in the partial folder."""
        verify_outputs(folder, manifest, report, results)

    # Outputs go to '<output>.partial', are checked, then renamed to the output folder in one step.
    publish(output_dir, write, verify, log=progress)
    # Only now, with the outputs complete and checked under their real name, is the checkpoint no longer needed.
    checkpoint.remove()
    return {"checks": checks, "performance": performance}


def main(argv=None, measure=measure_cell) -> int:
    """Command-line entry point.

    Returns 0 when the run finished and every data check passed, 1 when a data check failed, 2 when the
    run was refused (an existing output, an existing checkpoint without --resume, another fingerprint),
    and 130 when it was stopped with Ctrl+C.
    """
    parser = argparse.ArgumentParser(prog=f"python -m {TOOL}", description="Track D, stage D2: the classical DOA diagnostic (plan section 5).")
    parser.add_argument("--output", type=Path, required=True, help="new run folder, for example data/track_d/d2-v3 (must not exist)")
    parser.add_argument("--quick", action="store_true", help=f"smoke run: {len(quick_catalog())} cells, {QUICK_TRIALS} trials each; not for analysis")
    parser.add_argument("--trials", type=int, default=None, help=f"trials per cell (default {TRIALS}, or {QUICK_TRIALS} with --quick)")
    parser.add_argument("--seed", type=int, default=ROOT_SEED, help=f"root seed (default {ROOT_SEED})")
    parser.add_argument("--cells", default="", help="comma-separated cell-ID patterns, for example 's2_all_*', to run part of the catalog")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1), help="worker processes, one BLAS thread each (default: CPU count minus one)")
    parser.add_argument("--resume", action="store_true", help="continue a stopped run of the same command from '<output>.checkpoint'")
    args = parser.parse_args(argv)
    # Defaults that depend on --quick.
    trials = args.trials if args.trials is not None else (QUICK_TRIALS if args.quick else TRIALS)
    patterns = tuple(p.strip() for p in args.cells.split(",") if p.strip())
    if args.workers < 1:
        parser.error("--workers must be at least 1")
    try:
        settings = DiagnosticSettings(trials, args.seed, bool(args.quick))
        # Patterns choose from the whole catalog; without them --quick takes its 16 cells.
        base = quick_catalog() if (args.quick and not patterns) else catalog()
        cells = select_cells(base, patterns)
    except ValueError as error:
        # parser.error prints the usage and exits with code 2.
        parser.error(str(error))
    # The fit tasks run first; the banner counts both steps.
    n_fits = len(fit_task_keys(cells, trials))
    print(f"{n_fits} fit tasks, then {len(cells)} cells x {trials} trials, {args.workers} workers -> {args.output}", flush=True)
    try:
        result = run_diagnostic(
            args.output,
            settings,
            cells,
            patterns,
            workers=args.workers,
            resume=args.resume,
            measure=measure,
            progress=lambda line: print(line, flush=True),
            argv=sys.argv[1:] if argv is None else argv,
        )
    except (FileExistsError, FingerprintMismatch) as error:
        # Refusals: nothing was measured or changed.
        print(f"error: {error}", file=sys.stderr, flush=True)
        return 2
    except KeyboardInterrupt:
        # Finished tasks (fits and cells) are safe in the checkpoint.
        print(f"stopped. Finished tasks are kept in {checkpoint_dir(args.output)}; rerun the same command with --resume.", file=sys.stderr, flush=True)
        return 130
    passed = all(check.passed for check in result["checks"])
    full = result["performance"]["estimate_full_run"]
    print(f"Data checks: {'all passed' if passed else 'FAILED, see report.md'}", flush=True)
    print(f"Estimated full run: {full['cpu_hours']:.1f} CPU-hours, about {format_duration(full['wall_hours'] * 3600.0)} with {args.workers} workers", flush=True)
    print(f"Report: {Path(args.output) / 'report.md'}", flush=True)
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())

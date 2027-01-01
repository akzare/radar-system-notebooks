"""Stage D2 analysis tool: metrics, intervals and the gate from finished diagnostic runs (plan sections 5.7, 5.10, 6).

    python -m radar_sim.doa_analysis data/track_d/d2-v2
    python -m radar_sim.doa_analysis RUN_A RUN_B --output C:/scratch/d2-analysis

It measures nothing. It reads run folders written by ``python -m radar_sim.doa_diagnostic``
(``manifest.json``, ``cells/*.csv``, ``performance.json``), recomputes the data checks from the per-trial
results, and computes every metric with its 95 % interval, the threshold SNRs, the calibration summary,
the calibrated-span split, the run times and the gate. The report also states the benchmark's known limits
from the D2 audit (``KNOWN_LIMITS``). It writes ``analysis.md`` and ``analysis.json``
into the run folder (one run, no ``--output``) or into ``--output``, refuses to overwrite either file, and
changes nothing else.

Several runs are merged when they come from the same code, settings and environment and hold different
cells (for example Study 1 and Study 2 run separately). The gate is read only on a full run (every cell,
1,000 trials, the frozen seed, no --quick) whose data checks all pass.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np

from . import doa_diagnostic as dd
from . import doa_metrics as dm

# Version of this analysis, recorded in analysis.json (v2: reads d2-v2 runs, whose fits are timed per condition;
# v3: also reads d2-v3 runs, and states audit C1 as a known limit of d2-v2 runs only).
ANALYSIS_VERSION = "d2-analysis-v3"
# The benchmark versions this analysis reads. d2-v2 is the recorded main run, made before the audit C1 fix;
# d2-v3 differs from it only in that fix. Their settings, cells, columns and data checks are the same.
BENCHMARK_VERSIONS = ("d2-v2", dd.BENCHMARK_VERSION)
# The tool's module name, as in its command line.
TOOL = "radar_sim.doa_analysis"
# The two files this tool writes, and the only ones.
OUTPUT_FILES = ("analysis.md", "analysis.json")
# The gate of plan section 6 (Amendment 1 C): condition, method and limits, frozen before any run.
GATE_CONDITION = "s2_all_x1.0"
GATE_METHOD = "ml_reg"
GATE_RMSE_RATIO = 1.5
GATE_RMSE_LOWER = 1.2
GATE_RATE_DIFFERENCE = 0.05
# The six gate cells: all error types at scale 1, SNR 0, 10 and 20 dB, one or two sources.
GATE_CELLS = tuple(cell.cell_id for cell in dd.catalog() if cell.condition == GATE_CONDITION)
# The method every ratio to the oracle refers to.
ORACLE = "oracle"
# Percentiles of the fits' condition numbers and errors (plan section 5.10).
FIT_PERCENTILES = (5, 50, 95)
# Manifest entries that must be equal in runs that are merged.
SHARED_KEYS = ("tool", "benchmark_version", "settings", "scene", "streams", "methods", "columns", "calibration", "bounds", "metrics", "data_check_limits", "source_digest", "versions")
# Known limits of each benchmark version found by the D2 audit (docs/TRACK_D_D2_AUDIT.md), stated in
# analysis.md. Text only: no metric, setting or limit depends on them.
KNOWN_LIMITS = {
    "d2-v2": (
        "Audit C1, methods 1, 2, 4a and 4b: this d2-v2 run was made before the C1 fix. Its spectrum search "
        "refines each coarse peak once, to the largest spectrum value within +/-0.5 deg of it. When that window "
        "reaches the slope of a higher neighbouring peak, the estimate is the window's edge instead of a peak, "
        "moved by up to 0.5 deg toward the other source. The audited quick run had this in 1 of its 260 "
        "Bartlett estimates and in none of its 780 MUSIC estimates. The maximum-likelihood methods 3, 5a, 5b "
        "and 6 do not use this search, so the gate is not affected. Benchmark d2-v3 has the fix.",
    ),
    "d2-v3": (),
}


# ---------------------------------------------------------------- reading runs
@dataclass(frozen=True)
class Run:
    """One finished run folder of the diagnostic, as read from disk.

    Parameters
    ----------
    folder : Path
        The run folder.
    manifest : dict
        Its manifest.json.
    cells : tuple of Cell
        Its cells, in manifest order.
    tables : dict
        Per-trial table of every cell (``doa_diagnostic.cell_table``), by cell ID.
    performance : dict or None
        Its performance.json, if present.
    """

    folder: Path
    manifest: dict
    cells: tuple
    tables: dict
    performance: Optional[dict]


def load_run(folder) -> Run:
    """Read one run folder and check that it is a complete run of this benchmark.

    Each cell file must have the frozen columns and hold trials 0 to T - 1 in order, one per row.

    Parameters
    ----------
    folder : str or Path
        A folder written by ``python -m radar_sim.doa_diagnostic``.
    """
    folder = Path(folder)
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    # Only runs of this tool and of a benchmark version these rules fit can be analysed.
    if manifest.get("tool") != dd.TOOL or manifest.get("benchmark_version") not in BENCHMARK_VERSIONS:
        raise ValueError(f"{folder} is not a run of {dd.TOOL} with benchmark {' or '.join(BENCHMARK_VERSIONS)}")
    trials = manifest["settings"]["trials"]
    cells = []
    tables = {}
    for entry in manifest["cells"]:
        # Every cell must be a catalog cell with exactly the catalog's factors.
        cell = dd.CELLS_BY_ID.get(entry.get("cell_id"))
        if cell is None or cell.as_dict() != entry:
            raise ValueError(f"{folder}: the manifest lists a cell that is not in the catalog: {entry.get('cell_id')}")
        value = dd.read_cell_csv(folder / "cells" / f"{cell.cell_id}.csv")
        # The per-trial file must have the frozen columns and one row per trial.
        if value["columns"] != list(dd.COLUMNS) or len(value["rows"]) != trials:
            raise ValueError(f"{folder}: cells/{cell.cell_id}.csv does not have the expected columns and {trials} rows")
        # Row t must hold trial t (audit C4): the paired bootstrap matches the trials of all cells and
        # methods by their row, so a reordered, repeated or renumbered trial would break the pairing.
        trial_index = value["columns"].index("trial")
        trial_column = [row[trial_index] for row in value["rows"]]
        # The CSV reader returns floats, so the expected trial numbers are floats too.
        if trial_column != [float(t) for t in range(trials)]:
            raise ValueError(f"{folder}: cells/{cell.cell_id}.csv does not hold trials 0 to {trials - 1} in order")
        cells.append(cell)
        tables[cell.cell_id] = dd.cell_table(value)
    # Run times are optional: they are not part of the repeatable outputs.
    perf_path = folder / "performance.json"
    performance = json.loads(perf_path.read_text(encoding="utf-8")) if perf_path.exists() else None
    return Run(folder, manifest, tuple(cells), tables, performance)


def merge_runs(runs) -> tuple:
    """(shared manifest entries, cells in catalog order, tables) of runs with the same settings and code.

    Parameters
    ----------
    runs : sequence of Run
        At least one run; their cells must not overlap.
    """
    runs = list(runs)
    if not runs:
        raise ValueError("no run to analyse")
    first = runs[0]
    for run in runs[1:]:
        # Same settings, code and environment, or the runs are not one experiment.
        for key in SHARED_KEYS:
            if run.manifest.get(key) != first.manifest.get(key):
                raise ValueError(f"{run.folder} and {first.folder} differ in '{key}'; they cannot be merged")
    tables = {}
    for run in runs:
        for cell in run.cells:
            # A cell measured twice would be counted twice.
            if cell.cell_id in tables:
                raise ValueError(f"cell {cell.cell_id} appears in more than one run")
            tables[cell.cell_id] = run.tables[cell.cell_id]
    # Catalog order, whatever the order of the runs.
    cells = tuple(cell for cell in dd.catalog() if cell.cell_id in tables)
    shared = {key: first.manifest.get(key) for key in SHARED_KEYS}
    return shared, cells, tables


def not_full_reasons(settings: dict, cells) -> list:
    """Why a run is not the full run the gate needs (an empty list for a full run).

    Parameters
    ----------
    settings : dict
        The runs' settings (trials, seed, quick).
    cells : sequence of Cell
        The cells present.
    """
    reasons = []
    if settings["quick"]:
        reasons.append("it is a --quick run")
    if settings["trials"] != dd.TRIALS:
        reasons.append(f"it has {settings['trials']} trials per cell, not {dd.TRIALS}")
    if settings["seed"] != dd.ROOT_SEED:
        reasons.append(f"it uses seed {settings['seed']}, not the frozen {dd.ROOT_SEED}")
    # Every cell of the catalog must be present.
    missing = len(dd.catalog()) - len(cells)
    if missing:
        reasons.append(f"{missing} of the {len(dd.catalog())} cells are missing")
    return reasons


# ---------------------------------------------------------------- metrics
def _interval(values) -> list:
    """The 95 % percentile interval of bootstrap values, as a JSON-ready [low, high]."""
    low, high = dm.percentile_interval(values)
    return [low, high]


def _bounds(cell, tab: dict) -> np.ndarray:
    """The calibration-limited bound of each source (deg^2), shape (T, k), in the order of the sorted true angles."""
    return np.column_stack([tab[f"clb_{j}"] for j in range(cell.sources)])


def _crb(cell, tab: dict) -> np.ndarray:
    """The Cramer-Rao bound for the true array of each source (deg^2), shape (T, k)."""
    return np.column_stack([tab[f"crb_{j}"] for j in range(cell.sources)])


def cell_metrics(cell, tab: dict, counts) -> dict:
    """Every metric of plan section 5.10 for every method of one cell, with 95 % intervals.

    Parameters
    ----------
    cell : Cell
        The cell.
    tab : dict
        Its per-trial table.
    counts : array (resamples, T)
        Bootstrap counts, the same for every cell and method (paired comparisons).
    """
    n = tab["trial"].size
    bounds = _bounds(cell, tab)
    crb = _crb(cell, tab)
    # The oracle's errors, outliers and RMSE, the reference of two ratios.
    oracle_errors = dd.method_errors(cell, tab, ORACLE)
    oracle_flags = dd.method_outliers(cell, tab, ORACLE)
    oracle_rmse = dm.rmse(oracle_errors, ~oracle_flags)
    oracle_rmse_boot = dm.bootstrap_rmse(oracle_errors, ~oracle_flags, counts)
    out = {}
    for method in dd.METHODS:
        errors = dd.method_errors(cell, tab, method)
        flags = dd.method_outliers(cell, tab, method)
        # RMSE, bias and the ratios use the non-outlier trials only.
        keep = ~flags
        outliers = int(flags.sum())
        rmse = dm.rmse(errors, keep)
        rmse_boot = dm.bootstrap_rmse(errors, keep, counts)
        # Ratio to the oracle: each RMSE over its own non-outlier trials, on the same resampled trials.
        with np.errstate(divide="ignore", invalid="ignore"):
            oracle_ratio = rmse / oracle_rmse if oracle_rmse > 0 else math.nan
            oracle_ratio_boot = rmse_boot / oracle_rmse_boot
        out[method] = {
            "outliers": outliers,
            "trials": int(n),
            "outlier_rate": outliers / n,
            "outlier_rate_ci": list(dm.wilson_interval(outliers, n)),
            "rate_minus_oracle": (outliers - int(oracle_flags.sum())) / n,
            "rate_minus_oracle_ci": _interval(dm.bootstrap_rate_difference(flags, oracle_flags, counts)),
            "kept": int(keep.sum()),
            "rmse_deg": rmse,
            "rmse_ci": _interval(rmse_boot),
            "bound_ratio": dm.bound_ratio(errors, bounds, keep),
            "bound_ratio_ci": _interval(dm.bootstrap_bound_ratio(errors, bounds, keep, counts)),
            "oracle_ratio": oracle_ratio,
            "oracle_ratio_ci": _interval(oracle_ratio_boot),
            "bias_deg": dm.bias(errors, keep),
            "bias_ci": _interval(dm.bootstrap_bias(errors, keep, counts)),
            # Also the ratio to the known-array bound, for the sanity comparison of plan section 5.8.
            "crb_ratio": dm.bound_ratio(errors, crb, keep),
        }
    return out


def threshold_curves(cells, tables: dict, counts) -> list:
    """Threshold SNR with its bootstrap interval for every Study 1 curve (width, sources, snapshots) and method.

    A curve needs all 21 SNRs of the grid; incomplete curves are left out.

    Parameters
    ----------
    cells : sequence of Cell
        The cells present.
    tables : dict
        Per-trial tables by cell ID.
    counts : array (resamples, T)
        Bootstrap counts: the same resampled trials at every SNR and for every method.
    """
    snrs = np.array(dd.STUDY1_SNRS)
    present = {cell.cell_id: cell for cell in cells}
    out = []
    for width in dd.STUDY1_WIDTHS:
        for k, separation in dd.STUDY1_SOURCES:
            for snapshots in dd.STUDY1_SNAPSHOTS:
                # The curve's cells, one per SNR, in ascending SNR.
                curve = [dd.Cell(1, "none", 0.0, snr, snapshots, k, separation, width) for snr in dd.STUDY1_SNRS]
                if not all(c.cell_id in present for c in curve):
                    continue
                for method in dd.METHODS:
                    # Outlier flags, shape (S, T): trial t is the same scene at every SNR (common random numbers).
                    flags = np.array([dd.method_outliers(c, tables[c.cell_id], method) for c in curve])
                    value, label = dm.threshold_snr(snrs, flags.mean(axis=1))
                    boot = dm.bootstrap_threshold(snrs, flags, counts)
                    out.append(
                        {
                            "width_deg": width,
                            "sources": curve[0].label,
                            "snapshots": snapshots,
                            "method": method,
                            "threshold_db": value,
                            "label": label,
                            "interval_db": _interval(boot),
                            "rates": [float(r) for r in flags.mean(axis=1)],
                        }
                    )
    return out


def _percentiles(values) -> list:
    """The 5th, 50th and 95th percentiles (nearest rank, which also handles infinite values)."""
    return [float(np.percentile(np.asarray(values, dtype=float), q, method="nearest")) for q in FIT_PERCENTILES]


def calibration_summary(cells, tables: dict) -> dict:
    """Per calibration condition: each fit's convergence rate (Wilson interval) and condition-number and error percentiles.

    The fits are equal in every cell of a condition (a data check), so the condition's first cell is used.

    Parameters
    ----------
    cells : sequence of Cell
        The cells present, in catalog order.
    tables : dict
        Per-trial tables by cell ID.
    """
    out = {}
    for cell in cells:
        if cell.condition in out:
            continue
        tab = tables[cell.cell_id]
        n = int(tab["trial"].size)
        entry = {"cell": cell.cell_id, "trials": n}
        for fit in ("plain", "reg"):
            converged = int(tab[f"{fit}_converged"].sum())
            entry[fit] = {
                "converged": converged,
                "converged_rate": converged / n,
                "converged_ci": list(dm.wilson_interval(converged, n)),
                "condition_percentiles": _percentiles(tab[f"{fit}_condition"]),
                "error_percentiles": _percentiles(tab[f"{fit}_error"]),
            }
        out[cell.condition] = entry
    return out


def span_summary(cells, tables: dict, counts) -> dict:
    """For every cell with the wide center angle: the share inside +/-40 deg, and method 5b inside and outside.

    Outside the gate (plan section 8 item 5).

    Parameters
    ----------
    cells : sequence of Cell
        The cells present.
    tables : dict
        Per-trial tables by cell ID.
    counts : array (resamples, T)
        Bootstrap counts.
    """
    out = {}
    for cell in cells:
        # With the narrow center angle every source lies inside the span.
        if cell.width_deg != 60.0:
            continue
        tab = tables[cell.cell_id]
        inside = tab["inside_span"] == 1
        errors = dd.method_errors(cell, tab, GATE_METHOD)
        flags = dd.method_outliers(cell, tab, GATE_METHOD)
        entry = {"share_inside": float(np.mean(inside))}
        for part, mask in (("inside", inside), ("outside", ~inside)):
            n = int(mask.sum())
            o = int((flags & mask).sum())
            entry[part] = {
                "trials": n,
                "outlier_rate": o / n if n else math.nan,
                "outlier_rate_ci": list(dm.wilson_interval(o, n)),
                # RMSE over the non-outlier trials of this part; the bootstrap resamples all trials.
                "rmse_deg": dm.rmse(errors, ~flags & mask),
                "rmse_ci": _interval(dm.bootstrap_rmse(errors, ~flags & mask, counts)),
            }
        out[cell.cell_id] = entry
    return out


def gate_result(metrics: dict, readable: bool, reasons: list) -> dict:
    """The gate of plan section 6 on the six gate cells, cell by cell, point estimates and intervals.

    Parameters
    ----------
    metrics : dict
        Per-cell metrics by cell ID (``cell_metrics``).
    readable : bool
        True only for a full run whose data checks all pass.
    reasons : list of str
        Why the gate is not read, if it is not.
    """
    rows = []
    for cell_id in GATE_CELLS:
        if cell_id not in metrics:
            continue
        m = metrics[cell_id][GATE_METHOD]
        ratio, ratio_low = m["bound_ratio"], m["bound_ratio_ci"][0]
        diff, diff_low = m["rate_minus_oracle"], m["rate_minus_oracle_ci"][0]
        # RMSE rule: ratio at least 1.5 and its lower 95 % limit above 1.2 (NaN fails both).
        rmse_room = bool(ratio >= GATE_RMSE_RATIO and ratio_low > GATE_RMSE_LOWER)
        # Outlier rule: at least 5 points above the oracle, and the interval of the difference above zero.
        outlier_room = bool(diff >= GATE_RATE_DIFFERENCE and diff_low > 0.0)
        rows.append(
            {
                "cell": cell_id,
                "bound_ratio": ratio,
                "bound_ratio_ci": m["bound_ratio_ci"],
                "rmse_room": rmse_room,
                "rate_minus_oracle": diff,
                "rate_minus_oracle_ci": m["rate_minus_oracle_ci"],
                "outlier_room": outlier_room,
                "room": rmse_room or outlier_room,
            }
        )
    # The decision exists only for a readable run.
    passed = any(row["room"] for row in rows) if readable else None
    return {"readable": readable, "reasons": list(reasons), "passed": passed, "cells": rows}


def sanity_rows(metrics: dict, thresholds: list) -> list:
    """The measured values next to the rough probes of plan section 5.8 (for sanity only; nothing is tuned to them).

    Parameters
    ----------
    metrics : dict
        Per-cell metrics by cell ID.
    thresholds : list
        Threshold entries (``threshold_curves``).
    """
    rows = []
    # Brief: two sources 6.4 deg apart, 20 snapshots, near broadside (Study 1 main result).
    for method, probe in (("music", "about +10 dB"), ("ml", "about -2 dB")):
        for entry in thresholds:
            if entry["width_deg"] == 2.0 and entry["sources"] == "two06.4" and entry["snapshots"] == 20 and entry["method"] == method:
                rows.append({"setting": f"Study 1 threshold, {dd.METHOD_LABELS[method]}, two sources 6.4 deg apart, 20 snapshots, width 2 deg", "probe": probe, "measured": entry["label"]})
    # Brief: uncalibrated MUSIC with array errors at 10 dB, against the Cramer-Rao bound.
    for cell_id in ("s2_all_x1.0_one_snr+10", "s2_all_x1.0_two12.8_snr+10"):
        if cell_id in metrics:
            m = metrics[cell_id]["music"]
            rows.append({"setting": f"{cell_id}, 2 MUSIC, RMSE over the bound", "probe": "about 5.6 times the bound", "measured": f"{_fmt(m['crb_ratio'], 2)} times the Cramer-Rao bound, {_fmt(m['bound_ratio'], 2)} times the calibration-limited bound"})
    # Amendment 1 E: method 5b at 20 dB, one and two sources.
    for cell_id, probe in (("s2_all_x1.0_one_snr+20", "1.75 times the oracle, 1.16 times the bound"), ("s2_all_x1.0_two12.8_snr+20", "1.70 times the oracle, 1.27 times the bound")):
        if cell_id in metrics:
            m = metrics[cell_id][GATE_METHOD]
            rows.append({"setting": f"{cell_id}, 5b ML reg.", "probe": probe, "measured": f"{_fmt(m['oracle_ratio'], 2)} times the oracle, {_fmt(m['bound_ratio'], 2)} times the bound"})
    # Amendment 1 E: the plain fit with gain, phase or position errors only (scale 1).
    rates = []
    for errors in ("gain", "phase", "position"):
        for cell_id, cell_m in metrics.items():
            if cell_id.startswith(f"s2_{errors}_x1.0_"):
                rates.append(cell_m["ml_plain"]["outlier_rate"])
    if rates:
        rows.append({"setting": "5a ML plain, gain, phase or position errors only, scale 1 (every SNR and source set)", "probe": "6 % to 16 % outliers", "measured": f"{100 * min(rates):.1f} % to {100 * max(rates):.1f} %"})
    return rows


def performance_summary(runs) -> list:
    """Run times and memory of every run: mean seconds per trial of each timed part per study, and the memory peaks.

    Parameters
    ----------
    runs : sequence of Run
        The runs (those without performance.json are listed without numbers).
    """
    out = []
    for run in runs:
        perf = run.performance
        entry = {"folder": str(run.folder), "available": perf is not None}
        if perf is not None:
            by_study = {}
            for cell_id, parts in perf["seconds_per_trial"].items():
                study = f"study{dd.CELLS_BY_ID[cell_id].study}"
                # Mean over the cells of each study of the per-trial means.
                for part, seconds in parts.items():
                    by_study.setdefault(study, {}).setdefault(part, []).append(seconds)
            entry["seconds_per_trial"] = {s: {p: float(np.mean(v)) for p, v in parts.items()} for s, parts in by_study.items()}
            # The fits run once per condition (fit tasks), so their times are kept per condition.
            entry["fit_seconds_per_trial"] = perf.get("fit_seconds_per_trial", {})
            entry["workers"] = perf["workers"]
            entry["memory_peak_kib"] = perf["memory_peak_kib"]
            entry["estimate_full_run"] = perf["estimate_full_run"]
        out.append(entry)
    return out


def analyze(folders) -> dict:
    """The whole analysis of one or more run folders, JSON-ready (the content of analysis.json).

    Parameters
    ----------
    folders : sequence of str or Path
        Run folders of ``python -m radar_sim.doa_diagnostic``.
    """
    runs = [load_run(folder) for folder in folders]
    shared, cells, tables = merge_runs(runs)
    settings = shared["settings"]
    # The data checks are recomputed from the per-trial results, not copied from report.md.
    checks = dd.data_checks(cells, tables)
    reasons = not_full_reasons(settings, cells)
    if not all(check.passed for check in checks):
        reasons.append("a data check failed")
    # One set of resampled trials for every cell, method and SNR (paired comparisons).
    counts = dm.bootstrap_counts(settings["trials"])
    metrics = {cell.cell_id: cell_metrics(cell, tables[cell.cell_id], counts) for cell in cells}
    thresholds = threshold_curves(cells, tables, counts)
    return {
        "tool": TOOL,
        "analysis_version": ANALYSIS_VERSION,
        "benchmark_version": shared["benchmark_version"],
        "runs": [{"folder": str(r.folder), "command": r.manifest["command"], "git_commit": r.manifest["git_commit"]} for r in runs],
        "source_digest": shared["source_digest"],
        "settings": settings,
        "full_run": not not_full_reasons(settings, cells),
        "data_checks": [{"name": c.name, "limit": c.limit, "passed": c.passed, "failures": [list(f) for f in c.failures]} for c in checks],
        "cells": {cell.cell_id: {"factors": cell.as_dict(), "methods": metrics[cell.cell_id]} for cell in cells},
        "thresholds": thresholds,
        "calibration": calibration_summary(cells, tables),
        "span": span_summary(cells, tables, counts),
        "gate": gate_result(metrics, not reasons, reasons),
        "sanity": sanity_rows(metrics, thresholds),
        "performance": performance_summary(runs),
    }


# ---------------------------------------------------------------- report
def _fmt(x, digits: int = 3) -> str:
    """A number with the given decimals, 'n/a' for NaN and 'inf' for infinity."""
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "n/a"
    if isinstance(x, float) and math.isinf(x):
        return "inf"
    return f"{x:.{digits}f}"


def _fmt_ci(ci, digits: int = 3) -> str:
    """An interval as '[low, high]'."""
    return f"[{_fmt(ci[0], digits)}, {_fmt(ci[1], digits)}]"


def _fmt_threshold(value: float) -> str:
    """A threshold SNR: 'above +20' for infinity, '<= -20' for the lowest grid point, else the value in dB."""
    if math.isinf(value):
        return f"above {dd.STUDY1_SNRS[-1]:+g}"
    if value == dd.STUDY1_SNRS[0]:
        return f"<= {dd.STUDY1_SNRS[0]:+g}"
    return f"{value:+g}"


def _section_checks(analysis: dict) -> list:
    """Markdown lines: the recomputed data checks."""
    lines = ["## Data checks (recomputed from the per-trial results)", "", "| Check | Limit | Result |", "|---|---|---|"]
    for check in analysis["data_checks"]:
        result = "pass" if check["passed"] else f"**FAIL** in {len(check['failures'])} cells"
        # The limit's pipe characters escaped, so the table keeps its three columns.
        lines.append(f"| {check['name']} | {dd.table_cell(check['limit'])} | {result} |")
    return lines + [""]


def _section_gate(analysis: dict) -> list:
    """Markdown lines: the gate, or why it is not read."""
    gate = analysis["gate"]
    lines = ["## Gate (plan section 6)", ""]
    if not gate["readable"]:
        # Not read: no numbers, so nothing is read from a run that cannot decide.
        lines.append("**Not read**, because " + "; ".join(gate["reasons"]) + ".")
        return lines + [""]
    lines.append(f"Method 5b in the six cells with all errors at scale 1. Room for ML in a cell: RMSE ratio >= {GATE_RMSE_RATIO} with lower limit > {GATE_RMSE_LOWER}, or outlier rate >= {GATE_RATE_DIFFERENCE:.2f} above the oracle with the interval of the difference above 0.")
    lines += ["", "| Cell | RMSE / bound [95 %] | RMSE rule | Outlier rate - oracle [95 %] | Outlier rule | Room |", "|---|---|---|---|---|---|"]
    for row in gate["cells"]:
        lines.append(
            f"| {row['cell']} | {_fmt(row['bound_ratio'], 2)} {_fmt_ci(row['bound_ratio_ci'], 2)} | {'met' if row['rmse_room'] else 'not met'} "
            f"| {_fmt(row['rate_minus_oracle'])} {_fmt_ci(row['rate_minus_oracle_ci'])} | {'met' if row['outlier_room'] else 'not met'} | {'yes' if row['room'] else 'no'} |"
        )
    lines += ["", f"**Gate {'PASSES' if gate['passed'] else 'FAILS'}.**", ""]
    return lines


def _section_known_limits(analysis: dict) -> list:
    """Markdown lines: the known limits of the analysed benchmark version from the D2 audit, one bullet each."""
    lines = ["## Known limits (docs/TRACK_D_D2_AUDIT.md)", ""]
    # The limits belong to the benchmark version's code, not to one run, so the version picks the text.
    limits = KNOWN_LIMITS[analysis["benchmark_version"]]
    lines += [f"- {text}" for text in limits] if limits else ["None known for this benchmark version."]
    return lines + [""]


def _section_thresholds(analysis: dict) -> list:
    """Markdown lines: the Study 1 threshold SNRs, one row per curve, one column per method."""
    if not analysis["thresholds"]:
        return []
    lines = ["## Study 1: threshold SNR (dB) [95 % bootstrap interval]", ""]
    lines.append("| Width | Sources | Snapshots | " + " | ".join(dd.METHOD_LABELS[m] for m in dd.METHODS) + " |")
    lines.append("|---|---|---|" + "---|" * len(dd.METHODS))
    # Group the entries by curve; they come in method order within a curve.
    curves = {}
    for entry in analysis["thresholds"]:
        curves.setdefault((entry["width_deg"], entry["sources"], entry["snapshots"]), {})[entry["method"]] = entry
    for (width, sources, snapshots), by_method in curves.items():
        texts = []
        for m in dd.METHODS:
            e = by_method[m]
            texts.append(f"{_fmt_threshold(e['threshold_db'])} [{_fmt_threshold(e['interval_db'][0])}, {_fmt_threshold(e['interval_db'][1])}]")
        lines.append(f"| +/-{width:g} deg | {sources} | {snapshots} | " + " | ".join(texts) + " |")
    return lines + [""]


def _section_study2(analysis: dict) -> list:
    """Markdown lines: Study 2 tables of outlier rate, RMSE over the bound and RMSE over the oracle's."""
    cells = [(cid, c) for cid, c in analysis["cells"].items() if c["factors"]["study"] == 2]
    if not cells:
        return []
    lines = []
    tables = (
        ("outlier rate [95 % Wilson]", "outlier_rate", "outlier_rate_ci", 3),
        ("RMSE over the calibration-limited bound [95 %]", "bound_ratio", "bound_ratio_ci", 2),
        ("RMSE over the oracle's RMSE [95 %]", "oracle_ratio", "oracle_ratio_ci", 2),
    )
    for title, key, ci_key, digits in tables:
        lines += [f"## Study 2: {title}", ""]
        lines.append("| Cell | " + " | ".join(dd.METHOD_LABELS[m] for m in dd.METHODS) + " |")
        lines.append("|---|" + "---|" * len(dd.METHODS))
        for cell_id, c in cells:
            texts = [f"{_fmt(c['methods'][m][key], digits)} {_fmt_ci(c['methods'][m][ci_key], digits)}" for m in dd.METHODS]
            lines.append(f"| {cell_id} | " + " | ".join(texts) + " |")
        lines.append("")
    return lines


def _section_calibration(analysis: dict) -> list:
    """Markdown lines: convergence and conditioning of both fits per condition."""
    lines = ["## Calibration fits per condition", ""]
    lines.append("| Condition | Plain converged [95 %] | Plain condition number p5 / p50 / p95 | Reg. converged [95 %] | Reg. condition number p5 / p50 / p95 |")
    lines.append("|---|---|---|---|---|")
    for condition, entry in analysis["calibration"].items():
        texts = []
        for fit in ("plain", "reg"):
            f = entry[fit]
            texts.append(f"{f['converged']} of {entry['trials']} {_fmt_ci(f['converged_ci'])}")
            texts.append(" / ".join(f"{v:.3g}" for v in f["condition_percentiles"]))
        lines.append(f"| {condition} | " + " | ".join(texts) + " |")
    return lines + [""]


def _section_span(analysis: dict) -> list:
    """Markdown lines: the calibrated-span split of method 5b, Study 2 cells (all cells are in analysis.json)."""
    rows = [(cid, e) for cid, e in analysis["span"].items() if cid.startswith("s2_")]
    if not rows:
        return []
    lines = ["## Calibrated span (method 5b, outside the gate)", "", "| Cell | Share inside +/-40 deg | Outlier rate inside | Outlier rate outside | RMSE inside (deg) | RMSE outside (deg) |", "|---|---|---|---|---|---|"]
    for cell_id, e in rows:
        lines.append(
            f"| {cell_id} | {_fmt(e['share_inside'])} | {_fmt(e['inside']['outlier_rate'])} {_fmt_ci(e['inside']['outlier_rate_ci'])} "
            f"| {_fmt(e['outside']['outlier_rate'])} {_fmt_ci(e['outside']['outlier_rate_ci'])} | {_fmt(e['inside']['rmse_deg'])} | {_fmt(e['outside']['rmse_deg'])} |"
        )
    return lines + [""]


def _section_sanity(analysis: dict) -> list:
    """Markdown lines: the sanity comparison of plan section 5.8."""
    if not analysis["sanity"]:
        return []
    lines = ["## Sanity values (plan section 5.8; for sanity only, nothing is tuned to them)", "", "| Setting | Probe | Measured |", "|---|---|---|"]
    for row in analysis["sanity"]:
        lines.append(f"| {row['setting']} | {row['probe']} | {row['measured']} |")
    return lines + [""]


def _section_performance(analysis: dict) -> list:
    """Markdown lines: mean seconds per trial of each method, fit and bound, and the memory peaks (not repeatable)."""
    lines = ["## Run time and memory (not repeatable)", ""]
    for entry in analysis["performance"]:
        if not entry["available"]:
            lines += [f"{entry['folder']}: no performance.json.", ""]
            continue
        lines += [f"{entry['folder']}: {entry['workers']} workers in the last invocation; estimated full run {_fmt(entry['estimate_full_run']['cpu_hours'], 1)} CPU-hours.", ""]
        parts = list(dd.TIMED_PARTS)
        lines.append("| Study | " + " | ".join(parts) + " |")
        lines.append("|---|" + "---|" * len(parts))
        for study, by_part in entry["seconds_per_trial"].items():
            # Milliseconds per trial read more easily.
            lines.append(f"| {study} | " + " | ".join(_fmt(1000.0 * by_part.get(p, math.nan), 1) for p in parts) + " |")
        lines += ["", "Milliseconds per trial of a cell. The fits, once per condition:", ""]
        # One row per condition: both fits' milliseconds per trial.
        fit_parts = list(dd.FIT_TIMED_PARTS)
        lines.append("| Condition | " + " | ".join(fit_parts) + " |")
        lines.append("|---|" + "---|" * len(fit_parts))
        for condition, by_part in entry["fit_seconds_per_trial"].items():
            lines.append(f"| {condition} | " + " | ".join(_fmt(1000.0 * by_part.get(p, math.nan), 1) for p in fit_parts) + " |")
        lines += ["", "Milliseconds per trial. Peak memory (KiB) of the memory pass:", ""]
        for cell_id, peaks in entry["memory_peak_kib"].items():
            lines.append(f"- {cell_id}: " + ", ".join(f"{p} {v:.0f}" for p, v in peaks.items()))
        lines.append("")
    return lines


def render_markdown(analysis: dict) -> str:
    """analysis.md: the gate first, then the data checks, the known limits, the studies, calibration, span,
    sanity and run times."""
    settings = analysis["settings"]
    lines = [f"# D2 analysis ({analysis['benchmark_version']}, {analysis['analysis_version']})", ""]
    lines.append(f"Runs: {', '.join(r['folder'] for r in analysis['runs'])}. {len(analysis['cells'])} cells, {settings['trials']} trials per cell, seed {settings['seed']}.")
    if settings["quick"]:
        lines.append("**Quick run: a smoke test, not for analysis.**")
    lines.append("")
    lines += _section_gate(analysis)
    lines += _section_checks(analysis)
    # Before the studies' tables, which include the methods a known limit concerns.
    lines += _section_known_limits(analysis)
    lines += _section_thresholds(analysis)
    lines += _section_study2(analysis)
    lines += _section_calibration(analysis)
    lines += _section_span(analysis)
    lines += _section_sanity(analysis)
    lines += _section_performance(analysis)
    lines.append("Study 1 per-cell metrics, every interval and the Study 1 calibrated-span split are in analysis.json.")
    return "\n".join(lines) + "\n"


def write_analysis(analysis: dict, folder) -> None:
    """Write analysis.md and analysis.json into folder; refuse if either exists. Nothing else is written.

    Parameters
    ----------
    analysis : dict
        The result of ``analyze``.
    folder : str or Path
        Target folder (created if missing).
    """
    folder = Path(folder)
    # Both files are checked before either is written, so a refusal changes nothing.
    for name in OUTPUT_FILES:
        if (folder / name).exists():
            raise FileExistsError(f"{folder / name} exists; recorded results are never overwritten (use --output)")
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "analysis.json").open("w", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps(analysis, indent=2, sort_keys=True) + "\n")
    with (folder / "analysis.md").open("w", encoding="utf-8", newline="\n") as stream:
        stream.write(render_markdown(analysis))


def main(argv=None) -> int:
    """Command-line entry point: 0 on success, 2 when the inputs or the target are refused."""
    parser = argparse.ArgumentParser(prog=f"python -m {TOOL}", description="Track D, stage D2: analysis of diagnostic runs (plan sections 5.7 and 6).")
    parser.add_argument("runs", nargs="+", type=Path, help="run folders of python -m radar_sim.doa_diagnostic")
    parser.add_argument("--output", type=Path, default=None, help="folder for analysis.md and analysis.json (default: the run folder; required for several runs)")
    args = parser.parse_args(argv)
    # Several runs have no single folder of their own.
    if args.output is None and len(args.runs) > 1:
        parser.error("--output is required when several runs are analysed")
    target = args.output if args.output is not None else args.runs[0]
    # Refuse before the (long) analysis if a file would be overwritten.
    for name in OUTPUT_FILES:
        if (target / name).exists():
            print(f"error: {target / name} exists; recorded results are never overwritten (use --output)", file=sys.stderr)
            return 2
    try:
        analysis = analyze(args.runs)
        write_analysis(analysis, target)
    except (OSError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    gate = analysis["gate"]
    verdict = "not read" if not gate["readable"] else ("PASSES" if gate["passed"] else "FAILS")
    print(f"Gate: {verdict}. Wrote {target / 'analysis.md'} and {target / 'analysis.json'}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

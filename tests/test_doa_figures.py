"""Tests of scripts/doa_figures.py on a synthetic analysis.json: which cells feed each line, and the files written.

The values are made up with a known pattern, so the tests can check that every figure reads the right cells
(Study 2 scale 0 from the perfect-array cells, the others from 'all' errors), writes valid PNG files, draws
only the figures that have data, and never overwrites a figure.
"""

import importlib.util
import json
import math
from pathlib import Path

import pytest

from radar_sim import doa_diagnostic as dd

# Load the script as a module (scripts/ is not a package).
_SPEC = importlib.util.spec_from_file_location("doa_figures", Path(__file__).resolve().parents[1] / "scripts" / "doa_figures.py")
figures = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(figures)

# The five figure files: figures 1 and 2, and the README's lead figure.
NAMES = ["fig1_outlier_rate_k020.png", "fig1_outlier_rate_k200.png", "fig2_rmse_ratio_one.png", "fig2_rmse_ratio_two12.8.png", "d2_readme_two12.8_snr+20.png"]
# The first bytes of every PNG file.
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


def _rate(cell, i):
    """A made-up outlier rate of method i in a cell: falling with the SNR, later for later methods."""
    return 1.0 / (1.0 + math.exp((cell.snr_db - 2.0 * i) / 3.0))


def _analysis(study1=True, study2=True):
    """A synthetic analysis with the fields the figures read; one ratio is NaN, as a run can give."""
    cells = {}
    for cell in dd.catalog():
        if (cell.study == 1 and not study1) or (cell.study == 2 and not study2):
            continue
        methods = {}
        for i, method in enumerate(dd.METHODS):
            # Ratios that grow with the method's index and with the error scale.
            methods[method] = {"outlier_rate": _rate(cell, i), "oracle_ratio": 1.0 + 0.1 * i + cell.scale, "bound_ratio": 1.2 + 0.1 * i + cell.scale}
            # An RMSE (deg) that grows with the method's index and the scale; every trial kept.
            methods[method].update({"rmse_deg": 0.1 * (1 + i) * (1.0 + cell.scale), "kept": 1000, "trials": 1000})
        cells[cell.cell_id] = {"factors": cell.as_dict(), "methods": methods}
    if study2:
        # An undefined ratio (no non-outlier trial) leaves a gap in its line.
        cells["s2_all_x2.0_one_snr+00"]["methods"]["bartlett"]["bound_ratio"] = math.nan
    return {"tool": "radar_sim.doa_analysis", "cells": cells}


def _write(tmp_path, analysis):
    """Write analysis.json as the analysis tool does (NaN allowed)."""
    path = tmp_path / "analysis.json"
    path.write_text(json.dumps(analysis, indent=2, sort_keys=True), encoding="utf-8")
    return path


def test_the_figures_read_the_right_cells():
    analysis = _analysis()
    # Study 1: one rate per SNR of the grid, from the cells of that curve.
    rates = figures.study1_rates(analysis)
    assert len(rates) == 12 * len(dd.METHODS)
    expected = [_rate(dd.CELLS_BY_ID[f"s1_c02_two06.4_k020_snr{snr:+03d}"], 1) for snr in range(-20, 21, 2)]
    assert rates[(2.0, "two06.4", 20, "music")] == expected
    # Study 2: scale 0 from the perfect-array cells, the other scales from 'all' errors.
    ratios = figures.study2_ratios(analysis, "two12.8", "bound_ratio")
    assert ratios[(10, "ml_reg")] == pytest.approx([1.2 + 0.6 + s for s in (0.0, 0.5, 1.0, 2.0)])
    assert math.isnan(figures.study2_ratios(analysis, "one", "bound_ratio")[(0, "bartlett")][3])



def test_the_lead_figure_reads_its_cells_and_recovers_the_bound():
    """The README figure: RMSE of three methods, scale 0 from the perfect-array cell, and the bound in degrees."""
    series = figures.readme_series(_analysis())
    scales = (0.0, 0.5, 1.0, 2.0)
    # MUSIC is method index 1, maximum likelihood 2 and 5b index 6 of the synthetic pattern.
    assert series["music"] == pytest.approx([0.2 * (1.0 + s) for s in scales])
    assert series["ml"] == pytest.approx([0.3 * (1.0 + s) for s in scales])
    assert series["ml_reg"] == pytest.approx([0.7 * (1.0 + s) for s in scales])
    # RMS bound = RMSE / bound ratio, written out from the pattern: 0.7 (1 + s) / (1.2 + 0.6 + s).
    assert series["bound"] == pytest.approx([0.7 * (1.0 + s) / (1.8 + s) for s in scales])


def test_the_lead_figure_refuses_a_bound_from_kept_trials_only():
    """With an outlier of 5b in a cell, RMSE over ratio is not the bound over all trials: refused, not drawn."""
    analysis = _analysis()
    analysis["cells"]["s2_all_x1.0_two12.8_snr+20"]["methods"]["ml_reg"]["kept"] = 999
    with pytest.raises(ValueError):
        figures.readme_series(analysis)

def test_the_five_figures_are_written_once(tmp_path):
    pytest.importorskip("matplotlib")
    path = _write(tmp_path, _analysis())
    out = tmp_path / "figures"
    assert figures.main([str(path), "--output", str(out)]) == 0
    assert sorted(p.name for p in out.iterdir()) == sorted(NAMES)
    for name in NAMES:
        assert (out / name).read_bytes()[: len(PNG_SIGNATURE)] == PNG_SIGNATURE
    # A second run refuses before drawing, and changes nothing.
    before = {name: (out / name).read_bytes() for name in NAMES}
    assert figures.main([str(path), "--output", str(out)]) == 2
    assert {name: (out / name).read_bytes() for name in NAMES} == before


def test_only_the_figures_with_data_are_drawn(tmp_path):
    pytest.importorskip("matplotlib")
    path = _write(tmp_path, _analysis(study1=False))
    out = tmp_path / "figures"
    assert figures.main([str(path), "--output", str(out)]) == 0
    assert sorted(p.name for p in out.iterdir()) == ["d2_readme_two12.8_snr+20.png", "fig2_rmse_ratio_one.png", "fig2_rmse_ratio_two12.8.png"]


def test_a_file_of_another_tool_is_refused(tmp_path):
    path = tmp_path / "other.json"
    path.write_text('{"tool": "something else"}', encoding="utf-8")
    with pytest.raises(ValueError):
        figures.load_analysis(path)

"""Tests of scripts/d1_identifiability.py with a fake measuring function (no fits are run)."""

import importlib.util
import json
from pathlib import Path

import pytest

# Load the script as a module (scripts/ is not a package).
_SPEC = importlib.util.spec_from_file_location("d1_identifiability", Path(__file__).resolve().parents[1] / "scripts" / "d1_identifiability.py")
probe = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(probe)


def _fake(model, run_fit=True):
    """Stands in for the measurement: fixed numbers, so the test checks only the tool's plumbing."""
    return {"condition_number": 50.0, "smallest_relative_singular_value": 0.02, "n_null_directions": 0, "weakest_direction": "+1.000 x", "fit_max_error_in_std": 1e-9 if run_fit else None}


def test_quick_run_writes_manifest_results_and_report_and_refuses_an_existing_directory(tmp_path):
    out = tmp_path / "run"
    assert probe.main(["--out", str(out), "--quick"], measure_fn=_fake) == 0
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["probe_version"] == probe.PROBE_VERSION and manifest["draws"] == 2 and manifest["quick"]
    results = json.loads((out / "results.json").read_text(encoding="utf-8"))
    assert len(results["combinations"]) == len(probe.COMBINATIONS)
    assert all(len(c["draws"]) == 2 for c in results["combinations"])
    assert "| 0.001 |" in (out / "report.md").read_text(encoding="utf-8")
    # A second run into the same directory is refused, so recorded results are never overwritten.
    with pytest.raises(SystemExit):
        probe.main(["--out", str(out), "--quick"], measure_fn=_fake)


def test_the_streams_give_the_same_models_on_every_run():
    # Named seed children created up front: two runs see identical models.
    seen = []
    probe.run(1, measure_fn=lambda m, run_fit=True: seen.append(m) or _fake(m, run_fit))
    again = []
    probe.run(1, measure_fn=lambda m, run_fit=True: again.append(m) or _fake(m, run_fit))
    assert seen == again

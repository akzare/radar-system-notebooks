"""Stage D1 identifiability probe (plan sections 4.6 and 4.8): noise-free calibration, per error combination.

For each error combination and draw, the probe builds noise-free calibration data (the exact covariances of
the three captures), computes the conditioning of the scaled data Jacobian at the true errors, runs the plain
fit from the ideal array, and records how far the fit lands from the truth. A second table repeats the
conditioning against the coupling amplitude, with gain, phase and position errors at scale 1.

Usage (PowerShell, from the repository root):

    $env:PYTHONPATH = "src"
    C:\\armin\\projects\\venv\\Scripts\\python.exe -X utf8 scripts\\d1_identifiability.py --out data\\track_d\\d1_identifiability

The output directory must not exist. It receives results.json, manifest.json and report.md.
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
from pathlib import Path

import numpy as np
import scipy

from radar_sim import __version__ as radar_sim_version
from radar_sim import array_model as am
from radar_sim import calibration as cb

# Version of this probe's definition; change it when the combinations, amplitudes or measurements change.
PROBE_VERSION = "d1-identifiability-1"
# Root seed of the probe; every combination gets a named child stream, created up front.
ROOT_SEED = 20261231
# Error combinations: (name, gain, phase, position, coupling, fixed coupling amplitude or None).
COMBINATIONS = (
    ("gain+phase", True, True, False, False, None),
    ("position", False, False, True, False, None),
    ("coupling", False, False, False, True, None),
    ("gain+phase+position", True, True, True, False, None),
    ("all, coupling drawn (scale 1)", True, True, True, True, None),
    ("all, every |c| = 0.178", True, True, True, True, am.COUPLING_MAX),
)
# Coupling amplitudes of the second table: uniform up to this value, gain, phase and position at scale 1.
COUPLING_AMPLITUDES = (0.0, 0.001, 0.01, 0.03, 0.1, am.COUPLING_MAX)


def _model(rng, gain, phase, position, coupling, fixed_amplitude=None, max_amplitude=None):
    """One scale-1 model; the coupling amplitude can be fixed for every pair, or drawn up to max_amplitude."""
    m = am.draw_array_errors(am.ArrayErrorConfig(gain=gain, phase=phase, position=position, coupling=coupling), rng)
    if fixed_amplitude is None and max_amplitude is None:
        return m
    # Extra draws for the coupling come after the model's own draws, so the element errors stay the same.
    phases = rng.uniform(0.0, 2 * np.pi, m.n_elements - 1)
    amp = np.full(m.n_elements - 1, fixed_amplitude) if fixed_amplitude is not None else rng.uniform(0.0, max_amplitude, m.n_elements - 1)
    return am.ArrayModel(m.n_elements, m.spacing_wavelengths, m.log_gain, m.phase, m.position, tuple(amp * np.exp(1j * phases)))


def measure(model, run_fit=True):
    """Conditioning at the truth and, optionally, the plain fit's error, for noise-free data of one model.

    Returns a dict: condition number, smallest relative singular value, number of null directions (below
    the threshold), the weakest direction's description, and the fit's largest error in prior standard
    deviations (None without a fit).
    """
    std = am.scale1_prior_std(model.n_elements)
    cal = cb.exact_calibration(model)
    v, _, _ = cb.principal_components(cal)
    truth = cb.true_parameters(model)
    # Data Jacobian at the true errors (real-stacked, unit weights); the report scales it by the prior std.
    res, jac = cb.calibration_residuals(truth, v, cal.angles_deg, model.n_elements, model.spacing_wavelengths)
    _, j = cb._stack(res, jac, np.ones(len(cal.angles_deg)))
    rep = cb.conditioning_report(j, std)
    rel = np.array(rep.singular_values) / rep.singular_values[0]
    out = {
        "condition_number": rep.condition_number,
        "smallest_relative_singular_value": float(rel[-1]),
        "n_null_directions": int(np.sum(rel < cb.NULL_THRESHOLD)),
        "weakest_direction": rep.null_directions[0].description,
        "fit_max_error_in_std": None,
    }
    if run_fit:
        fit = cb.fit_plain(cal, model.n_elements, model.spacing_wavelengths)
        # Largest parameter error, in units of the prior standard deviation.
        out["fit_max_error_in_std"] = float(np.max(np.abs((np.array(fit.eta) - truth) / std)))
        out["fit_objective"] = fit.objective
    return out


def run(draws, measure_fn=measure):
    """Both tables: per combination (with fits) and against coupling amplitude (conditioning only)."""
    names = [c[0] for c in COMBINATIONS] + [f"coupling up to {a:g}" for a in COUPLING_AMPLITUDES]
    # Named child streams, created up front in a fixed order.
    streams = dict(zip(names, np.random.SeedSequence(ROOT_SEED).spawn(len(names))))
    combos = []
    for name, gain, phase, position, coupling, fixed in COMBINATIONS:
        rng = np.random.default_rng(streams[name])
        rows = [measure_fn(_model(rng, gain, phase, position, coupling, fixed_amplitude=fixed)) for _ in range(draws)]
        combos.append({"name": name, "draws": rows})
    amps = []
    for a in COUPLING_AMPLITUDES:
        rng = np.random.default_rng(streams[f"coupling up to {a:g}"])
        # Coupling off at amplitude 0 (the fixed amplitude 0 gives the same model with exact zeros).
        rows = [measure_fn(_model(rng, True, True, True, False, fixed_amplitude=0.0) if a == 0 else _model(rng, True, True, True, False, max_amplitude=a), run_fit=False) for _ in range(draws)]
        amps.append({"max_amplitude": a, "draws": rows})
    return {"combinations": combos, "coupling_amplitudes": amps}


def _median(rows, key):
    """Median of one numeric field over draws (None values skipped)."""
    vals = [r[key] for r in rows if r.get(key) is not None]
    return float(np.median(vals)) if vals else None


def report(results, draws):
    """Readable report.md text with both tables."""
    lines = ["# D1 identifiability probe", "", f"Noise-free calibration data, {draws} draws per row, scale-1 errors. Probe {PROBE_VERSION}.", ""]
    lines += ["## Per error combination (all 35 parameters fitted)", "", "| Errors present | Condition number, median | Smallest relative singular value, median | Draws with a null direction | Plain fit: largest error in prior std, median |", "|---|---|---|---|---|"]
    for c in results["combinations"]:
        rows = c["draws"]
        n_null = sum(r["n_null_directions"] > 0 for r in rows)
        lines.append(f"| {c['name']} | {_median(rows, 'condition_number'):.3g} | {_median(rows, 'smallest_relative_singular_value'):.3g} | {n_null} of {len(rows)} | {_median(rows, 'fit_max_error_in_std'):.3g} |")
    lines += ["", "## Condition number against coupling amplitude (gain, phase and position at scale 1)", "", "| Coupling amplitude, uniform up to | Condition number, median |", "|---|---|"]
    for a in results["coupling_amplitudes"]:
        lines.append(f"| {a['max_amplitude']:g} | {_median(a['draws'], 'condition_number'):.3g} |")
    lines += ["", "Weakest direction of the first draw per combination:", ""]
    for c in results["combinations"]:
        lines.append(f"- {c['name']}: {c['draws'][0]['weakest_direction']}")
    return "\n".join(lines) + "\n"


def main(argv=None, measure_fn=measure) -> int:
    """Command-line entry: parse arguments, refuse an existing output directory, run, write the three files."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", required=True, help="output directory (must not exist)")
    parser.add_argument("--draws", type=int, default=20, help="draws per row (default 20)")
    parser.add_argument("--quick", action="store_true", help="smoke run: 2 draws per row")
    args = parser.parse_args(argv)
    draws = 2 if args.quick else args.draws
    if draws < 1:
        parser.error("--draws must be at least 1")
    out = Path(args.out)
    # Never overwrite recorded results.
    if out.exists():
        parser.error(f"output directory {out} exists; choose a new one")
    results = run(draws, measure_fn)
    out.mkdir(parents=True)
    manifest = {
        "probe_version": PROBE_VERSION,
        "radar_sim_version": radar_sim_version,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "root_seed": ROOT_SEED,
        "draws": draws,
        "quick": bool(args.quick),
        "combinations": [list(c[:5]) + [c[5]] for c in COMBINATIONS],
        "coupling_amplitudes": list(COUPLING_AMPLITUDES),
        "calibration": {"angles_deg": list(cb.CALIBRATION_ANGLES_DEG), "snr_db": cb.CALIBRATION_SNR_DB, "data": "exact covariances (noise-free)"},
        "null_threshold": cb.NULL_THRESHOLD,
        "argv": list(sys.argv[1:] if argv is None else argv),
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (out / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    (out / "report.md").write_text(report(results, draws), encoding="utf-8")
    print(report(results, draws))
    return 0


if __name__ == "__main__":
    sys.exit(main())

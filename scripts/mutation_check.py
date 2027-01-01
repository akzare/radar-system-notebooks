"""Mutation check: break the package on purpose, one line at a time, and confirm the tests notice.

    python scripts/mutation_check.py          # needs pytest

Each mutation edits one line of one module, runs the relevant test files, and restores the file. A
mutation that no test catches ("SURVIVED") means a behaviour is not pinned down yet. Extend the list
when you add code.

Files are read and restored as bytes, so a module comes back byte for byte, line ends included. A target
with a line break matches a module with either line end (LF or CRLF). The tests' output is read as UTF-8.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TIMEOUT_S = int(os.environ.get("MUTATION_TIMEOUT", "600"))  # seconds allowed for the tests of one mutation
S = "src/radar_sim/"

# (description, file path, exact old text, new text, test-file name fragments)
MUTATIONS = [
    ("radar_eq: noise power quadratic in bandwidth", S + "radar_eq.py", "return K_B * temperature_k * bandwidth_hz * from_db(noise_figure_db)", "return K_B * temperature_k * bandwidth_hz**2 * from_db(noise_figure_db)", ["radar_eq"]),
    ("radar_eq: range follows the square root, not the fourth root", S + "radar_eq.py", "return float((snr_at_1m / from_db(snr_min_db)) ** 0.25)", "return float((snr_at_1m / from_db(snr_min_db)) ** 0.5)", ["radar_eq"]),
    ("radar_eq: unambiguous velocity lambda PRF / 2", S + "radar_eq.py", "return wavelength(fc_hz) * prf_hz / 4.0", "return wavelength(fc_hz) * prf_hz / 2.0", ["radar_eq"]),
    ("radar_eq: Doppler sign flipped", S + "radar_eq.py", "return 2.0 * np.asarray(velocity_mps, dtype=float) * fc_hz / C", "return -2.0 * np.asarray(velocity_mps, dtype=float) * fc_hz / C", ["radar_eq", "rdmap"]),
    ("radar_eq: range resolution without the factor 2", S + "radar_eq.py", "return C / (2.0 * bandwidth_hz)", "return C / bandwidth_hz", ["radar_eq"]),
    ("waveforms: the original time-reversed matched filter", S + "waveforms.py", 'return signal.correlate(padded, tx, mode="valid", method="fft")', 'return signal.correlate(padded, np.conj(tx[::-1]), mode="valid", method="fft")', ["waveforms", "rdmap"]),
    ("waveforms: aliasing guard relaxed", S + "waveforms.py", "if fs_hz < bandwidth_hz:", "if fs_hz < 0.5 * bandwidth_hz:", ["waveforms"]),
    ("rdmap: Doppler phase divided by c a second time (the original bug)", S + "rdmap.py", "* p / cfg.prf_hz)\n        data[:, delay", "* p / cfg.prf_hz / C)\n        data[:, delay", ["rdmap"]),
    ("rdmap: velocity axis without the factor 1/2", S + "rdmap.py", "return fd * wavelength(fc_hz) / 2.0", "return fd * wavelength(fc_hz)", ["rdmap"]),
    ("rdmap: range axis without the factor 2", S + "rdmap.py", "return np.arange(n_fast) * C / (2.0 * fs_hz)", "return np.arange(n_fast) * C / fs_hz", ["rdmap"]),
    ("rdmap: Doppler FFT not shifted", S + "rdmap.py", "return np.fft.fftshift(np.fft.fft(compressed, axis=0), axes=0)", "return np.fft.fft(compressed, axis=0)", ["rdmap"]),
    ("rdmap: canceller response period halved", S + "rdmap.py", "np.abs(2.0 * np.sin(np.pi * fd / prf_hz)) ** order", "np.abs(2.0 * np.sin(2 * np.pi * fd / prf_hz)) ** order", ["rdmap"]),
    ("cfar: threshold factor with 2N in the exponent (the original bug)", S + "cfar.py", "return float(n_ref * (pfa ** (-1.0 / n_ref) - 1.0))", "return float(n_ref * (pfa ** (-1.0 / (2 * n_ref)) - 1.0))", ["cfar"]),
    ("cfar: OS product formula uses the wrong denominator", S + "cfar.py", "np.log((n_ref - i) / (n_ref - i + alpha))", "np.log((n_ref - i) / (n_ref + alpha))", ["cfar"]),
    ("cfar: GO and SO estimates swapped", S + "cfar.py", 'est = np.maximum(lead_mean, lag_mean) if kind == "go" else np.minimum(lead_mean, lag_mean)', 'est = np.minimum(lead_mean, lag_mean) if kind == "go" else np.maximum(lead_mean, lag_mean)', ["cfar"]),
    ("cfar: Swerling 1 detection probability missing the +1", S + "cfar.py", "return pfa ** (1.0 / (1.0 + np.asarray(snr, dtype=float)))", "return pfa ** (1.0 / (np.asarray(snr, dtype=float)))", ["cfar"]),
    ("array: response without the conjugate steers to the mirror angle", S + "array.py", "return np.conj(w) @ steering_vector(len(w), spacing_wavelengths, angles_deg)", "return w @ steering_vector(len(w), spacing_wavelengths, angles_deg)", ["array"]),
    ("array: MUSIC uses the signal subspace as the noise subspace", S + "array.py", "noise = vecs[:, : n - n_sources]", "noise = vecs[:, n_sources:]", ["array"]),
    ("array: forward-backward averaging without the conjugate", S + "array.py", "return 0.5 * (r + j @ r.conj() @ j)", "return 0.5 * (r + j @ r @ j)", ["array"]),
    ("array: Cramer-Rao bound without the factor 2", S + "array.py", "return np.diag(noise_power / (2.0 * n_snapshots) * np.linalg.inv(fisher))", "return np.diag(noise_power / (1.0 * n_snapshots) * np.linalg.inv(fisher))", ["array"]),
    ("stap: Brennan rule with M instead of M - 1", S + "stap.py", "return int(round(n + (m - 1) * beta))", "return int(round(n + m * beta))", ["stap"]),
    ("stap: Reed-Mallett-Brennan off by one", S + "stap.py", "return (k + 2 - n_dof) / (k + 1)", "return (k + 1 - n_dof) / (k + 1)", ["stap"]),
    ("stap: clutter ridge slope ignored", S + "stap.py", "v = space_time_steering(n, m, ns, beta * ns)", "v = space_time_steering(n, m, ns, ns)", ["stap"]),
    ("tdoa: Chan first-step right-hand side sign", S + "tdoa.py", "h1 = k - d**2", "h1 = k + d**2", ["tdoa"]),
    ("tdoa: Jacobian adds the reference unit vector", S + "tdoa.py", "return unit[1:] - unit[0]", "return unit[1:] + unit[0]", ["tdoa"]),
    ("iq: wrong sign in the image coefficient", S + "iq.py", "(gain - np.cos(phi) + 1j * np.sin(phi)) / 2.0", "(gain + np.cos(phi) + 1j * np.sin(phi)) / 2.0", ["iq"]),
    ("iq: kappa estimate without the division by |rho|", S + "iq.py", "(1.0 - np.sqrt(1.0 - r**2)) / r *", "(1.0 - np.sqrt(1.0 - r**2)) *", ["iq"]),
    ("vitals: phase scale 2 pi instead of 4 pi", S + "vitals.py", "return 4.0 * np.pi * np.asarray(x_m, dtype=float) / wavelength(fc_hz)", "return 2.0 * np.pi * np.asarray(x_m, dtype=float) / wavelength(fc_hz)", ["vitals"]),
    ("vitals: peak interpolation sign flipped", S + "vitals.py", "offset = 0.5 * (a - c) / (a - 2 * b + c)", "offset = 0.5 * (c - a) / (a - 2 * b + c)", ["vitals"]),
    ("synthetic: min-max normalization divides by the maximum", S + "synthetic.py", "return (x - lo) / np.maximum(hi - lo, 1e-12)", "return (x - lo) / (hi + 1e-12)", ["synthetic"]),
    ("planar: steering phase sign flipped in the v direction", S + "planar.py", "return np.exp(1j * 2 * np.pi * spacing * np.arange(n)[:, None] * np.atleast_1d(cos_value)[None, :])", "return np.exp(-1j * 2 * np.pi * spacing * np.arange(n)[:, None] * np.atleast_1d(cos_value)[None, :])", ["planar"]),
    ("planar: elevation direction cosine without sin", S + "planar.py", "return np.sin(az) * np.cos(el), np.sin(el)", "return np.sin(az) * np.cos(el), el", ["planar"]),
    ("planar: weights normalized by nx instead of nx ny", S + "planar.py", "w = planar_steering_vector(nx, ny, dx, dy, az0_deg, el0_deg) / (nx * ny)", "w = planar_steering_vector(nx, ny, dx, dy, az0_deg, el0_deg) / nx", ["planar"]),
    ("planar: response without the conjugate (mirror steering)", S + "planar.py", 'resp = np.einsum("ij,im,jm->m", np.conj(w), ax, ay)', 'resp = np.einsum("ij,im,jm->m", w, ax, ay)', ["planar"]),
    ("planar: MUSIC uses the wrong noise subspace", S + "planar.py", "noise = vecs[:, : n - n_sources]", "noise = vecs[:, n_sources:]", ["planar"]),
    ("adaptive_bf: LMS update without the conjugate of the error", S + "adaptive_bf.py", "step = mu * np.conj(e) / (eps + np.vdot(xk, xk).real) if normalized else mu * np.conj(e)", "step = mu * e / (eps + np.vdot(xk, xk).real) if normalized else mu * e", ["adaptive_bf"]),
    ("adaptive_bf: Frost projection without the constraint term", S + "adaptive_bf.py", "w = proj @ (w - step * xk) + f", "w = proj @ (w - step * xk)", ["adaptive_bf"]),
    ("adaptive_bf: RLS forgetting applied to the gain only", S + "adaptive_bf.py", "p = (p - np.outer(gain, np.conj(xk) @ p)) / forgetting", "p = (p - np.outer(gain, np.conj(xk) @ p))", ["adaptive_bf"]),
    ("adaptive_bf: misadjustment without the factor 1/2", S + "adaptive_bf.py", "return float(mu * np.real(np.trace(np.asarray(r))) / 2.0)", "return float(mu * np.real(np.trace(np.asarray(r))))", ["adaptive_bf"]),
    ("adaptive_bf: mode time constant without mu", S + "adaptive_bf.py", "return 1.0 / (mu * np.maximum(lam, 1e-300))", "return 1.0 / np.maximum(lam, 1e-300)", ["adaptive_bf"]),
    ("migration: range alignment shifts the wrong way", S + "migration.py", "out = align_ranges(out, -delta * 2.0 * cfg.fs_hz / C)", "out = align_ranges(out, delta * 2.0 * cfg.fs_hz / C)", ["migration"]),
    ("migration: motion phase removed with the wrong sign", S + "migration.py", "out = out * np.exp(-1j * 4 * np.pi * delta / wavelength(cfg.fc_hz))[:, None]", "out = out * np.exp(1j * 4 * np.pi * delta / wavelength(cfg.fc_hz))[:, None]", ["migration"]),
    ("migration: the target moves away instead of approaching", S + "migration.py", "return target.range_m - target.velocity_mps * t - 0.5 * target.acceleration_mps2 * t**2", "return target.range_m + target.velocity_mps * t - 0.5 * target.acceleration_mps2 * t**2", ["migration"]),
    ("migration: carrier phase of the simulated echo flipped", S + "migration.py", "data += tg.amplitude * np.exp(-1j * 4 * np.pi * r_p / lam)[:, None] * shifted", "data += tg.amplitude * np.exp(1j * 4 * np.pi * r_p / lam)[:, None] * shifted", ["migration"]),
    ("migration: keystone scale uses the wrong frequency sign", S + "migration.py", "scale = cfg.fc_hz / (cfg.fc_hz + f_hz)  # slow-time scale per range frequency", "scale = cfg.fc_hz / (cfg.fc_hz - f_hz)  # slow-time scale per range frequency", ["migration"]),
    ("migration: keystone forgets to restore the Doppler phase", S + "migration.py", "* np.exp(1j * 2 * np.pi * nu0 * pos)\n", "\n", ["migration"]),
    ("migration: range walk without the acceleration factor 1/2", S + "migration.py", "return abs(velocity_mps * cpi_s + 0.5 * acceleration_mps2 * cpi_s**2) / (C / (2.0 * fs_hz))", "return abs(velocity_mps * cpi_s + acceleration_mps2 * cpi_s**2) / (C / (2.0 * fs_hz))", ["migration"]),
    ("migration: fractional range shift with the opposite sign", S + "migration.py", "np.fft.fft(c, axis=1) * np.exp(1j * 2 * np.pi * freq[None, :] * shift[:, None])", "np.fft.fft(c, axis=1) * np.exp(-1j * 2 * np.pi * freq[None, :] * shift[:, None])", ["migration"]),
    ("migration: acceleration offset without the factor 1/2", S + "migration.py", "return velocity_mps * t + 0.5 * acceleration_mps2 * t**2", "return velocity_mps * t + acceleration_mps2 * t**2", ["migration"]),
    ("migration: search steps ignore the CPI", S + "migration.py", "return lam / (8.0 * t), lam / (4.0 * t**2)", "return lam / 8.0, lam / 4.0", ["migration"]),
    # Track D stage D1: array model, error draws and prior.
    ("array_model: coupling not reciprocal (lower diagonal missing)", S + "array_model.py", "c[idx + 1, idx] = cc", "c[idx + 1, idx] = 0", ["array_model"]),
    ("array_model: position derivative with cos instead of sin", S + "array_model.py", "da0[k] = 1j * 2 * np.pi * np.sin(theta) * a0[k]", "da0[k] = 1j * 2 * np.pi * np.cos(theta) * a0[k]", ["array_model"]),
    ("array_model: gain draw converted from dB with the wrong factor", S + "array_model.py", "tuple(gain_db * NEPER_PER_DB)", "tuple(gain_db / 20.0)", ["array_model"]),
    ("array_model: prior ignores the shared reference element", S + "array_model.py", "* (np.eye(m) + np.ones((m, m)))", "* np.eye(m)", ["array_model"]),
    # Track D stage D1: the model argument of the array functions.
    ("array: snapshots ignore the array model", S + "array.py", "a = _model_steering(model, n, angles)", "a = a", ["array"]),
    ("array: bound with the model's steering but the ideal derivative", S + "array.py", "d = model.steering_derivative(angles)", "d = d", ["array"]),
    ("array: model MUSIC not normalized by the steering energy", S + "array.py", " / np.sum(np.abs(a) ** 2, axis=0)\n", "\n", ["doa"]),
    ("array: model MUSIC fine grid not clipped to the field of view (B5)", S + "array.py", "fine = fine[(fine >= -90.0) & (fine <= 90.0)]", "fine = fine", ["doa"]),
    # Track D stage D1: DOA searches (audit B4 and B5) and maximum likelihood.
    ("doa: a peak on the right end of the grid is never counted (B4)", S + "doa.py", "right = np.concatenate([v[1:], [-np.inf]])", "right = np.concatenate([v[1:], [np.inf]])", ["doa"]),
    ("doa: spectrum search counts the two coinciding ends twice (B4)", S + "doa.py", "wrap = ends_coincide(model)", "wrap = False", ["doa"]),
    ("doa: ML refinement does not continue across the ends (B4)", S + "doa.py", "fine = local_grid(angles[k], fine_halfwidth_deg, fine_step_deg, wrap)", "fine = local_grid(angles[k], fine_halfwidth_deg, fine_step_deg, False)", ["doa"]),
    ("doa: local grids not clipped to the field of view (B5)", S + "doa.py", "return np.clip(out, -90.0, 90.0)", "return out", ["doa"]),
    ("doa: pair criterion with the wrong sign of the cross term", S + "doa.py", "- 2.0 * np.real(g * q.T)", "+ 2.0 * np.real(g * q.T)", ["doa"]),
    ("doa: add-one criterion without projecting out the fixed columns", S + "doa.py", "b = perp @ a_grid", "b = a_grid", ["doa"]),
    # Track D stage D1: calibration and the calibration-limited bound.
    ("calibration: amplitude derivative with the wrong sign", S + "calibration.py", "- np.vdot(a, vi) * 2.0 * np.real(a.conj() @ d) / s**2", "+ np.vdot(a, vi) * 2.0 * np.real(a.conj() @ d) / s**2", ["calibration"]),
    ("calibration: noise weight without the square", S + "calibration.py", "(cal.n_snapshots * (l1 - s2) ** 2)", "(cal.n_snapshots * (l1 - s2))", ["calibration"]),
    ("calibration: prior rows without the factor 1/sqrt(2)", S + "calibration.py", "np.asarray(prior_cov, dtype=float))) / np.sqrt(2.0)", "np.asarray(prior_cov, dtype=float)))", ["calibration"]),
    ("calibration: principal component is the weakest eigenvector", S + "calibration.py", "vs.append(v[:, -1])", "vs.append(v[:, 0])", ["calibration"]),
    ("calibration: bound angle derivative not Hermitian", S + "calibration.py", "derivs.append(term + term.conj().T)", "derivs.append(term)", ["calibration"]),
    ("calibration: capture derivative without the source power", S + "calibration.py", "dlist.append(pc * (e + e.conj().T))", "dlist.append(e + e.conj().T)", ["calibration"]),
    ("calibration: bound keeps the true array's powers on the reference model", S + "calibration.py", "p = p / np.outer(s, s.conj())", "p = p", ["calibration"]),
    # Track D stage D2: checkpoint and resume.
    ("checkpoint: an existing checkpoint is reused without --resume", S + "checkpoint.py", "if not resume:", "if False:", ["checkpoint"]),
    ("checkpoint: resume accepts another fingerprint", S + "checkpoint.py", "if canonical_json(saved) != text:", "if False:", ["checkpoint"]),
    ("checkpoint: writes go straight to the real file name", S + "checkpoint.py", 'temporary = path.with_name(path.name + ".tmp")', "temporary = path", ["checkpoint"]),
    ("checkpoint: a damaged task file is not set aside", S + "checkpoint.py", "os.replace(path, target)", "target = path", ["checkpoint"]),
    ("checkpoint: task files of another fingerprint are loaded", S + "checkpoint.py", 'elif record["fingerprint"] != self.digest:', "elif False:", ["checkpoint"]),
    ("checkpoint: time left not divided by the tasks done", S + "checkpoint.py", "left = elapsed / done_now * (len(keys) - len(finished))", "left = elapsed * (len(keys) - len(finished))", ["checkpoint"]),
    ("checkpoint: worker processes get two BLAS threads", S + "checkpoint.py", 'os.environ[name] = "1"', 'os.environ[name] = "2"', ["checkpoint"]),
    ("checkpoint: outputs published without their check", S + "checkpoint.py", "    verify(partial)\n", "\n", ["checkpoint"]),
    # Track D stage D2: the diagnostic's scene, methods, bounds, data checks and run.
    ("doa_diagnostic: two sources a full separation from the center", S + "doa_diagnostic.py", "half = cell.separation_deg / 2.0", "half = cell.separation_deg", ["doa_diagnostic"]),
    ("doa_diagnostic: signal amplitude p instead of sqrt(p)", S + "doa_diagnostic.py", "np.sqrt(power) * unit_s", "power * unit_s", ["doa_diagnostic"]),
    ("doa_diagnostic: the oracle uses the ideal array", S + "doa_diagnostic.py", "return doa.ml_doa(r, true_model, k)", "return doa.ml_doa(r, IDEAL, k)", ["doa_diagnostic"]),
    ("doa_diagnostic: calibrated ML uses the true array", S + "doa_diagnostic.py", 'calibrated = plain_model if name == "ml_plain" else reg_model', "calibrated = true_model", ["doa_diagnostic"]),
    ("doa_diagnostic: calibrated MUSIC uses the true array", S + "doa_diagnostic.py", 'fitted = plain_model if name == "music_plain" else reg_model', "fitted = true_model", ["doa_diagnostic"]),
    ("doa_diagnostic: MUSIC without forward-backward averaging", S + "doa_diagnostic.py", "r_fb = ar.forward_backward(r)", "r_fb = r", ["doa_diagnostic"]),
    ("doa_diagnostic: bound prior scales with s instead of s^2", S + "doa_diagnostic.py", "prior = cell.scale**2 * SIGMA1", "prior = cell.scale * SIGMA1", ["doa_diagnostic"]),
    ("doa_diagnostic: random streams depend on the cell", S + "doa_diagnostic.py", "streams = trial_streams(seed, cell.study, trial)", "streams = trial_streams(seed + len(cell.cell_id), cell.study, trial)", ["doa_diagnostic"]),
    ("doa_diagnostic: data checks 100 times too lax", S + "doa_diagnostic.py", "CHECK_SE = 5.0", "CHECK_SE = 500.0", ["doa_diagnostic"]),
    ("doa_diagnostic: checkpoint deleted before the outputs are published", S + "doa_diagnostic.py", "    publish(output_dir, write, verify, log=progress)\n", "    checkpoint.remove()\n    publish(output_dir, write, verify, log=progress)\n", ["doa_diagnostic"]),
    # Track D stage D2: metrics and intervals.
    ("doa_metrics: Wilson interval with the 90 % quantile", S + "doa_metrics.py", "WILSON_Z = 1.959964", "WILSON_Z = 1.644854", ["doa_metrics"]),
    ("doa_metrics: an outlier rate of exactly 5 % counts as below the limit", S + "doa_metrics.py", "while i > 0 and rates[i - 1] < limit:", "while i > 0 and rates[i - 1] <= limit:", ["doa_metrics"]),
    ("doa_metrics: estimates matched without sorting", S + "doa_metrics.py", "est = np.sort(np.asarray(estimates, dtype=float), axis=1)", "est = np.asarray(estimates, dtype=float)", ["doa_metrics"]),
    ("doa_metrics: bound ratio as a mean of per-trial ratios", S + "doa_metrics.py", "return math.nan if b.sum() == 0 else math.sqrt(sq.sum() / b.sum())", "return math.nan if b.sum() == 0 else math.sqrt(float(np.mean(sq[b > 0] / b[b > 0])))", ["doa_metrics"]),
    ("doa_metrics: bootstrap RMSE pairs the sums of different resamples", S + "doa_metrics.py", "return np.sqrt(_ratio_or_nan(counts @ sq, counts @ count.astype(float)))", "return np.sqrt(_ratio_or_nan(counts[::-1] @ sq, counts @ count.astype(float)))", ["doa_metrics"]),
    ("doa_metrics: too few estimates is not an outlier", S + "doa_metrics.py", "too_few = np.asarray(found) < k", "too_few = np.asarray(found) < 0", ["doa_metrics"]),
    ("doa_metrics: lower percentile one rank too high", S + "doa_metrics.py", "low = v[int(math.floor(alpha * v.size))]", "low = v[int(math.floor(alpha * v.size)) + 1]", ["doa_metrics"]),
    # Track D stage D2: the gate (plan section 6).
    ("doa_analysis: gate RMSE ratio limit 1.4 instead of 1.5", S + "doa_analysis.py", "GATE_RMSE_RATIO = 1.5", "GATE_RMSE_RATIO = 1.4", ["doa_analysis"]),
    ("doa_analysis: gate lower limit 1.19 instead of 1.2", S + "doa_analysis.py", "GATE_RMSE_LOWER = 1.2", "GATE_RMSE_LOWER = 1.19", ["doa_analysis"]),
    ("doa_analysis: gate outlier difference 4 points instead of 5", S + "doa_analysis.py", "GATE_RATE_DIFFERENCE = 0.05", "GATE_RATE_DIFFERENCE = 0.04", ["doa_analysis"]),
    ("doa_analysis: the gate is read although a data check failed", S + "doa_analysis.py", "    if not all(check.passed for check in checks):\n", "    if False:\n", ["doa_analysis"]),
    # Track D stage D2, benchmark d2-v2: the solver, the two-step run, the shared fits and their repeat check.
    ("calibration: the Levenberg-Marquardt solver, whose plain fits were not repeatable", S + "calibration.py", 'SOLVER_METHOD = "trf"', 'SOLVER_METHOD = "lm"', ["calibration"]),
    ("checkpoint: a step takes the other steps' finished tasks for foreign ones", S + "checkpoint.py", "unknown = sorted(set(loaded) - own - other)", "unknown = sorted(set(loaded) - own)", ["checkpoint"]),
    ("checkpoint: read skips the validation", S + "checkpoint.py", 'problem = None if validate is None else validate(key, record["value"])', "problem = None", ["checkpoint"]),
    ("checkpoint: read accepts a task of another fingerprint", S + "checkpoint.py", 'if record["fingerprint"] != self.digest:\n            raise ValueError(f"{path} belongs to other settings")', 'if False:\n            raise ValueError(f"{path} belongs to other settings")', ["checkpoint"]),
    ("doa_diagnostic: fit blocks overlap by one trial", S + "doa_diagnostic.py", "min(first + FIT_BLOCK, trials) - 1)", "min(first + FIT_BLOCK, trials))", ["doa_diagnostic"]),
    ("doa_diagnostic: the repeat check always passes", S + "doa_diagnostic.py", "repeatable = int(same)", "repeatable = 1", ["doa_diagnostic"]),
    ("doa_diagnostic: every trial of a cell gets the first trial's fits", S + "doa_diagnostic.py", "run_trial(cell, trial, s.seed, fits[trial])", "run_trial(cell, trial, s.seed, fits[0])", ["doa_diagnostic"]),
    ("doa_diagnostic: cells fit again instead of reading the shared fits", S + "doa_diagnostic.py", "if checkpoint is not None:", "if False:", ["doa_diagnostic"]),
    ("doa_diagnostic: the check 'Fits repeatable' ignores the flag", S + "doa_diagnostic.py", 'bad = int(np.sum(tab["fits_repeatable"] != 1))', "bad = 0", ["doa_diagnostic"]),
    ("doa_diagnostic: a pipe in a limit splits its table cell", S + "doa_diagnostic.py", r'return text.replace("|", "\\|")', "return text", ["doa_diagnostic", "doa_analysis"]),
    # Track D stage D2, audit C4: the analysis pairs trials by row.
    ("doa_analysis: a cell file with its trials out of order is read", S + "doa_analysis.py", "if trial_column != [float(t) for t in range(trials)]:", "if False:", ["doa_analysis"]),
    # Audit fixes B2 to B6 (docs/RADAR_SIM_AUDIT.md) and C1 (docs/TRACK_D_D2_AUDIT.md).
    ("cfar: GO/SO factor above 1e3 integrated without the 1/alpha of t = alpha m (B2)", S + "cfar.py", "np.exp(-t) * weight(t / alpha) / alpha", "np.exp(-t) * weight(t / alpha)", ["cfar"]),
    ("rdmap: find_peaks_2d returns blanked cells when the map is exhausted (B3)", S + "rdmap.py", "if work[r, c] == -np.inf:", "if False:", ["rdmap"]),
    ("array: pick_peaks ignores maxima on the grid ends (B4)", S + "array.py", "idx = np.concatenate([idx, np.array(ends, dtype=idx.dtype)])", "idx = idx", ["array"]),
    ("array: music_doa_single clips its fine grid only with a model (B5)", S + "array.py", "fine = fine[(fine >= -90.0) & (fine <= 90.0)]", "fine = fine[(fine >= -90.0) & (fine <= 90.0)] if model is not None else fine", ["array"]),
    ("waveforms: peak_sidelobe_db without its check for an empty sidelobe region (B6)", S + "waveforms.py", "if not mask.any():", "if False:", ["waveforms"]),
    ("doa: spectrum refinement returns an open window edge (C1)", S + "doa.py", "if not ((low_open and j == order[0]) or (high_open and j == order[-1])):", "if True:", ["doa"]),
    # Scoring another estimator on the recorded trials, the README's lead figure and the example estimator.
    ("doa_score: a rebuilt trial that differs from the record is scored anyway", S + "doa_score.py", "            if differences:\n", "            if False:\n", ["doa_score"]),
    ("doa_score: no tolerance in the same-trial check, so rounding between machines is refused", S + "doa_score.py", "SAME_TRIAL_RTOL = 1e-9\n", "SAME_TRIAL_RTOL = 0.0\n", ["doa_score"]),
    ("doa_score: the noise draw of a trial is not checked", S + "doa_score.py", '        ("noise_power_ratio", inputs["noise_ratio"], table["noise_power_ratio"][t]),\n', "", ["doa_score"]),
    ("doa_score: the calibration draw of a trial is not checked", S + "doa_score.py", '        ("cal_snr_ratio", dd.calibration_snr_ratio(inputs["cal"], inputs["model"]), table["cal_snr_ratio"][t]),\n', "", ["doa_score"]),
    ("doa_score: outliers kept in the RMSE and the ratio to the bound", S + "doa_score.py", "    keep = ~flags\n", "    keep = flags | ~flags\n", ["doa_score"]),
    ("doa_score: more angles than sources accepted", S + "doa_score.py", "if angles.ndim != 1 or angles.size > n_sources:", "if angles.ndim != 1:", ["doa_score"]),
    ("doa_score: a reference of another benchmark is read", S + "doa_score.py", "    if version not in REFERENCE_VERSIONS:\n", "    if False:\n", ["doa_score"]),
    ("doa_score: MethodScore accepts a bool count", S + "doa_score.py", "if isinstance(value, bool) or not isinstance(value, (int, np.integer)):", "if not isinstance(value, (int, np.integer)):", ["doa_score"]),
    ("doa_score: outlier rate printed as a fraction, not a percentage", S + "doa_score.py", 'f"{100.0 * score.outlier_rate:.1f} %"', 'f"{score.outlier_rate:.1f} %"', ["doa_score"]),
    ("doa_score: the extract drops the last trial", S + "doa_score.py", "        for row in rows:\n", "        for row in rows[:-1]:\n", ["doa_score"]),
    ("doa_figures: README bound is the RMSE times the ratio, not over it", "scripts/doa_figures.py", 'out["bound"].append(reg["rmse_deg"] / reg["bound_ratio"])', 'out["bound"].append(reg["rmse_deg"] * reg["bound_ratio"])', ["doa_figures"]),
    ("my_estimator: position slope fitted against cos instead of sin", "examples/my_estimator.py", "2.0 * np.pi * np.sin(np.radians(angles))", "2.0 * np.pi * np.cos(np.radians(angles))", ["my_estimator"]),
]


def clear_bytecode() -> None:
    """Remove cached bytecode: a same-length mutation restored within the same second can otherwise leave a stale .pyc."""
    for cache in (ROOT / "src").rglob("__pycache__"):
        shutil.rmtree(cache, ignore_errors=True)


def tests_fail(fragments) -> bool:
    files = sorted(str(p) for frag in fragments for p in (ROOT / "tests").glob(f"test_*{frag}*.py"))
    # The tests write UTF-8 (pytest prints characters such as a plus-minus sign), and their output is read as
    # UTF-8, so no reader thread fails on a byte of another code page. Only the exit code decides the verdict.
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "PYTHONIOENCODING": "utf-8"}
    try:
        result = subprocess.run([sys.executable, "-m", "pytest", "-q", "-x", "-p", "no:cacheprovider", *files], cwd=ROOT, capture_output=True, encoding="utf-8", errors="replace", env=env, timeout=TIMEOUT_S)
    except subprocess.TimeoutExpired:
        return True  # a mutation that makes the tests hang is noticed (by the timeout) as surely as one that fails them
    return result.returncode != 0


def mutated_text(original: str, old: str, new: str):
    """original with the first occurrence of old replaced by new, or None if old does not occur.

    A target with a line break is tried with LF line ends first, then with CRLF (a module checked out on
    Windows), and the new text gets the same line ends; every other character stays as it was.
    """
    for ending in ("\n", "\r\n"):
        # The target and its replacement written with this line end.
        old_here = old.replace("\n", ending)
        if old_here in original:
            return original.replace(old_here, new.replace("\n", ending), 1)
    return None


def restore_leftovers() -> None:
    """Undo an interrupted run: a ``*.mutation-backup`` file next to a module means the module may still be mutated."""
    for backup in ROOT.rglob("*.mutation-backup"):
        target = backup.with_name(backup.name[: -len(".mutation-backup")])
        # Bytes, so the module comes back exactly as it was.
        target.write_bytes(backup.read_bytes())
        backup.unlink()
        print(f"restored {target.relative_to(ROOT)} from an interrupted run")


def main() -> int:
    restore_leftovers()
    survivors = []
    for description, rel, old, new, fragments in MUTATIONS:
        path = ROOT / rel
        # The module's exact bytes, restored after the tests; its text is UTF-8 (src/ is ASCII).
        original_bytes = path.read_bytes()
        mutated = mutated_text(original_bytes.decode("utf-8"), old, new)
        if mutated is None:
            print(f"SKIPPED  {description}: target text not found (code changed?)")
            continue
        backup = path.with_name(path.name + ".mutation-backup")
        backup.write_bytes(original_bytes)  # survives a kill; restore_leftovers() uses it on the next start
        clear_bytecode()
        path.write_bytes(mutated.encode("utf-8"))
        try:
            caught = tests_fail(fragments)
        finally:
            path.write_bytes(original_bytes)
            backup.unlink()
            clear_bytecode()
        print(f"{'CAUGHT  ' if caught else 'SURVIVED'} {description}")
        if not caught:
            survivors.append(description)
    print(f"\n{len(MUTATIONS) - len(survivors)} of {len(MUTATIONS)} mutations caught")
    return 1 if survivors else 0


if __name__ == "__main__":
    sys.exit(main())

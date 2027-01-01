# Changelog

## Unreleased

**README and scoring** (2027-01-01, after the finding; no recorded result, setting or limit changed, and no benchmark was run):
- The README is rewritten for a first visit, in under 900 words: the question and its answer in plain words, one figure, three practical results, how to try it, how to test another estimator, the notebooks, links and limits. The glossary, the studies and methods, the pass mark and the results move to `docs/DOA_BENCHMARK.md`; the overview figure, the quick start, the module table, what was wrong in the original notebooks, the scope, the videos and contributing move to `docs/LIBRARY.md`. `pyproject.toml` gets a matching description and keywords.
- New lead figure `docs/figures/d2_readme_two12.8_snr+20.png`, drawn by `scripts/doa_figures.py` from the recorded `d2-v2` analysis: two sources 12.8° apart at 20 dB, the RMSE in degrees against the error scale for MUSIC and maximum likelihood without calibration, calibrated maximum likelihood (5b) and the calibration-limited bound.
- New module `radar_sim.doa_score` (`score-v2`): scores any estimator of (covariance, calibration captures, source count) on the recorded trials of the six gate cells, beside method 5b on the same trials, with the benchmark's metrics. Each trial is rebuilt from the seed and must reproduce recorded numbers to a relative 1e-9, one for each random draw: the true angles, the realized signal, noise and calibration powers, and the calibration-limited bound. Results agree between machines up to rounding. The package holds an extract of the recorded run for those cells (`src/radar_sim/reference/d2-v2/`: eleven columns copied as text; package data in `pyproject.toml`).
- The scorer's first version, `score-v1` (never merged), compared the covariance's SHA-256 digest instead, which needs bit-identical floating point: on Linux with Python 3.13 and NumPy 2.6.0 it stopped at trial 2 of the first condition, and 4 tests failed (`docs/VALIDATION.md` §5d). The benchmark keeps its digest, which compares what the methods of one run received.
- New example `examples/my_estimator.py`: MUSIC with a closed-form gain, phase and position fit from the calibration captures.
- `CITATION.cff`. `LICENSE.md` is unchanged.
- Tests for each part, and 12 more planted bugs (129 in total).

**Docs wording** (2027-01-01): the public documents refer to the author in the third person instead of addressing them, and the gate's first recomputation from the raw CSV files is credited to a separately written script. No result, setting or limit changed.

**Audit fixes B2 to B6 and C1** (2027-01-01, after the D2 main run; `docs/RADAR_SIM_AUDIT.md`, `docs/TRACK_D_D2_AUDIT.md`):
- `cfar.go_so_factor` (B2): when the factor lies above the old bracket 1e-3 to 1e3 (very small windows at low Pfa; SO with one cell per side already below Pfa of about 2e-3), the search continues upward to 1e15, with the integral taken over t = alpha m. Outside that range, and for `n_half < 1` or a `pfa` outside (0, 1), it raises a clear `ValueError`. Inside the old bracket every factor is bit-identical. Tested against Gandhi and Kassam's closed form.
- `rdmap.find_peaks_2d` (B3): stops when the blanking has covered the map, instead of repeating cell (0, 0).
- `array.pick_peaks` (B4): maxima on the two grid ends count. The new keyword `wrap` joins the ends when they are one direction (−90° to +90° at half-wavelength spacing on an ideal array). Interior maxima are unchanged. The README example, notebook 5 and the tests pass `wrap=True`; their results are unchanged, and notebook 5's printed output is identical.
- `array.music_doa_single` (B5): the fine grid stays inside [−90°, 90°] with or without a model, which changes results only within 0.5° of endfire. An ideal model now gives exactly the result of `model=None` (D1 audit A3).
- `waveforms.peak_sidelobe_db` (B6): a clear `ValueError` when the main lobe covers every sample.
- `doa.spectrum_doa` (C1): each refined peak is a local maximum of its window (new `doa.window_peak`). When the window's largest value lies on an open edge, on the slope of a higher peak, the highest local maximum inside the window is taken, or the coarse peak if there is none. Other estimates are bit-identical (600 of 600 in a probe).
- **Benchmark `d2-v3`.** The C1 fix changes D2's methods 1, 2, 4a and 4b, so the diagnostic now writes `d2-v3`, with the settings, cells, columns and checks of `d2-v2`. It has not been run. **The recorded `d2-v2` runs were made before the C1 fix and are kept; D2 was not rerun.** The analysis (`d2-analysis-v3`) reads `d2-v2` and `d2-v3` runs and states C1 as a known limit of `d2-v2` runs only.
- A test against an independent reference for each fix, and 6 more planted bugs (117 in total).
- Still open: audit B1 (circulant clutter), D2 audit C2 (the ML refinement on a ridge) and D1 audit A4 (the spacing check for a model with errors).

**Track D, stage D2 (classical diagnostic): code, tests, quick run, main run and the gate (fails)**, following plan section 5:
- **Main run and gate (2027-01-01).** `data\track_d\d2-v2` was run at commit `360ea34` in 2.31 hours with 6 workers, and every data check passed.
  - **The gate of plan section 6 fails.** Method 5b's RMSE is 0.98 to 1.26 times the calibration-limited bound in the six gate cells, and neither 5b nor the oracle has an outlier there. The gate was recomputed independently from the raw CSV files with the same result. D3 does not start.
  - **New document `docs/TRACK_D_FINDING.md`:** no useful room for ML in the tested conditions. It covers the finding's limits, how to read ratios below 1 and the largest ratio (1.44, a cell without array errors), and three practical results: ML against MUSIC for close sources, the regularized against the plain calibration fit, and the larger error outside the calibrated ±40°.
  - **Docs:** the result is recorded in the plan (status, sections 5.1, 6 and 8), `VALIDATION.md` §5c, `MODEL_AND_LIMITS.md` limit 15, the algorithm document and the commands file. The README gets a short section with two of the run's figures, copied to `docs/figures/`.
- Plan: the settings of section 5.10 frozen before any run (benchmark `d2-v1`, 348 cells of 1,000 trials; `d2-v2` since the change below); a new requirement, checkpoint and resume for long runs (sections 2.2 item 13 and 5.9); every trial records whether each calibration fit converged.
- **Benchmark `d2-v2`** (2026-12-31, before any full run). The `d2-v1` quick run failed its data check "Common random numbers": SciPy's Levenberg-Marquardt solver (`lm`) gave plain calibration fits that depended on what the process had computed before, so cells of one condition got different fits. Changes, with every setting, limit and the gate unchanged:
  - both fits use the trust-region reflective solver (`calibration.SOLVER_METHOD = "trf"`). This also changes the plain fit's results where it is singular; there its position along the null direction is arbitrary. D1's recorded condition numbers do not depend on the solver;
  - the run fits each condition once: 340 checkpointed fit tasks of 50 trials, which the cells then read (`Checkpoint.read`; `run_tasks(other_keys=...)` for a run in two steps). The quick run's estimate fell from about 97 to 12 to 19 CPU-hours (two quick runs; the time depends on the laptop's load);
  - a new data check "Fits repeatable": each fit task fits its first trial again after the rest of its block and needs bit-identical results (column `fits_repeatable`);
  - the manifest records the solver and the trials per fit task; a data-check limit with a pipe (`|c| <= w`) no longer splits its cell of the Markdown tables.
- `scripts/mutation_check.py` restores each module byte for byte. It used to rewrite the line ends, so git listed unchanged files as modified. It now reads the tests' output as UTF-8: a plus-minus sign in pytest's output had raised `UnicodeDecodeError` in its reader thread, though the verdicts, which come from the exit code, were not affected.
- New module `checkpoint`: every finished task kept at once in `<output>.checkpoint/` (temporary file, fsync, rename) with a fingerprint of settings, seed, git commit and versions and no timestamps; refusals of an existing checkpoint without `--resume` and of another fingerprint; damaged task files renamed `.damaged` and measured again; spawned workers with one BLAS thread; one progress line per task with the time left; outputs written to `<output>.partial`, read back, then renamed, and only then the checkpoint deleted.
- New module `doa_diagnostic` (`python -m radar_sim.doa_diagnostic`): Study 1 (threshold, perfect array) and Study 2 (array errors), eight methods, both bounds, common random numbers from `SeedSequence(seed, spawn_key=(study, trial, stream))`, one CSV per cell, `manifest.json`, `report.md` opening with the data checks, and `performance.json` for run times and memory, which are not repeatable. Options `--quick`, `--workers`, `--resume`, `--cells`.
- New module `doa_metrics`: sorted matching, the outlier rule, Wilson intervals, pooled RMSE, bias and ratio to the bound, a count-based paired bootstrap and the threshold SNR.
- New module `doa_analysis` (`python -m radar_sim.doa_analysis`): every metric with its interval, threshold curves, calibration and calibrated-span summaries, the sanity values of plan section 5.8 and the gate of section 6, read only on a full run whose data checks pass; it merges runs of the same experiment and writes `analysis.md` and `analysis.json` only.
- New script `scripts/doa_figures.py`: the two figures of plan section 5.7.
- Tests for all of it, including a run killed partway and resumed, a damaged cell file, a damaged fit file, a wrong fingerprint and two workers, each compared byte for byte with an uninterrupted run; 40 more planted bugs (111 in total, all caught).
- Docs: the D2 section and the long-run rules (WSL with `nohup`, `python3 -u`, keeping the PC awake, spotting a stall, resuming) in `ML_RADAR_COMMANDS.md`; the D2 sections of `ML_RADAR_ALGORITHM_AND_MODEL.md`.
- Audit `docs/TRACK_D_D2_AUDIT.md` (2027-01-01): the tools read against plan sections 5.10 and 6, and the recorded quick run's data rebuilt independently (covariances bit for bit, fits exactly, bounds to 4e-10, estimates by brute force, the report's rates). Four findings, none high, none affecting the gate's method or bounds: `spectrum_doa` can return the edge of its refinement window (C1, 1 of 260 Bartlett estimates); `ml_doa`'s one-angle-at-a-time refinement can stop on a ridge (C2, only with the singular plain fit, in outlier trials); the unit of the fits' error column, now stated (C3); the analysis does not check a cell file's trial order (C4).
- Audit follow-up (2027-01-01, before the main run; no data, setting or limit changed, benchmark `d2-v2` kept): `doa_analysis.load_run` refuses a cell file whose trials are not 0 to T − 1 in order, because the paired bootstrap matches trials by row (C4, with a test and the 111th planted bug); `analysis.md` has a new section "Known limits" that states C1 for methods 1, 2, 4a and 4b; the code comment and docstring on the fits' error column state its unit (C3). C1 and C2 stay open for the pull request with audit B2 to B6. Stop and resume were also tested by hand on another machine at `3cb9b03` (two hard kills, one damaged task file, resumes with other worker counts): all result files byte-identical except `performance.json`.

**Track D, stage D1 (classical estimators and array errors)**, following plan section 4:
- New module `array_model`: an array with complex gain, axial position and reciprocal neighbor-coupling errors, a(θ) = G C a₀(θ; x + δ); derivatives with respect to the angle and the 35 calibration parameters; error draws in a fixed order (section 4.5); the scale-1 prior.
- New module `doa`: multi-source peaks of any spectrum and deterministic maximum-likelihood DOA for 1 to 3 sources. Both find peaks on the ends of the −90° to +90° grid and treat the two ends as one direction when they are (audit B4), and no estimate leaves [−90°, 90°] (audit B5).
- New module `calibration`: calibration captures (−40°, 0°, +40°, 20 dB, 100 snapshots), the plain and the regularized fit, the conditioning report with named null directions, and the calibration-limited bound.
- `array.simulate_snapshots`, `music_spectrum`, `music_doa_single` and `stochastic_crb` accept an optional `model`. Without one, or with an ideal one, every output is bit-identical. With a model, `music_doa_single` clips its fine grid to the field of view; `pick_peaks` and the default `music_doa_single` are unchanged (their B4 and B5 fixes are a later pull request).
- Plan corrections of 2026-12-31 (section 4.6): the stated null direction at zero coupling is exact only without position errors; E‖v̂ − v‖² = 7 s², not 8 s².
- Tests against independent references, including the two-source Slepian-Bangs check of `stochastic_crb` (now permanent); 21 more planted bugs (71 in total, all caught); `scripts/d1_identifiability.py`, a noise-free identifiability probe, with its results in `docs/VALIDATION.md` §5a; `/data/` is ignored by git.
- Audit `docs/TRACK_D_D1_AUDIT.md`: two defects found before the first test run and fixed (the calibration-limited bound used the true array's source powers on the reference model; the maximum-likelihood grid held both coinciding ends), two minor points left open.

**Comments, no code changes**: every module in `src/radar_sim/` now has numpy-style docstrings (purpose, parameters, units) and a comment above nearly every statement. With docstrings removed, each module's syntax tree and code lines equal 0.3.0; all tests and all 50 planted bugs give the same result. Four docstrings that did not match the code are corrected: `simple_features`, `array_gain_db`, `rls_beamformer` and the Welch mode of `estimate_rate_hz`.

**Audit**: `docs/RADAR_SIM_AUDIT.md` checks every data generator against an independent reference and lists the open findings: circulant slow-time clutter (no Doppler leakage; now in `docs/MODEL_AND_LIMITS.md`), the GO/SO factor bracket for very small windows, repeated `(0, 0)` peaks in `find_peaks_2d`, missed peaks on the ends of the angle grid, a fine MUSIC grid that can pass ±90°, and an unclear error from `peak_sidelobe_db` on a fully masked input. No finding changes a recorded result.
**Documentation**: `docs/design_doc/ML_RADAR_DETECTION_PROPOSAL.md`, revision 3 with Amendment 1: the ML plan, focused on Track D after a review (recorded in `docs/design_doc/TRACK_D_REVIEW_BRIEF.md`) and its amendment (recorded in the plan's Appendix A). It sets out the phases in order. Stage D1 adds maximum-likelihood DOA, an array model, an array-error model, classical calibration with a plain and a regularized fit, and a calibration-limited bound. Stage D2 is a classical diagnostic with frozen settings. A gate then decides whether a learned DOA estimator has any room over calibrated maximum likelihood, measured against the calibration-limited bound and the oracle's outlier rate. No model is trained before that gate. New companion documents: `ML_RADAR_ALGORITHM_AND_MODEL.md` (the models and algorithms) and `ML_RADAR_COMMANDS.md` (the run commands). The other tracks of revision 2, ML-assisted selection of clutter-processing and CFAR profiles and a learned detector against CFAR, moved unchanged to `docs/design_doc/DEFERRED_TRACKS.md`. Nothing in the plan is implemented yet.

## 0.3.0

**New module `migration`**: a moving-target simulator with true range walk (fractional per-pulse delays and exact carrier phase), range alignment, velocity and acceleration compensation, the keystone transform (with a Doppler demodulation step for accurate interpolation), a Radon-Fourier style velocity search, parametric autofocus, and the search-step sizes that bound the residual motion phase.

**Notebook 12** (range migration and motion compensation). **Findings about the original**: its range-migration text (theory only) has a phase-only strategy that changes nothing, a "keystone" that is velocity compensation, and an acceleration filter with inconsistent units.

**Tooling**: 10 more planted bugs (50 in total).

## 0.2.0

**New modules**
- `planar`: rectangular arrays (az/el steering with direction cosines, weights and separable tapers, patterns evaluated through the separable structure, `planar_array_factor` compatible with the original's working definition, array gain, 2-D MUSIC and peak picking).
- `adaptive_bf`: `lms_beamformer` (LMS and NLMS), `frost_beamformer` (constrained LMS), `rls_beamformer`, plus `wiener_weights`, `output_sinr_db`, `lms_mode_time_constants`, `misadjustment_lms` and a reference-scenario generator.

**Notebooks**: 10 (planar arrays) and 11 (the LMS beamformer: why the original did not converge, and the fixes).

**Findings about the original**: the LMS beamformer cancels the target and never converges (40 seeds); `planar_array_factor` is defined twice and the shadowed first copy is mirrored.

**Tooling**: 10 new planted bugs in `scripts/mutation_check.py` (40 in total); a golden file from the original planar function.

## 0.1.0

First tested release, refactored from the two original notebooks.

**Package `radar_sim`**: `radar_eq`, `waveforms`, `rdmap`, `cfar`, `array`, `stap`, `tdoa`, `iq`, `vitals`, `synthetic`.

**Notebooks**: nine executed tutorials (radar equation, pulse compression, pulse-Doppler and clutter, CFAR, array processing and DOA, adaptive beamforming and STAP, TDoA, IQ imbalance and vital signs, machine learning on synthetic images).

**Documentation**: validation (with the defects found in the original notebooks), model and limits, provenance and licensing questions, migration guide, and a verbatim archive of the original notebooks' explanatory text.

**Tooling**: `scripts/mutation_check.py` (30 planted bugs), CI workflow, overview figure script.

**Moved**: the original notebooks are kept unmodified in `legacy/`.

# Track D review brief (2026-12-30)

This review of revision 2 of
[`ML_RADAR_DETECTION_PROPOSAL.md`](ML_RADAR_DETECTION_PROPOSAL.md) arrived on
2026-12-30. It is recorded here verbatim, with its headings moved down one
level. Revision 3 of the plan implements it. Where the plan and this brief
disagree, this brief wins. Its section numbers refer to revision 2, whose
Tracks A, B and C are now in [`DEFERRED_TRACKS.md`](DEFERRED_TRACKS.md).

**Amendment 1** (2026-12-30) changes this brief. It is recorded in Appendix
A of the [plan](ML_RADAR_DETECTION_PROPOSAL.md). Where the amendment and this
brief differ, the amendment wins.

---

## Task: Track D (DOA estimation), stages D1 and D2 only

### Goal
Find out whether a learned DOA estimator has any real room to improve on the
strongest classical method when the array has errors. Do NOT train any model
in this task. Stop after D2 and report.

### Read first
- docs/design_doc/ML_RADAR_DETECTION_PROPOSAL.md (section 11)
- src/radar_sim/array.py, tests/test_array.py, docs/VALIDATION.md,
  scripts/mutation_check.py
If this brief and the proposal disagree, follow this brief.

### Out of scope
Tracks A, B and C; neural networks; CNNs; planar arrays; README headline
changes; license changes; new runtime dependencies (keep NumPy and SciPy).

### Working rules
- One branch and one PR per step below. Do not merge or push to main.
- New simulator terms are off by default. With all of them off, outputs must be
  bit-identical to today's `array` functions, and a test must prove it.
- Test every new function against an independent reference (closed form, brute
  force or a second implementation), and add a planted bug for it in
  scripts/mutation_check.py.
- Search the full field of view (-90 to +90 degrees) with every method. Never
  restrict the search to a window around the truth.
- Use named, reproducible random streams. Give all methods the same data.
- Every experiment tool has a `--quick` mode, refuses to overwrite an existing
  output directory, and writes manifest.json (version, git commit, command,
  seeds, settings) plus report.md. Run only `--quick` yourself; give me the
  command for the full run and its estimated time.
- Report negative results plainly. Do not change limits after seeing results.

### PR 0: focus the proposal
- Make Track D the active plan. Move Tracks A, B and C, unchanged, to
  docs/design_doc/DEFERRED_TRACKS.md and fix the links.
- Replace the Track D gates and stages with the ones in this brief.

### PR 1 (D1): classical estimators and array errors
1. Maximum-likelihood DOA for 1 to 3 sources (known count):
   - maximize trace(P_A R), where P_A projects onto the steering vectors;
   - global coarse search, then local refinement (alternating projection is
     fine for 3 sources);
   - accept an arbitrary array model, not only the ideal one.
   Tests: agrees with a brute-force grid search; for one source, matches the
   Bartlett peak; for one source at high SNR, RMSE is close to
   `stochastic_crb`; handles two coherent sources.
2. Let MUSIC accept the same arbitrary array model. The default is unchanged.
3. Array-error model, per element: gain +/-1 dB, phase +/-10 degrees, position
   +/-0.05 wavelength, coupling between neighbors up to -15 dB. Each can be
   switched on separately, with one scale factor (0, 0.5, 1, 2).
4. Classical calibration: least-squares fit of the array-error parameters
   from calibration data.
   - Calibration data: one source at known angles -40, 0 and +40 degrees,
     20 dB SNR, 100 snapshots each. This is the ONLY calibration information
     any method may use, now or later.
   - Use element 0 as the gain, phase and position reference.
   - Report the conditioning of the fit and which parameters cannot be
     separated. Do not hide this with a default.
   Tests: recovers known errors from noise-free data wherever they are
   identifiable.

### PR 2 (D2): classical diagnostic
Fix all settings and limits in the proposal and commit them BEFORE running.

Setup: 8 elements, half-wavelength spacing, known source count.

Methods:
1. Bartlett
2. MUSIC, with forward-backward averaging; add spatial smoothing for
   coherent sources
3. Maximum likelihood, ideal array model
4. Calibrated MUSIC
5. Calibrated maximum likelihood
6. Oracle: maximum likelihood given the true array (simulation only)
Also show the stochastic Cramer-Rao bound for the true array.

Report two separate studies:
- Study 1, threshold (perfect array): SNR -20 to +20 dB in 2 dB steps;
  20 and 200 snapshots; one source, and two sources 6.4 and 12.8 degrees apart.
- Study 2, array errors: each error type alone and all together, at every
  scale; SNR 0, 10 and 20 dB; 100 snapshots; one source, and two sources 12.8
  degrees apart. Draw new array errors for every trial.

Metrics, with 95% intervals:
- outlier rate: any source error above 6.4 degrees (half the beamwidth), or
  too few peaks found;
- threshold SNR: lowest SNR from which the outlier rate stays below 5%;
- RMSE of the non-outlier trials, and its ratio to the oracle's;
- bias, runtime per estimate and peak memory.

Figures:
1. outlier rate against SNR (Study 1);
2. RMSE relative to the oracle against array-error scale (Study 2).

Sanity check from a rough earlier probe (400 trials, 2 dB steps, equal-power
sources): two sources 6.4 degrees apart with 20 snapshots gave a threshold of
about +10 dB for MUSIC and -2 dB for maximum likelihood. Uncalibrated MUSIC
with array errors was about 5.6 times the bound at 10 dB. If you get something
very different, find out why; do not tune toward these numbers.

### Decision gate after D2
There is room for ML only if calibrated maximum likelihood, in at least one
array-error condition at scale 1, has either:
- RMSE at least 1.5 times the oracle's, with the lower 95% limit above 1.2; or
- an outlier rate at least 5 percentage points above the oracle's, with the
  95% interval of the difference excluding zero.
Decide this on the full run, not on `--quick`.

- Gate fails: recommend stopping, and draft the finding "calibration plus
  maximum likelihood is enough".
- Gate passes: name the conditions with room and propose a D3 plan. Do not
  start it without my approval.

### D3, for context only (do not implement)
One small MLP that estimates the array-error parameters from the same
calibration data, followed by classical DOA. It would be compared with one
direct covariance MLP and all methods above, on unseen array errors and a
different angle distribution.

### Report back after each PR
1. What changed, and the test and mutation-check results
2. Anything that contradicts this brief or the proposal
3. The exact full-run command and estimated time (PR 2)
4. Gate result and recommendation (after I send you the full-run output)

Start with PR 0 and show it to me before PR 1.

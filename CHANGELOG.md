# Changelog

## Unreleased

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

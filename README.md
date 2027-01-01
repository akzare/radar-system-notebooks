# Radar System Notebooks

[![tests](https://github.com/akzare/radar-system-notebooks/actions/workflows/tests.yml/badge.svg)](https://github.com/akzare/radar-system-notebooks/actions/workflows/tests.yml)

**Tested radar signal processing, explained in twelve executed notebooks.** From the radar equation and pulse compression through range-Doppler processing, CFAR detection, direction-of-arrival estimation, planar arrays, adaptive beamforming (MVDR, LMS, RLS), space-time adaptive processing (STAP) and range-migration compensation (keystone, Radon-Fourier search, autofocus), to TDoA localization, IQ imbalance and contactless vital signs. Every algorithm is checked against theory, a Monte Carlo experiment or an independent reference, and each notebook says what its model leaves out.

![Correct versus original range-Doppler processing, CFAR false alarms, DOA estimators, STAP notch, TDoA accuracy](docs/figures/overview.png)

*Top left: the range-Doppler map with correct processing; next to it, the original notebooks' matched-filter recipe, which smears each target over all ranges. Top right: false alarms at a design rate of 10⁻³ (the original CFAR flagged 97 % of noise cells). Bottom: DOA estimators resolving two sources 4° apart, the STAP clutter notch, and TDoA accuracy reaching the Cramér-Rao bound. Reproduce with `python examples/overview_figure.py`.*

## Start here

| # | Notebook | You learn |
|---|---|---|
| 1 | [Radar equation and resolution](notebooks/01_radar_equation_and_resolution.ipynb) | range, noise, resolution and ambiguity trade-offs; the original range calculations were wrong in three ways |
| 2 | [Pulse compression](notebooks/02_pulse_compression.ipynb) | why the matched filter must *correlate*; sidelobes and weighting; sampling versus bandwidth |
| 3 | [Pulse-Doppler and clutter](notebooks/03_pulse_doppler_and_clutter.ipynb) | a correct range-Doppler map; MTI cancellers and blind speeds; why an adaptive predictor cancels targets too |
| 4 | [CFAR detection](notebooks/04_cfar_detection.ipynb) | the threshold factor, four CFAR variants verified by Monte Carlo, masking and clutter edges, Pd versus SNR |
| 5 | [Array processing and DOA](notebooks/05_array_processing_and_doa.ipynb) | beam steering convention, beamwidth, Bartlett / MVDR / MUSIC, the Cramér-Rao bound, coherent sources |
| 6 | [Adaptive beamforming and STAP](notebooks/06_adaptive_beamforming_and_stap.ipynb) | nulling a jammer, signal self-nulling and diagonal loading, the clutter ridge, SINR loss, training-data cost |
| 7 | [TDoA localization](notebooks/07_tdoa_localization.ipynb) | Chan versus maximum likelihood versus the original; degenerate geometry; GDOP |
| 8 | [IQ imbalance and vital signs](notebooks/08_iq_imbalance_and_vital_signs.ipynb) | image-rejection ratio, blind compensation, phase-to-displacement, breathing and heart rate |
| 9 | [Machine learning on synthetic images](notebooks/09_ml_on_synthetic_radar_images.ipynb) | what accuracy on synthetic data does and does not prove |
| 10 | [Planar arrays](notebooks/10_planar_arrays.ipynb) | az/el steering and direction cosines, scan broadening, tapers, grating lobes, 2-D MUSIC; the original defined its planar function twice |
| 11 | [The LMS beamformer](notebooks/11_lms_adaptive_beamforming.ipynb) | why the original LMS cancelled the target and never converged (eigenvalue spread), and RLS, Frost and step-size trade-offs as the fixes |
| 12 | [Range migration and motion compensation](notebooks/12_range_migration_and_motion_compensation.ipynb) | when a moving target walks across range cells, why phase-only compensation changes nothing, the keystone transform, a Radon-Fourier search beyond the unambiguous velocity, acceleration, autofocus |

## Quick start

```bash
git clone https://github.com/akzare/radar-system-notebooks.git
cd radar-system-notebooks
python -m pip install -e ".[dev,notebooks]"
python -m pytest -q                    # unit tests and notebook execution
python scripts/mutation_check.py       # plants 117 bugs and checks the tests notice
python examples/overview_figure.py     # regenerate the figure above
```

```python
import numpy as np
from radar_sim import array as ar

r = ar.sample_covariance(ar.simulate_snapshots(8, 0.5, [10.0, 14.0], [100.0, 100.0], 1.0, 100))
angles = np.linspace(-90, 90, 3601)
print(ar.pick_peaks(ar.music_spectrum(r, 0.5, angles, 2), angles, 2, wrap=True))   # two sources 4 degrees apart; wrap: at d = 0.5, -90 and +90 are one direction
```

## Modules (`src/radar_sim/`)

| Module | What it does |
|---|---|
| `radar_eq` | radar equation, thermal noise, resolution, ambiguity, Doppler, FMCW (explicit units, no hidden conversions) |
| `waveforms` | LFM chirp, correct matched filter, sidelobe and width measurements, windows |
| `rdmap` | pulse-Doppler simulation, range-Doppler maps, clutter, pulse cancellers, blind speeds, NLMS canceller |
| `cfar` | cell-averaging, greatest-of, smallest-of, ordered-statistic and 2-D CFAR; Pd formulas |
| `array` | ULA steering and patterns, Bartlett / MVDR / MUSIC, smoothing, Cramér-Rao bound; optional array model with errors |
| `array_model` | array with gain, phase, position and reciprocal coupling errors; error draws and their scale-1 prior (Track D) |
| `doa` | multi-source spectrum peaks and deterministic maximum-likelihood DOA, with correct grid ends (Track D) |
| `calibration` | calibration from three known sources: plain and regularized fits, conditioning report, calibration-limited bound (Track D) |
| `doa_diagnostic` | the stage D2 diagnostic, `python -m radar_sim.doa_diagnostic`: eight DOA methods and both bounds in 348 frozen cells, the calibration fits once per condition, data checks, resumable runs (Track D) |
| `doa_metrics` | matching, outliers, Wilson intervals, pooled RMSE and bound ratios, the paired bootstrap, threshold SNR (Track D) |
| `doa_analysis` | the D2 analysis and its gate, `python -m radar_sim.doa_analysis`; figures with `scripts/doa_figures.py` (Track D) |
| `checkpoint` | checkpoint and resume for long runs: a fingerprint, atomic task files, damaged files measured again, worker processes with one BLAS thread, checked publishing |
| `planar` | rectangular arrays: steering, weights and tapers, patterns, direction cosines, 2-D MUSIC |
| `adaptive_bf` | LMS / NLMS, Frost's constrained LMS and RLS beamformers; Wiener solution, SINR, convergence and misadjustment theory |
| `migration` | moving-target simulator with true range walk, range alignment and velocity/acceleration compensation, keystone transform, Radon-Fourier search, autofocus |
| `stap` | space-time steering, clutter covariance, optimal and SMI weights, Brennan and RMB rules |
| `tdoa` | Chan and maximum-likelihood TDoA, Cramér-Rao bound, GDOP |
| `iq` | IQ imbalance model, image-rejection ratio, blind compensation, EVM |
| `vitals` | phase-to-displacement, breathing and heart-rate estimation |
| `synthetic` | the original notebook's synthetic image generator (non-physical, seeded) |

## What was wrong in the original notebooks

Running the original notebooks (preserved in [`legacy/`](legacy/)) turned up a matched filter that does not compress, a Doppler phase that places every target at zero Doppler, a CFAR threshold 500 times too low, a "maximum range" of about one metre that grows with the required SNR, noise that grows as bandwidth to the tenth power, a linear-array factor that steers to the mirror angle (and a duplicated, shadowed planar definition that does), an LMS beamformer that cancels the target instead of converging, a TDoA solution that is wrong even without noise, a "STAP" that does not adapt, range-migration "strategies" whose first one changes nothing and whose keystone is not a keystone, and machine-learning results on trivially separable synthetic data. Each is reproduced, explained and fixed in the notebooks; the evidence is in [`docs/VALIDATION.md`](docs/VALIDATION.md).

## Machine learning for DOA with array errors (Track D)

Track D asked whether a learned direction-of-arrival estimator has room to improve on maximum likelihood with a calibrated array model, when the array has gain, phase, position and coupling errors. It found **no useful room for ML in the tested conditions**. With every error type on at scale 1, calibrated maximum likelihood stayed within 1.26 times the calibration-limited bound and had no outliers, so the gate fixed before the run failed, and no model was trained. The finding holds only for this simulator: an 8-element line array, a known source count, uncorrelated sources, 100 snapshots, and errors whose ranges the calibration knows. Details: [`docs/TRACK_D_FINDING.md`](docs/TRACK_D_FINDING.md).

![Study 1: outlier rate against SNR for eight DOA methods, perfect array, 20 snapshots](docs/figures/d2_outlier_rate_k020.png)

![Study 2: RMSE over the oracle's and over the calibration-limited bound against the array-error scale, two sources 12.8 degrees apart](docs/figures/d2_rmse_ratio_two12.8.png)

*Top: on a perfect array, maximum likelihood resolves two sources 6.4° apart at about 10 dB lower SNR than MUSIC. Bottom: with array errors, calibrated maximum likelihood (5b, purple) stays close to the calibration-limited bound at every error scale, below the gate's dashed 1.5.*

## Scope

An educational, signal-processing-level model: idealized waveforms, point targets, Gaussian noise, calibrated arrays, line-of-sight propagation. No measured data is used. The vital-sign code is a signal-processing study, not a medical device. Limits per module: [`docs/MODEL_AND_LIMITS.md`](docs/MODEL_AND_LIMITS.md).

## Documentation

* [`docs/VALIDATION.md`](docs/VALIDATION.md): how the results are checked, and the defects found in the originals and in this package's first versions
* [`docs/RADAR_SIM_AUDIT.md`](docs/RADAR_SIM_AUDIT.md): line-by-line audit of the package and its data generators, with its findings (B2 to B6 fixed on 2027-01-01, B1 open)
* [`docs/TRACK_D_FINDING.md`](docs/TRACK_D_FINDING.md): the Track D result, no useful room for ML in the tested conditions, with its limits
* [`docs/TRACK_D_D1_AUDIT.md`](docs/TRACK_D_D1_AUDIT.md) and [`docs/TRACK_D_D2_AUDIT.md`](docs/TRACK_D_D2_AUDIT.md): the audits of Track D's stages D1 and D2, the second with the quick run's data rebuilt independently
* [`docs/MODEL_AND_LIMITS.md`](docs/MODEL_AND_LIMITS.md): assumptions and what is not modeled
* [`docs/design_doc/ML_RADAR_DETECTION_PROPOSAL.md`](docs/design_doc/ML_RADAR_DETECTION_PROPOSAL.md): ML plan, Track D: classical DOA stages D1 and D2, then a gate that decides whether a learned DOA estimator has any room over maximum likelihood with a calibrated array model (simulator-only; D1 and D2 are done, and the gate failed on 2027-01-01, so D3 does not start). Tracks A–C, ML-assisted selection of clutter-processing and CFAR profiles and a learned detector versus CFAR, are parked in [`docs/design_doc/DEFERRED_TRACKS.md`](docs/design_doc/DEFERRED_TRACKS.md)
* [`docs/design_doc/ML_RADAR_ALGORITHM_AND_MODEL.md`](docs/design_doc/ML_RADAR_ALGORITHM_AND_MODEL.md): the models and algorithms of Track D, in plain words and equations
* [`docs/design_doc/ML_RADAR_COMMANDS.md`](docs/design_doc/ML_RADAR_COMMANDS.md): the commands for the ML plan's runs, one section per stage
* [`docs/MIGRATION_GUIDE.md`](docs/MIGRATION_GUIDE.md): where each original cell went
* [`docs/legacy_notes.md`](docs/legacy_notes.md): all explanatory text of the original notebooks, verbatim
* [`docs/PROVENANCE.md`](docs/PROVENANCE.md): sources, licensing questions, how the refactor was produced

## Videos

Two overview videos accompany the original notebooks: <https://youtu.be/StjCmLtC9pQ> and <https://youtu.be/z3x2vxzRtR4>. They predate the corrections listed above.

## Contributing

Issues and pull requests are welcome. New functions should come with a test against an independent reference (closed form, brute force or a second implementation), and a line in `scripts/mutation_check.py` so the test is shown to be able to fail.

## License

See [`LICENSE.md`](LICENSE.md).

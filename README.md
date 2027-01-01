# Radar System Notebooks: tested radar DSP and a benchmark for machine learning

[![tests](https://github.com/akzare/radar-system-notebooks/actions/workflows/tests.yml/badge.svg)](https://github.com/akzare/radar-system-notebooks/actions/workflows/tests.yml)
[![Python 3.10 | 3.12](https://img.shields.io/badge/python-3.10%20%7C%203.12-blue.svg)](pyproject.toml)

**Can a learned direction-of-arrival (DOA) estimator beat maximum likelihood when the antenna array has errors?**

This repository is an open radar simulator and benchmark that tests this question with repeatable numbers and 95 % intervals. It grades every estimate against known limits: the Cramér-Rao bound, a calibration-limited bound, and an oracle that knows the true array. It also contains a tested radar signal-processing library with twelve executed notebooks.

![Study 2: RMSE over the oracle's and over the calibration-limited bound against the array-error scale, two sources 12.8 degrees apart](docs/figures/d2_rmse_ratio_two12.8.png)

*Two sources 12.8° apart, 100 snapshots, 1,000 trials per point, against the size of the array errors (0: a perfect array; 1: the error ranges the calibration assumes; 2: twice those ranges). Left: each method's RMSE over the oracle's. Right: over the calibration-limited bound. Calibrated maximum likelihood (5b, purple) stays within 1.41 times the bound at every error scale and SNR, below the gate's 1.5 (dashed). In the legends, ML means maximum likelihood.*

**Result: no useful room for machine learning in the tested conditions.** With every error type on at scale 1, maximum likelihood with a calibrated array model came within 0.98 to 1.26 times the calibration-limited bound in all six gate cells, with no outliers. The pass mark, fixed before the run, was 1.5 times the bound or 5 percentage points more outliers than the oracle. So no model was trained. The finding holds for this simulator only: an 8-element line array, a known source count, uncorrelated sources, 100 snapshots, and errors whose ranges the calibration knows. It says nothing about other errors or about real hardware. Details: [`docs/TRACK_D_FINDING.md`](docs/TRACK_D_FINDING.md).

**Who it is for:** radar and array-processing engineers who want to know where machine learning really helps, machine-learning researchers who want a test bed with a known ceiling, and students who want to see radar processing done and checked step by step.

## The question in one minute

An antenna array finds the direction of a source from the phase differences between its elements. It is only as good as its model of the array: in a real array, each element's gain, phase and position are slightly off, and neighboring elements couple. An estimator that assumes a perfect array then points the wrong way.

The classical answer is **calibration**: record a few sources at known directions, fit the errors, and use the fitted model in the best classical estimator, **maximum likelihood**. A learned estimator, trained on many simulated snapshots, is a popular alternative. Before training one, this benchmark measures how much room is left: how far calibrated maximum likelihood is from the bounds and from an oracle that knows the true array.

```mermaid
flowchart LR
    A["Array with gain, phase,<br/>position and coupling errors"] --> C["Calibrate from three<br/>known sources at<br/>−40°, 0° and +40°"]
    C --> E["Estimate the directions:<br/>Bartlett, MUSIC,<br/>maximum likelihood"]
    E --> B["Grade against the<br/>bounds and the oracle"]
    B --> G{"Room left?<br/>Pass mark fixed<br/>before the run"}
    G -- yes --> L["Classical joint estimation<br/>first, then a learned<br/>estimator"]
    G -- no --> S["Classical is enough:<br/>no model is trained"]
```

## Words you will see

| Word | Meaning |
|---|---|
| DOA | Direction of arrival: a source's angle from broadside, from −90° to +90° |
| Snapshot | One sample of all 8 elements at the same time. Each estimate uses 100 (20 or 200 in Study 1) |
| SNR | Signal-to-noise ratio per source and element, in dB |
| Array errors | At scale 1: gain within ±1 dB, phase within ±10°, position within ±0.05 wavelength, and coupling between neighbors up to −15 dB |
| Scale | Multiplies every error range: 0 is a perfect array, 2 doubles the ranges |
| Calibration fit | The errors estimated from the three calibration recordings: plain least squares, or regularized with the scale-1 ranges as its prior |
| Bartlett, MUSIC | Classical spectrum methods: scan a beam, or use the noise subspace of the covariance |
| Maximum likelihood (ML) | Fits all source directions to the data at once. In the figures, ML means maximum likelihood, not machine learning |
| Oracle | Maximum likelihood with the true array, which only a simulation knows: the ceiling |
| Cramér-Rao bound | The smallest error variance that an unbiased estimator can reach when the array is known |
| Calibration-limited bound | A Cramér-Rao-type bound for an array known only through its three calibration recordings |
| RMSE | Root-mean-square error of the directions, in degrees, over the trials without outliers |
| Outlier | A trial in which a source's error exceeds 6.4° (half the beamwidth), or the method finds too few peaks |
| Gate | A pass-or-fail check, fixed before a run |
| Cell | One test condition, run for 1,000 trials |

## The benchmark

Two studies, 348 frozen cells of 1,000 trials each (seed 20261231). Trial t uses the same random draws in every cell, and all methods process the same snapshots, so differences come from the conditions and the methods, not from luck.

| Study | What varies | Cells |
|---|---|---|
| 1: threshold, perfect array | SNR −20 to +20 dB in 2 dB steps; 20 or 200 snapshots; one source, or two sources 6.4° or 12.8° apart; centers within ±2° or ±60° | 252 |
| 2: array errors | Gain, phase, position, coupling or all errors, at scale 0.5, 1 or 2, plus a perfect array; SNR 0, 10 and 20 dB; one source, or two sources 12.8° apart; 100 snapshots | 96 |

| Method | Estimator | Array model |
|---|---|---|
| 1 | Bartlett | Ideal |
| 2 | MUSIC | Ideal |
| 3 | Maximum likelihood | Ideal |
| 4a, 4b | MUSIC | Calibrated: plain fit, regularized fit |
| 5a, 5b | Maximum likelihood | Calibrated: plain fit, regularized fit. **5b is the classical side of the gate** |
| 6 | Oracle: maximum likelihood | True array |

The gate reads six cells of Study 2: every error type on at scale 1, SNR 0, 10 and 20 dB, one source or two. A cell has room for a learned estimator if method 5b's RMSE is at least 1.5 times the calibration-limited bound (with the lower 95 % limit above 1.2), or if 5b has at least 5 percentage points more outliers than the oracle (with the interval above 0).

## Results

| Gate cell | 5b RMSE / bound [95 %] | Outliers, 5b | Outliers, oracle | Room |
|---|---|---|---|---|
| One source, 0 dB | 1.02 [0.97, 1.08] | 0 | 0 | no |
| One source, 10 dB | 1.04 [0.99, 1.10] | 0 | 0 | no |
| One source, 20 dB | 1.13 [1.07, 1.20] | 0 | 0 | no |
| Two sources 12.8° apart, 0 dB | 0.98 [0.94, 1.03] | 0 | 0 | no |
| Two sources 12.8° apart, 10 dB | 1.04 [1.00, 1.09] | 0 | 0 | no |
| Two sources 12.8° apart, 20 dB | 1.26 [1.19, 1.33] | 0 | 0 | no |

What this shows:

- **The gate fails in every cell.** Even the highest upper limit, 1.33, is below the 1.5 that the point value would need. Ratios below 1 do not beat the bound: the bound is approximate, and their intervals include 1.
- **The result was checked.** All ten data checks of the full run pass. Two separately written scripts, one of them without the package, recomputed the gate from the raw CSV files and agree. The quick run's cells equal the first 10 trials of the full run, byte for byte.
- **Maximum likelihood resolves close sources at lower SNR than MUSIC.** On a perfect array, with two sources 6.4° apart (half the beamwidth), maximum likelihood reaches the 5 % outlier threshold at 8 to 12 dB lower SNR than MUSIC; with two sources 12.8° apart, at 2 to 4 dB lower.
- **Use the regularized calibration fit.** Without coupling errors, the plain least-squares fit is nearly singular: maximum likelihood with it had up to 18 % outliers and 2 to 46 times the bound. The regularized fit converged in all 17,000 fits, and maximum likelihood with it had no outlier in any of the 96 Study 2 cells.
- **Errors grow outside the calibrated span.** When a source lies outside ±40°, beyond the outer calibration sources, the RMSE of 5b is 1.5 to 3.0 times as large as when every source lies inside.

![Study 1: outlier rate against SNR for eight DOA methods, perfect array, 20 snapshots](docs/figures/d2_outlier_rate_k020.png)

*Study 1, perfect array, 20 snapshots: the outlier rate against SNR. For two sources 6.4° apart, MUSIC (2) needs about 10 dB more SNR than maximum likelihood (3 ML, which 5b and the oracle follow almost exactly).*

Notebook 9 looks at machine learning from another side: on the original notebooks' synthetic radar images, three hand-made features reach about 97 % held-out accuracy, so a deep network's high score on that data proves little.

## What makes this project different

- **The ceiling is known.** Every estimate is graded against the Cramér-Rao bound, the calibration-limited bound and the oracle, so "better" has a limit.
- **Classical first, machine learning only where there is room.** A learned model is planned only if the best classical method misses the ceiling by a margin fixed before the run.
- **Honest tests.** Pass marks are fixed before the results, and failed ideas are reported. Every algorithm is checked against theory, a Monte Carlo experiment or an independent reference, and the tests catch all 117 planted bugs. The code and the data it generates were audited line by line.
- **Repeatable.** Every random number in the benchmark comes from a seeded stream, and long runs save each finished task and resume with identical results.
- **Readable code.** The package is commented statement by statement and tested on Python 3.10 and 3.12, with NumPy and SciPy only.

## Try it

From the repository root, with Python 3.10 or newer:

```bash
python -m pip install -e ".[dev,notebooks]"
python -m radar_sim.doa_diagnostic --quick --output data/track_d/quick      # about a minute: checks that everything works
python -m radar_sim.doa_diagnostic --workers 6 --output data/track_d/full   # the benchmark: 2 to 3 hours with 6 workers
python -m radar_sim.doa_analysis data/track_d/full                          # the gate and all tables, in analysis.md
python scripts/doa_figures.py data/track_d/full/analysis.json --output data/track_d/full-figures
```

- Each run writes to a new folder and refuses to overwrite one. Start with its `report.md`. A stopped run continues with `--resume`.
- The results above come from benchmark `d2-v2`. The current code writes `d2-v3`, which changes how methods 1, 2, 4a and 4b refine a spectrum peak (audit C1); it has not been run. The gate's method 5b, the oracle and the bounds are unchanged.
- Every command, for Windows PowerShell and for Linux: [`ML_RADAR_COMMANDS.md`](docs/design_doc/ML_RADAR_COMMANDS.md).

## Learn more

| Document | What it explains |
|---|---|
| [Finding](docs/TRACK_D_FINDING.md) | The result, what it covers, how to read the ratios, and three practical results |
| [Plan](docs/design_doc/ML_RADAR_DETECTION_PROPOSAL.md) | The question, the stages, the gate and the status |
| [Algorithms and models](docs/design_doc/ML_RADAR_ALGORITHM_AND_MODEL.md) | The array model, calibration, estimators and bounds, in plain words and equations |
| [Commands](docs/design_doc/ML_RADAR_COMMANDS.md) | Every run, one section per stage |
| [D1 audit](docs/TRACK_D_D1_AUDIT.md), [D2 audit](docs/TRACK_D_D2_AUDIT.md) | The line-by-line audits of both stages, the second with the quick run's data rebuilt independently |
| [Deferred tracks](docs/design_doc/DEFERRED_TRACKS.md) | Tracks A to C, written up but not started: machine-learning selection of clutter-processing and CFAR profiles, and a learned detector against CFAR |

## The radar DSP library and notebooks

The package `radar_sim` is also a general radar signal-processing library: from the radar equation and pulse compression through range-Doppler processing, CFAR detection, direction-of-arrival estimation, planar arrays, adaptive beamforming (MVDR, LMS, RLS), space-time adaptive processing (STAP) and range-migration compensation (keystone, Radon-Fourier search, autofocus), to TDoA localization, IQ imbalance and contactless vital signs. Every algorithm is checked against theory, a Monte Carlo experiment or an independent reference, and each notebook says what its model leaves out.

![Correct versus original range-Doppler processing, CFAR false alarms, DOA estimators, STAP notch, TDoA accuracy](docs/figures/overview.png)

*Top left: the range-Doppler map with correct processing; next to it, the original notebooks' matched-filter recipe, which smears each target over all ranges. Top right: false alarms at a design rate of 10⁻³ (the original CFAR flagged 97 % of noise cells). Bottom: DOA estimators resolving two sources 4° apart, the STAP clutter notch, and TDoA accuracy reaching the Cramér-Rao bound. Reproduce with `python examples/overview_figure.py`.*

### Start here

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

### Quick start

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

### Modules (`src/radar_sim/`)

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

### What was wrong in the original notebooks

Running the original notebooks (preserved in [`legacy/`](legacy/)) turned up a matched filter that does not compress, a Doppler phase that places every target at zero Doppler, a CFAR threshold 500 times too low, a "maximum range" of about one metre that grows with the required SNR, noise that grows as bandwidth to the tenth power, a linear-array factor that steers to the mirror angle (and a duplicated, shadowed planar definition that does), an LMS beamformer that cancels the target instead of converging, a TDoA solution that is wrong even without noise, a "STAP" that does not adapt, range-migration "strategies" whose first one changes nothing and whose keystone is not a keystone, and machine-learning results on trivially separable synthetic data. Each is reproduced, explained and fixed in the notebooks; the evidence is in [`docs/VALIDATION.md`](docs/VALIDATION.md).

### Scope

An educational, signal-processing-level model: idealized waveforms, point targets, Gaussian noise, calibrated arrays (Track D adds array errors and their calibration), line-of-sight propagation. No measured data is used. The vital-sign code is a signal-processing study, not a medical device. Limits per module: [`docs/MODEL_AND_LIMITS.md`](docs/MODEL_AND_LIMITS.md).

### Documentation

* [`docs/VALIDATION.md`](docs/VALIDATION.md): how the results are checked, and the defects found in the originals and in this package's first versions
* [`docs/RADAR_SIM_AUDIT.md`](docs/RADAR_SIM_AUDIT.md): line-by-line audit of the package and its data generators, with its findings (B2 to B6 fixed on 2027-01-01, B1 open)
* [`docs/MODEL_AND_LIMITS.md`](docs/MODEL_AND_LIMITS.md): assumptions and what is not modeled
* [`docs/MIGRATION_GUIDE.md`](docs/MIGRATION_GUIDE.md): where each original cell went
* [`docs/legacy_notes.md`](docs/legacy_notes.md): all explanatory text of the original notebooks, verbatim
* [`docs/PROVENANCE.md`](docs/PROVENANCE.md): sources, licensing questions, how the refactor was produced
* The Track D documents are listed under [Learn more](#learn-more).

## Videos

Two overview videos accompany the original notebooks: <https://youtu.be/StjCmLtC9pQ> and <https://youtu.be/z3x2vxzRtR4>. They predate the corrections listed above.

## Contributing

Issues and pull requests are welcome, especially new DOA estimators, learned or classical, scored on the same cells and bounds, and measured array data. New functions should come with a test against an independent reference (closed form, brute force or a second implementation), and a line in `scripts/mutation_check.py` so the test is shown to be able to fail.

## License

See [`LICENSE.md`](LICENSE.md).

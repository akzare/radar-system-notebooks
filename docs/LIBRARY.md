# The radar signal-processing library

The package `radar_sim` (in `src/radar_sim/`) is a general radar signal-processing library: from the radar equation and pulse compression through range-Doppler processing, CFAR detection, direction-of-arrival estimation, planar arrays, adaptive beamforming (MVDR, LMS, RLS), space-time adaptive processing (STAP) and range-migration compensation (keystone, Radon-Fourier search, autofocus), to TDoA localization, IQ imbalance and contactless vital signs. Every algorithm is checked against theory, a Monte Carlo experiment or an independent reference, and each notebook says what its model leaves out. The twelve notebooks that teach it are listed in the [README](../README.md#notebooks).

![Correct versus original range-Doppler processing, CFAR false alarms, DOA estimators, STAP notch, TDoA accuracy](figures/overview.png)

*Top left: the range-Doppler map with correct processing; next to it, the original notebooks' matched-filter recipe, which smears each target over all ranges. Top right: false alarms at a design rate of 10⁻³ (the original CFAR flagged 97 % of noise cells). Bottom: DOA estimators resolving two sources 4° apart, the STAP clutter notch, and TDoA accuracy reaching the Cramér-Rao bound. Reproduce with `python examples/overview_figure.py`.*

## Quick start

```bash
git clone https://github.com/akzare/radar-system-notebooks.git
cd radar-system-notebooks
python -m pip install -e ".[dev,notebooks]"
python -m pytest -q                    # unit tests and notebook execution
python scripts/mutation_check.py       # plants 129 bugs and checks the tests notice
python examples/overview_figure.py     # regenerate the figure above
```

```python
import numpy as np
from radar_sim import array as ar

r = ar.sample_covariance(ar.simulate_snapshots(8, 0.5, [10.0, 14.0], [100.0, 100.0], 1.0, 100))
angles = np.linspace(-90, 90, 3601)
print(ar.pick_peaks(ar.music_spectrum(r, 0.5, angles, 2), angles, 2, wrap=True))   # two sources 4 degrees apart; wrap: at d = 0.5, -90 and +90 are one direction
```

## Modules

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
| `doa_score` | scores any DOA estimator on the recorded trials beside calibrated maximum likelihood, with the same-trials check and the benchmark's metrics; holds the reference for six cells (Track D) |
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

Running the original notebooks (preserved in [`legacy/`](../legacy/)) turned up a matched filter that does not compress, a Doppler phase that places every target at zero Doppler, a CFAR threshold 500 times too low, a "maximum range" of about one metre that grows with the required SNR, noise that grows as bandwidth to the tenth power, a linear-array factor that steers to the mirror angle (and a duplicated, shadowed planar definition that does), an LMS beamformer that cancels the target instead of converging, a TDoA solution that is wrong even without noise, a "STAP" that does not adapt, range-migration "strategies" whose first one changes nothing and whose keystone is not a keystone, and machine-learning results on trivially separable synthetic data. Each is reproduced, explained and fixed in the notebooks; the evidence is in [`VALIDATION.md`](VALIDATION.md).

## Scope

An educational, signal-processing-level model: idealized waveforms, point targets, Gaussian noise, calibrated arrays (Track D adds array errors and their calibration), line-of-sight propagation. No measured data is used. The vital-sign code is a signal-processing study, not a medical device. Limits per module: [`MODEL_AND_LIMITS.md`](MODEL_AND_LIMITS.md).

## Documentation

* [`VALIDATION.md`](VALIDATION.md): how the results are checked, and the defects found in the originals and in this package's first versions
* [`RADAR_SIM_AUDIT.md`](RADAR_SIM_AUDIT.md): line-by-line audit of the package and its data generators, with its findings (B2 to B6 fixed on 2027-01-01, B1 still to do)
* [`MODEL_AND_LIMITS.md`](MODEL_AND_LIMITS.md): assumptions and what is not modeled
* [`MIGRATION_GUIDE.md`](MIGRATION_GUIDE.md): where each original cell went
* [`legacy_notes.md`](legacy_notes.md): all explanatory text of the original notebooks, verbatim
* [`PROVENANCE.md`](PROVENANCE.md): sources, licensing questions, how the refactor was produced
* The direction-finding benchmark: [`DOA_BENCHMARK.md`](DOA_BENCHMARK.md), the [finding](TRACK_D_FINDING.md), the [plan](design_doc/ML_RADAR_DETECTION_PROPOSAL.md), the [algorithms and models](design_doc/ML_RADAR_ALGORITHM_AND_MODEL.md), the [commands](design_doc/ML_RADAR_COMMANDS.md), the [D1](TRACK_D_D1_AUDIT.md) and [D2](TRACK_D_D2_AUDIT.md) audits, and the [tracks written up but not started](design_doc/DEFERRED_TRACKS.md): machine-learning selection of clutter-processing and CFAR profiles, and a learned detector against CFAR

## Videos

Two overview videos accompany the original notebooks: <https://youtu.be/StjCmLtC9pQ> and <https://youtu.be/z3x2vxzRtR4>. They predate the corrections listed above.

## Contributing

Issues and pull requests are welcome, especially new DOA estimators, learned or classical, scored on the same trials and bounds with `radar_sim.doa_score`, and measured array data. New functions should come with a test against an independent reference (closed form, brute force or a second implementation), and a line in `scripts/mutation_check.py` so the test is shown to be able to fail.

# Radar System Notebooks: tested radar signal processing in Python

**Do you need machine learning to find directions with an imperfect antenna array? In these tests, no.** Good calibration plus maximum likelihood came within 1.26 times the best accuracy the calibration data allows.

A simulated 8-element antenna array had small errors in each element's gain, phase, position and coupling, and was calibrated from three recordings of a source at known directions. Over 6,000 trials with one or two sources, maximum likelihood with the calibrated array had 0.98 to 1.26 times the smallest error those recordings allow, and it never lost a source. A learned estimator would have been considered only at 1.5 times or more, or with 5 percentage points more lost sources than maximum likelihood with the true array; both marks were fixed before the run, so no model was trained.

![Without calibration, the direction error grows to about 1.7 degrees with the array errors; calibrated maximum likelihood stays near 0.1 degree, just above the best possible](docs/figures/d2_readme_two12.8_snr+20.png)

*Two sources 12.8° apart, SNR 20 dB, 1,000 trials per point. Without calibration, MUSIC and maximum likelihood (nearly one line) reach about 14 times the best possible error at the expected error size. Calibrated maximum likelihood stays within 1.41 times it; its largest gap, at 0, is the cost of calibrating a perfect array. Lost sources (missing, or off by more than 6.4°) are left out: at 2, in 12.5 % (MUSIC) and 6.5 % (maximum likelihood) of the uncalibrated trials.*

## Three practical results

1. **Maximum likelihood separates close sources at lower SNR than MUSIC.** On a perfect array, with two sources 6.4° apart (half a beamwidth), it keeps lost sources below 5 % of trials down to an SNR 8 to 12 dB lower than MUSIC; with 12.8° apart, 2 to 4 dB lower.
2. **Regularize the calibration fit.** Without coupling errors, a plain least-squares fit is nearly singular: maximum likelihood with it lost sources in up to 18 % of trials and had up to 46 times the smallest possible error. A fit with the expected error sizes as its prior converged all 17,000 times, and maximum likelihood with it never lost a source in the 96 array-error conditions.
3. **Calibrate the directions you use.** Sources outside ±40°, beyond the outer calibration directions, had 1.5 to 3.0 times the error of sources inside.

## Try it

[![tests](https://github.com/akzare/radar-system-notebooks/actions/workflows/tests.yml/badge.svg)](https://github.com/akzare/radar-system-notebooks/actions/workflows/tests.yml)
[![Python 3.10 | 3.12](https://img.shields.io/badge/python-3.10%20%7C%203.12-blue.svg)](pyproject.toml)

```bash
git clone https://github.com/akzare/radar-system-notebooks.git
cd radar-system-notebooks
python -m pip install -e ".[dev,notebooks]"
python examples/my_estimator.py --quick   # score an example estimator, under 10 seconds
python -m pytest -q                       # unit tests and notebook execution
python scripts/mutation_check.py          # plants 129 bugs and checks that the tests catch each one
```

The full benchmark (348 conditions, 2 to 3 hours with 6 workers) and its analysis are in [the commands](docs/design_doc/ML_RADAR_COMMANDS.md). The results above come from benchmark `d2-v2`. The current code writes `d2-v3`, which changes only how Bartlett and MUSIC refine a peak; it has not been run.

## Test your own estimator

Write a function of three arguments and score it:

```python
from radar_sim import doa_score

def my_estimator(covariance, calibration, n_sources):
    # covariance: 8 x 8 sample covariance of 100 snapshots
    # calibration: the three calibration recordings, at -40, 0 and +40 degrees
    # n_sources: 1 or 2
    angles = ...   # your method here
    return angles  # at most n_sources directions, in degrees

print(doa_score.format_scores(doa_score.score_estimator(my_estimator)))
```

It rebuilds the 6,000 trials behind the result above, checks each against the recorded run, and prints your estimator's RMS error, rate of lost sources and ratio to the best possible, beside calibrated maximum likelihood on the same trials. Results agree between machines up to rounding. Your function never sees the true array or the true angles.

[`examples/my_estimator.py`](examples/my_estimator.py) does this in a minute for MUSIC with a simple closed-form calibration of gain, phase and position. Its result for two sources at 20 dB:

| Two sources 12.8° apart, 20 dB | RMS error | Lost sources | Ratio to the best possible |
|---|---|---|---|
| Example: MUSIC with a simple calibration | 0.71° | 1.3 % | 10.2 |
| Calibrated maximum likelihood | 0.090° | 0 % | 1.26 |

Tune on trials of another seed, never on these. Better estimators, learned or classical, are welcome as pull requests.

## Notebooks

Twelve executed notebooks teach the package `radar_sim`:

| # | Notebook | What you learn |
|---|---|---|
| 1 | [Radar equation and resolution](notebooks/01_radar_equation_and_resolution.ipynb) | range, noise, resolution and ambiguity |
| 2 | [Pulse compression](notebooks/02_pulse_compression.ipynb) | why the matched filter must correlate; sidelobes |
| 3 | [Pulse-Doppler and clutter](notebooks/03_pulse_doppler_and_clutter.ipynb) | a correct range-Doppler map; clutter cancellers |
| 4 | [CFAR detection](notebooks/04_cfar_detection.ipynb) | four CFAR variants, checked by Monte Carlo |
| 5 | [Array processing and DOA](notebooks/05_array_processing_and_doa.ipynb) | beam steering, Bartlett, MVDR, MUSIC, Cramér-Rao bound |
| 6 | [Adaptive beamforming and STAP](notebooks/06_adaptive_beamforming_and_stap.ipynb) | jammer nulling, diagonal loading, the clutter ridge |
| 7 | [TDoA localization](notebooks/07_tdoa_localization.ipynb) | Chan's method against maximum likelihood |
| 8 | [IQ imbalance and vital signs](notebooks/08_iq_imbalance_and_vital_signs.ipynb) | image rejection; breathing and heart rate |
| 9 | [Machine learning on synthetic images](notebooks/09_ml_on_synthetic_radar_images.ipynb) | what accuracy on synthetic data proves |
| 10 | [Planar arrays](notebooks/10_planar_arrays.ipynb) | 2-D steering, tapers, grating lobes |
| 11 | [The LMS beamformer](notebooks/11_lms_adaptive_beamforming.ipynb) | why the original did not converge; RLS |
| 12 | [Range migration and motion compensation](notebooks/12_range_migration_and_motion_compensation.ipynb) | keystone, Radon-Fourier search, autofocus |

The original notebooks are unchanged in [`legacy/`](legacy/). [What was wrong in them](docs/LIBRARY.md#what-was-wrong-in-the-original-notebooks) is listed with the fixes.

## Learn more

- [How the direction-finding benchmark works](docs/DOA_BENCHMARK.md): conditions, methods, pass mark, all results
- [The finding and its limits](docs/TRACK_D_FINDING.md)
- [Algorithms and models](docs/design_doc/ML_RADAR_ALGORITHM_AND_MODEL.md), in plain words and equations
- [Every command](docs/design_doc/ML_RADAR_COMMANDS.md), for PowerShell and Linux
- [The signal-processing library](docs/LIBRARY.md): modules, scope, contributing
- [How the results are checked](docs/VALIDATION.md) and [what the model leaves out](docs/MODEL_AND_LIMITS.md)
- [The plan](docs/design_doc/ML_RADAR_DETECTION_PROPOSAL.md), and [ideas written up but not started](docs/design_doc/DEFERRED_TRACKS.md)
- How to cite: [`CITATION.cff`](CITATION.cff)

## Limits

One simulated setup only: an 8-element line array at half-wavelength spacing; one source, or two 12.8° apart, uncorrelated, of equal power and known number, in white Gaussian noise; 100 snapshots; SNR 0, 10 and 20 dB; element errors up to ±1 dB gain, ±10° phase, ±0.05 wavelength position and −15 dB coupling between neighbors, of sizes the calibration knows; calibration from −40°, 0° and +40° at 20 dB. No measured data. Other arrays, unknown source counts, correlated sources, other errors or real hardware may leave room for machine learning; these tests say nothing about them.

## License

See [`LICENSE.md`](LICENSE.md).

# The direction-finding benchmark

This page holds the details behind the [README](../README.md)'s answer: the question, the words used, the two studies, the eight methods, the pass mark fixed before the run, and the results. The finding itself, what it covers and how to read its ratios, is in [`TRACK_D_FINDING.md`](TRACK_D_FINDING.md). The plan that froze every setting before the run is [`ML_RADAR_DETECTION_PROPOSAL.md`](design_doc/ML_RADAR_DETECTION_PROPOSAL.md) (Track D).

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

## Words used

| Word | Meaning |
|---|---|
| DOA | Direction of arrival: a source's angle from broadside, from −90° to +90° |
| Snapshot | One sample of all 8 elements at the same time. Each estimate uses 100 (20 or 200 in Study 1) |
| SNR | Signal-to-noise ratio per source and element, in dB |
| Array errors | At scale 1, the expected size: gain within ±1 dB, phase within ±10°, position within ±0.05 wavelength, and coupling between neighbors up to −15 dB |
| Scale | Multiplies every error range: 0 is a perfect array, 2 doubles the ranges |
| Calibration fit | The errors estimated from the three calibration recordings: plain least squares, or regularized with the scale-1 ranges as its prior |
| Bartlett, MUSIC | Classical spectrum methods: scan a beam, or use the noise subspace of the covariance |
| Maximum likelihood (ML) | Fits all source directions to the data at once. In the figures, ML means maximum likelihood, not machine learning |
| Oracle | Maximum likelihood with the true array, which only a simulation knows: the ceiling |
| Cramér-Rao bound | The smallest error variance that an unbiased estimator can reach when the array is known |
| Calibration-limited bound | A Cramér-Rao-type bound for an array known only through its three calibration recordings: "the best accuracy the calibration data allows" in the README |
| RMSE | Root-mean-square error of the directions, in degrees, over the trials without outliers |
| Outlier | A trial in which a source's error exceeds 6.4° (half the beamwidth), or the method finds too few peaks: "a lost source" in the README |
| Gate | A pass-or-fail check, fixed before a run: "the pass mark" in the README |
| Cell | One test condition, run for 1,000 trials |

## The two studies

Two studies, 348 frozen cells of 1,000 trials each (seed 20261231). Trial t uses the same random draws in every cell, and all methods process the same snapshots, so differences come from the conditions and the methods, not from luck.

| Study | What varies | Cells |
|---|---|---|
| 1: threshold, perfect array | SNR −20 to +20 dB in 2 dB steps; 20 or 200 snapshots; one source, or two sources 6.4° or 12.8° apart; centers within ±2° or ±60° | 252 |
| 2: array errors | Gain, phase, position, coupling or all errors, at scale 0.5, 1 or 2, plus a perfect array; SNR 0, 10 and 20 dB; one source, or two sources 12.8° apart; 100 snapshots | 96 |

## The eight methods

| Method | Estimator | Array model |
|---|---|---|
| 1 | Bartlett | Ideal |
| 2 | MUSIC | Ideal |
| 3 | Maximum likelihood | Ideal |
| 4a, 4b | MUSIC | Calibrated: plain fit, regularized fit |
| 5a, 5b | Maximum likelihood | Calibrated: plain fit, regularized fit. **5b is the classical side of the gate** ("calibrated maximum likelihood" in the README) |
| 6 | Oracle: maximum likelihood | True array |

## The pass mark

The gate reads six cells of Study 2: every error type on at scale 1, SNR 0, 10 and 20 dB, one source or two. A cell has room for a learned estimator if method 5b's RMSE is at least 1.5 times the calibration-limited bound (with the lower 95 % limit above 1.2), or if 5b has at least 5 percentage points more outliers than the oracle (with the interval above 0). If any cell had room, classical joint estimation of the directions and the array errors would be tested first, and a learned estimator only after a written plan was approved.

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

The README's figure shows one of these cells against the error scale (two sources 12.8° apart, 20 dB; the value at 1 is the last row above). The finding's figures show all methods: the outlier rate against SNR in Study 1, and the ratios against the error scale in Study 2 ([`TRACK_D_FINDING.md`](TRACK_D_FINDING.md), section 5).

The results come from benchmark `d2-v2`. The current code writes `d2-v3`, which changes how methods 1, 2, 4a and 4b refine a spectrum peak (audit C1); it has not been run. The gate's method 5b, the oracle and the bounds are unchanged.

Notebook 9 looks at machine learning from another side: on the original notebooks' synthetic radar images, three hand-made features reach about 97 % held-out accuracy, so a deep network's high score on that data proves little.

## Score another estimator

`radar_sim.doa_score` runs any function `estimator(covariance, calibration, n_sources)` on the recorded trials of the six gate cells and prints its RMSE, outlier rate and ratio to the calibration-limited bound beside method 5b on the same trials. It rebuilds each trial from the seed and checks it against the recorded run, one number for each random draw: the true angles, the realized signal, noise and calibration powers, and the calibration-limited bound, each to a relative 1e-9. Results agree between machines up to rounding. The estimator gets only the sample covariance, the three calibration captures and the source count. The package holds the reference for those six cells (an extract of the recorded run); a local run folder gives any of the 348 cells. Example: [`examples/my_estimator.py`](../examples/my_estimator.py). How it works: the [algorithm doc](design_doc/ML_RADAR_ALGORITHM_AND_MODEL.md), section "Scoring another estimator"; commands: [`ML_RADAR_COMMANDS.md`](design_doc/ML_RADAR_COMMANDS.md).

## What makes the benchmark different

- **The ceiling is known.** Every estimate is graded against the Cramér-Rao bound, the calibration-limited bound and the oracle, so "better" has a limit.
- **Classical first, machine learning only where there is room.** A learned model is planned only if the best classical method misses the ceiling by a margin fixed before the run.
- **Honest tests.** Pass marks are fixed before the results, and failed ideas are reported. Every algorithm is checked against theory, a Monte Carlo experiment or an independent reference, and the tests catch all 129 planted bugs. The code and the data it generates were audited line by line ([D1 audit](TRACK_D_D1_AUDIT.md), [D2 audit](TRACK_D_D2_AUDIT.md)).
- **Repeatable.** Every random number in the benchmark comes from a seeded stream, and long runs save each finished task and resume with identical results.
- **Readable code.** The package is commented statement by statement and tested on Python 3.10 and 3.12, with NumPy and SciPy only.

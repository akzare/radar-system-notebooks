# Track D finding: no useful room for ML in the tested conditions

Jan 1, 2027 · simulator only · benchmark `d2-v2`, main run
`data\track_d\d2-v2` (commit `360ea34`).

**The gate of plan §6 fails.** The gate's method 5b is maximum likelihood
with the regularized calibration fit. In all six gate cells its RMSE is at
most 1.26 times the calibration-limited bound, and it has no outliers. So
calibration plus maximum likelihood is enough here: there is **no useful
room for ML in the tested conditions**. The next section states exactly
which conditions these are. D3 does not start.

## 1. The gate

The question (plan §1) is whether a learned DOA estimator has room to
improve on calibrated maximum likelihood when the array has errors. The
rule was fixed before the run (plan §6). A cell has room if method 5b has:

- an RMSE at least 1.5 times the calibration-limited bound, with the lower
  95 % limit of the ratio above 1.2; or
- an outlier rate at least 5 percentage points above the oracle's, with the
  95 % interval of the difference above 0.

The six cells have every error type on at scale 1. Each cell has 1,000
trials.

| Gate cell | RMSE / bound [95 %] | Outliers, 5b | Outliers, oracle | Room |
|---|---|---|---|---|
| One source, 0 dB | 1.02 [0.97, 1.08] | 0 | 0 | no |
| One source, 10 dB | 1.04 [0.99, 1.10] | 0 | 0 | no |
| One source, 20 dB | 1.13 [1.07, 1.20] | 0 | 0 | no |
| Two sources 12.8° apart, 0 dB | 0.98 [0.94, 1.03] | 0 | 0 | no |
| Two sources 12.8° apart, 10 dB | 1.04 [1.00, 1.09] | 0 | 0 | no |
| Two sources 12.8° apart, 20 dB | 1.26 [1.19, 1.33] | 0 | 0 | no |

Even the highest upper limit, 1.33, is below the 1.5 that the point value
would need. No cell has room, so the gate fails.

How the result was checked ([`VALIDATION.md`](VALIDATION.md) §5c):

- **A full run.** 348 cells of 1,000 trials, seed 20261231, not `--quick`.
  All ten data checks pass.
- **The gate recomputed twice from the raw CSV files.** Once by a
  separately written script, and once by a scratch script that does not use
  `radar_sim`. All six ratios, outlier rates and decisions match.
- **Repeatable across runs.** The quick run's 16 cells equal the first 10
  trials of the main run, byte for byte.

## 2. What the finding covers

It holds for this simulator:

- an 8-element line array with half-wavelength spacing;
- a known number of sources, uncorrelated and of equal power, in white
  Gaussian noise. The gate has one source, or two sources 12.8° apart, with
  centers uniform within ±60°;
- 100 snapshots per estimate, at SNR 0, 10 and 20 dB;
- gain, phase, position and neighbor-coupling errors whose ranges are known
  to the calibration:
  - at scale 1 the errors are uniform within ±1 dB, ±10°, ±0.05 wavelength
    and |c| ≤ −15 dB;
  - the regularized fit's prior is that scale-1 distribution;
- calibration from one source at −40°, 0° and +40°, 20 dB and 100 snapshots
  each.

It says nothing about errors outside that model, or about real hardware.
No measured data is used anywhere in this repository.

## 3. Reading the ratios

- **Ratios below 1.** In the gate, two sources at 0 dB give 0.98
  [0.94, 1.03].
  - The calibration-limited bound is approximate. It is a Cramér-Rao-type
    bound: it treats the uniform errors as Gaussian and assumes unbiased
    estimates. Near the threshold, as with two close sources at 0 dB, an
    estimate need not be unbiased.
  - The interval includes 1, so 5b is at the bound, not below it.
  - Across all 96 Study 2 cells, 31 ratios are below 1 (0.96 to 1.00).
    Every one of their intervals includes 1 except one, which only just
    excludes it: gain errors at scale 2, two sources, 0 dB, 0.959
    [0.919, 0.999]. That is within what chance gives among 96 intervals of
    95 %.
- **The largest ratio, 1.44, comes from a cell without array errors.** This
  is Study 2 at scale 0, one source, 20 dB, with interval [1.37, 1.51].
  - At scale 0 the bound is the Cramér-Rao bound of the perfect array, so it
    knows there are no errors.
  - Method 5b does not know that. It fits all 35 error parameters from the
    three calibration captures, and the random error of that fit adds about
    as much as the trial's own noise. Its RMSE is 0.037°, against 0.027°
    for maximum likelihood with the true array.
  - Maximum likelihood with the ideal array, which is the true array here,
    reaches 1.05 times the bound.
  - So 1.44 is the price of calibrating an array that needs no calibration,
    not room for a learned estimator. The cell lies outside the gate, which
    is read at scale 1 with every error type on.
  - The next largest ratios: 1.42 (position errors at scale 2, two sources,
    20 dB), 1.41 (no errors, two sources, 20 dB) and 1.37 (all errors at
    scale 2, two sources, 20 dB). At scale 2 the errors are twice the
    ranges of the regularized fit's prior. No Study 2 cell reaches 1.5.
- **The oracle is below the bound at high SNR** (0.70 and 0.73 in the gate
  cells at 20 dB).
  - The oracle knows the true array. The calibration-limited bound charges
    for not knowing it, so the bound does not apply to the oracle.
  - 5b's RMSE is 1.63 and 1.73 times the oracle's at 20 dB. That is the
    cost of calibrating from three captures. The bound counts this cost,
    and 5b pays little more than it.

## 4. Three practical results

These come from the same run and do not decide the gate (plan §6).

1. **Maximum likelihood resolves close sources at lower SNR than MUSIC.**
   - **Study 1, perfect array, two sources 6.4° apart** (half the 12.7°
     beamwidth): ML reaches the 5 % outlier threshold 8 to 12 dB lower
     than MUSIC. With centers within ±2° and 20 snapshots, that is −2 dB
     against +8 dB.
   - **Two sources 12.8° apart:** ML's threshold is 2 to 4 dB lower.
     Bartlett does not reach the threshold for either pair at any tested
     SNR.
   - **With all array errors at scale 1, two sources at 0 dB:** calibrated
     MUSIC (4b) has 1.7 % outliers [1.1, 2.7] and 1.15 times the bound.
     Calibrated ML (5b) has none and 0.98 times the bound.
2. **The regularized calibration fit is the one to use, not the plain
   fit.**
   - **Without coupling errors, the plain least-squares fit is nearly
     singular** (plan §4.6):
     - it converged in 84 to 90 % of trials, with median condition numbers
       of 1,400 to 3,000;
     - ML with it (5a) had up to 18 % outliers and 2 to 46 times the bound.
   - **The regularized fit converged in all 17,000 fits** (median condition
     number 24 to 45). ML with it had no outlier in any of the 96 Study 2
     cells.
   - **With coupling errors, both fits almost always converge** (the plain
     fit in 998 to 1,000 of 1,000 trials). Even so, 5a reaches up to 2.13
     times the bound in the gate cells, against 1.26 for 5b.
3. **Errors grow outside the calibrated span.**
   - **The comparison:** the calibration sources are at −40°, 0° and +40°.
     With all errors at scale 1, compare 5b's RMSE in trials with a source
     outside ±40° against trials with every source inside.
   - **The size of the effect:**
     - one source: 1.5 to 1.9 times as large outside;
     - two sources: 2.2 to 2.8 times as large (0 to 20 dB), still without
       outliers;
     - over all Study 2 cells with errors: 1.5 to 3.0 times.
   - **How often:** 67 % (one source) and 55 % (two sources) of the trials
     had every source inside.

Methods 1, 2, 4a and 4b carry the audit's known limit C1. Their spectrum
refinement can return the edge of its window, which moves an estimate by
up to 0.5° ([`TRACK_D_D2_AUDIT.md`](TRACK_D_D2_AUDIT.md)). It does not
affect the gate's method 5b, the oracle or the bounds. C1 was fixed in
the code after this run (benchmark `d2-v3`, which has not been run).
Every result here comes from `d2-v2`, made before the fix.

## 5. Figures

![Study 1: outlier rate against SNR for the eight methods, 20 snapshots, perfect array](figures/d2_outlier_rate_k020.png)

*Study 1, perfect array, 20 snapshots. The outlier rate against SNR, per
center width and source set. 3 ML, 5b and 6 oracle lie almost on one
curve. For two sources 6.4° apart, MUSIC needs about 10 dB more SNR than
ML.*

![Study 2: RMSE over the oracle's and over the calibration-limited bound against the error scale, two sources 12.8 degrees apart](figures/d2_rmse_ratio_two12.8.png)

*Study 2, all error types, two sources 12.8° apart, 100 snapshots.*

- *Left: RMSE over the oracle's RMSE. Right: RMSE over the
  calibration-limited bound.*
- *Each panel is plotted against the error scale, one row per SNR. Dashed
  lines mark 1 and the gate's 1.5.*
- *5b ML reg. stays within 1.41 times the bound at every scale and SNR.*

## 6. Data and tools

- **The run** (local, not in git): `data\track_d\d2-v2` with
  `manifest.json`, `report.md`, `cells\*.csv`, `performance.json`,
  `analysis.md` and `analysis.json`.
- **The figures:** `data\track_d\d2-v2-figures`.
- **The commands:** [`ML_RADAR_COMMANDS.md`](design_doc/ML_RADAR_COMMANDS.md)
  §4.
- **How it works:**
  [`ML_RADAR_ALGORITHM_AND_MODEL.md`](design_doc/ML_RADAR_ALGORITHM_AND_MODEL.md)
  §9 and §10.

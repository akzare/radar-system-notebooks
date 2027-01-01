# Track D, stage D2: implementation audit

Jan 1, 2027 · simulator only.

**Scope:** the code that stage D2 adds or changes on branch
`track-d-d2-diagnostic` (plan §5), benchmark `d2-v2`:

- the new modules [`doa_diagnostic.py`](../src/radar_sim/doa_diagnostic.py),
  [`doa_metrics.py`](../src/radar_sim/doa_metrics.py),
  [`doa_analysis.py`](../src/radar_sim/doa_analysis.py) and
  [`checkpoint.py`](../src/radar_sim/checkpoint.py);
- the figure script [`scripts/doa_figures.py`](../scripts/doa_figures.py);
- the solver change in [`calibration.py`](../src/radar_sim/calibration.py)
  (`SOLVER_METHOD = "trf"`);
- the byte-exact restore in
  [`scripts/mutation_check.py`](../scripts/mutation_check.py);
- the data of the recorded quick run `data\track_d\d2-v2-quick` (16 cells,
  10 trials each, commit `04db44f`; the later commit `fad9535` changed only
  docs).

D1's search functions in [`doa.py`](../src/radar_sim/doa.py) were audited
with D1. Here they were checked again through the data D2 records (C1, C2).

**Method:**

- I read every function of the four modules and of the figure script line
  by line against plan §5.10 (the frozen settings, data checks and metrics)
  and §6 (the gate).
- I checked the recorded quick-run data against independent
  recomputations:
  - the scene, rebuilt from the stream rule with a steering vector written
    from the model's raw errors;
  - brute-force searches on fine grids;
  - a second implementation of the stochastic Cramér-Rao bound with
    finite-difference derivatives;
  - fresh calibration fits in a new process;
  - the outlier rates, recomputed from the CSV files.
- I checked the statistics of the generated data over 2,000 trials in three
  cells, and the common-random-number structure directly.
- The probes are scratch scripts, are not committed, and take about
  5 minutes in total on the laptop.
- The tests (112 D2 and calibration tests, the full suite of 260) and the
  mutation check (110 of 110 caught) ran on the laptop on 2026-12-31
  ([`VALIDATION.md`](VALIDATION.md) §1a and §2).
- After the fixes of C3 and C4 (2027-01-01, before the main run), the
  analysis tests (17) and the new planted bug ran on the laptop; GitHub runs
  the full suite. Line numbers here refer to the code after those fixes.

## Verdict

D2 computes what plan §5.10 and §6 state, and the recorded quick run holds
the data its settings describe.

- **Every recorded number checked equals its independent recomputation,**
  except in two D1 search routines (C1, C2):
  - covariances and fits exactly;
  - bounds to 4e-10;
  - estimates within one fine grid step;
  - report rows exactly.
- **The gate's inputs are not affected.** The gate uses method 5b and the
  calibration-limited bound. Method 5b and the oracle ended within one fine
  step (0.005°) of the brute-force optimum in every quick-run trial, and in
  300 extra two-source trials of the gate cells.
- **Four findings, none high.**
  - C1 (low, fixed on 2027-01-01, after the main run): the spectrum
    refinement of methods 1, 2, 4a and 4b could return the edge of its
    window. The recorded `d2-v2` runs were made before the fix; their
    `analysis.md` states it as a known limit.
  - C2 (info, open): the one-angle-at-a-time ML refinement can stop off a
    ridge's optimum. This was seen only with the nearly singular plain fit,
    in outlier trials.
  - C3 (info, fixed): the unit of the fits' error column, now stated in the
    docs and in the code comment.
  - C4 (info, fixed): the analysis now refuses a cell file whose trials are
    not 0 to T − 1 in order.
- **C1 is the only finding whose fix changes results** (methods 1, 2, 4a and
  4b). Fixing it before the main run would need a new benchmark version.
  Decided on 2027-01-01: C1 and C2 are fixed later, in the PR for audit B2
  to B6, and the main run uses `d2-v2`. The C3 and C4 fixes change no data,
  setting or limit.
- **C1 was fixed in that PR on 2027-01-01, after the main run,** as
  benchmark `d2-v3`, which has not been run. D2 was not rerun: the
  recorded `d2-v2` results were made before the fix and are kept. C2 stays
  open.

## Verified correct

### Generated data

| Generator | Location | Reference | Result |
|---|---|---|---|
| Trial streams | [doa_diagnostic.py:449-468](../src/radar_sim/doa_diagnostic.py#L449-L468) | Plan §5.10: stream j of trial t in study s is `SeedSequence(20261231, spawn_key=(s, t, j))`; angles, signals, noise, array errors, calibration | A rebuild from this rule reproduces the recorded data bit for bit (next row) |
| Scene: center, angles, signals, noise, covariance | [doa_diagnostic.py:486-541](../src/radar_sim/doa_diagnostic.py#L486-L541), [:678-707](../src/radar_sim/doa_diagnostic.py#L678-L707) | c = w u, θ = c ∓ Δ/2; unit complex Gaussian draws at the largest size; X = A √p S + N; R̂ = X Xᴴ / K; a = G C a₀(θ; x + δ) written from the model's raw errors | All 160 trials: covariance bit-identical, all 160 recorded digests reproduced. Recorded angles, power ratios and error summaries equal to 4e-16 |
| Scene statistics | same | u uniform on [−1, 1]; tr(R⁻¹R̂) / N has mean 1 and variance 1/(NK); realized powers have mean 1 | 2,000 trials in each of three cells. u: Kolmogorov-Smirnov p = 0.54 and 0.81. Means within 1.5 SE. Variances within 2 % with 100 snapshots. With 20 snapshots the variance is 3.5 % high over 20,000 trials (3.5 SE); other seeds give −1.5 to +1.4 SE, so this is the frozen seed's sample |
| Calibration captures | [doa_diagnostic.py:661-675](../src/radar_sim/doa_diagnostic.py#L661-L675) and D1 | The rule of plan §2.3 | (λ₁ − σ̂²) / (p‖a‖²): mean within 0.6 SE of 1. 1 / variance is 98 to 103, as for 100 snapshots. Principal eigenvector on the true steering direction (alignment at least 0.9994) |
| Array errors (Study 2) | D1's draw, through [doa_diagnostic.py:471-483](../src/radar_sim/doa_diagnostic.py#L471-L483) | Plan §4.5 | Every value within s W; mean squares within 1.7 SE of (sW)²/3 at scales 1 and 2 |
| Common random numbers | [doa_diagnostic.py:505-541](../src/radar_sim/doa_diagnostic.py#L505-L541), [:661-675](../src/radar_sim/doa_diagnostic.py#L661-L675) | Plan §5.10 | 20 snapshots are the first 20 of 200 exactly. The SNR scales only the signal (to 3e-16). One type's errors are equal in its own set and in "all", and double from scale 1 to scale 2, exactly |
| Shared fits | [doa_diagnostic.py:741-937](../src/radar_sim/doa_diagnostic.py#L741-L937) | Both fits computed directly in a fresh process | All 30 (condition, trial) pairs: convergence, evaluations, condition number and error equal exactly |
| Bounds | [doa_diagnostic.py:715-738](../src/radar_sim/doa_diagnostic.py#L715-L738) | Stoica and Nehorai's stochastic bound, central-difference derivatives, independent steering | Cramér-Rao bound within 3.7e-10 (relative) for every source of every trial. The calibration-limited bound equals it at scale 0 and is never below it (data check) |
| Estimates | [doa_diagnostic.py:600-651](../src/radar_sim/doa_diagnostic.py#L600-L651) (D1's searches) | Spectra on a 0.001° grid with the ends joined where they are one direction; ML on a 0.25° pair grid, then 0.01° and 0.001° local grids | Methods 2, 4a, 4b: within 0.002° in all 160 trials. Methods 1, 3, 5b, 6: within 0.003°, except one Bartlett estimate (C1). Method 5a: all but 4 trials (C2) |
| Report | [doa_diagnostic.py:1502-1558](../src/radar_sim/doa_diagnostic.py#L1502-L1558) | Outlier rates recomputed from the CSV with an independent matching and outlier rule | All 16 rows equal |

### Rules and formulas

| Area | Location | Check | Result |
|---|---|---|---|
| Cells | [doa_diagnostic.py:187-305](../src/radar_sim/doa_diagnostic.py#L187-L305) | Plan §5.10 cell tables | 252 + 96 cells with the frozen factors; `--quick` has 16 cells of 10 trials (`test_the_catalog_holds_the_frozen_cells`) |
| Methods | [doa_diagnostic.py:600-637](../src/radar_sim/doa_diagnostic.py#L600-L637) | Plan §5.4 | 1: Bartlett, ideal array. 2: MUSIC, ideal array, forward-backward R̂. 3: ML, ideal array. 4a and 4b: MUSIC with the fitted arrays, on R̂. 5a and 5b: ML with them. 6: ML with the true array. Searches use D1's defaults |
| Fit tasks | [doa_diagnostic.py:333-412](../src/radar_sim/doa_diagnostic.py#L333-L412), [:793-937](../src/radar_sim/doa_diagnostic.py#L793-L937) | Plan §5.10, change of 2026-12-31 | Blocks of 50 cover every trial once. Keys are parsed strictly. Each block repeats its first trial at the end and compares the exact JSON. Cells read their condition's blocks in trial order |
| Data checks | [doa_diagnostic.py:1145-1336](../src/radar_sim/doa_diagnostic.py#L1145-L1336) | Plan §5.10 data-check table | Each limit as frozen. SE formulas: 1/√(3T), 1/√(kKT), 1/√(8KT), (sW)² √(4/45) / √(MT) with M = 8 or 7, and 1/√(300T). Tolerances: 1e-12 (center, common draws), 1e-9 (separation, bounds) |
| Metrics | [doa_metrics.py](../src/radar_sim/doa_metrics.py) | Plan §5.10 metrics table | Sorted matching. Outlier: an error above 6.4° in magnitude, or too few estimates. Wilson interval with z = 1.959964. Percentile interval at ranks ⌊0.025 B⌋ and ⌈0.975 B⌉ − 1, so 50 of 2,000 resamples lie outside on each side. Pooled √(Σe²/n) and √(Σe²/ΣB). One set of bootstrap counts (seed 20261231) for every cell, method and SNR. The threshold rule and its two edge labels |
| Gate | [doa_analysis.py:380-417](../src/radar_sim/doa_analysis.py#L380-L417), [:486-522](../src/radar_sim/doa_analysis.py#L486-L522) | Plan §6 | The six cells `s2_all_x1.0_*`; method 5b. Room if the ratio is at least 1.5 with lower limit above 1.2, or the difference is at least 0.05 with lower limit above 0, cell by cell. Read only on a full run (every cell, 1,000 trials, seed 20261231, no `--quick`) whose recomputed data checks all pass |
| Outputs | [doa_diagnostic.py:1340-1488](../src/radar_sim/doa_diagnostic.py#L1340-L1488), [:1693-1821](../src/radar_sim/doa_diagnostic.py#L1693-L1821) | Plan §5.9 and §5.10 outputs | Manifest without timestamps. Floats written by their shortest exact text, LF line ends. Every file read back and compared before the one rename from `.partial`. The checkpoint is removed only after that. The analysis writes only its two files and never overwrites |
| Checkpoint | [checkpoint.py](../src/radar_sim/checkpoint.py) | Plan §2.2 item 13 | fsync, then an atomic rename. The fingerprint digest is in every task file. Damaged files are renamed and their tasks run again. `read` refuses a missing, foreign or incomplete task. The steps of one run share a checkpoint without touching each other's files |
| Solver | [calibration.py:41](../src/radar_sim/calibration.py#L41) | [`VALIDATION.md`](VALIDATION.md) §5b | `trf` in both fits, pinned by a test and a planted bug |
| Figures | [scripts/doa_figures.py](../scripts/doa_figures.py) | Plan §5.7 | Reads only `analysis.json`; the cell IDs it builds match the catalog's; writes only its four PNG files |
| Mutation check | [scripts/mutation_check.py](../scripts/mutation_check.py) | SHA-256 of every file before and after | After its 110 planted bugs, all 53 source, test and script files are byte-identical to before. The 111th (C4), run alone on 2027-01-01, was caught and also left every Python file byte-identical |

## Findings

| ID | Severity | Location | Effect | Fix |
|---|---|---|---|---|
| C1 | Low, fixed after the main run | [doa.py:147-150](../src/radar_sim/doa.py#L147-L150) | `spectrum_doa` refines each coarse peak once, by the largest value on its ±0.5° window. If the window reaches the slope of a higher neighbouring peak, it returns the window's edge, which is not a peak. Quick run: 1 of 260 Bartlett estimates (`s1_c02_two12.8_k200_snr+00`, trial 1: −0.100° returned; the spectrum's peak there is at −0.602°), and none of 780 MUSIC estimates. It affects methods 1, 2, 4a and 4b, none of which enters the gate. The estimate moves by up to 0.5° toward the other source | Take the highest local maximum inside the window (the coarse peak if there is none). This changes D1 code and the results of methods 1, 2, 4a and 4b: a new benchmark version if it is done before the main run, otherwise in the PR for audit B2 to B6. Decided 2027-01-01: in that PR; the main run keeps `d2-v2`, and `analysis.md` states C1 as a known limit of methods 1, 2, 4a and 4b (`doa_analysis.KNOWN_LIMITS`). Fixed 2027-01-01 in that PR, after the main run: `doa.window_peak` takes the window's largest value unless it lies on an open edge, and then the highest local maximum inside the window, or the coarse peak if there is none (`test_c1_a_spectrum_peak_is_refined_to_a_local_maximum_of_its_window`, with a planted bug). Other estimates are bit-identical (600 of 600 in a probe). Benchmark `d2-v3` has the fix and has not been run. The `d2-v2` runs, made before it, are kept; the analysis states C1 for them only |
| C2 | Info, open | [doa.py:306-318](../src/radar_sim/doa.py#L306-L318) | `ml_doa` refines one angle at a time. On a ridge of the criterion it can stop where no single-angle move helps, although a joint move would. Quick run: 4 of 160 trials of method 5a ended off the brute-force optimum, all with the nearly singular plain fit, and all outlier trials with either estimate. Three stopped on a ridge, up to 0.32° away. One ended in another basin, which the package's 0.5° pair grid preferred; its criterion is lower by 9e-5 (relative). None for methods 3, 5b or 6. In 300 extra two-source trials of the gate cells: none for 5b or the oracle, and their RMSE equals the RMSE at the optimum to 0.0002° | None now: the method is frozen in plan §5.10, and no effect on any metric was seen. A joint local refinement would be a D1 change for a later PR |
| C3 | Info, fixed | [doa_diagnostic.py:764-767](../src/radar_sim/doa_diagnostic.py#L764-L767) | The fits' error columns divide by `scale1_prior_std`, the per-element scale-1 standard deviation σ of each type, as D1's condition numbers do. The algorithm document called this "prior standard deviations". But gain, phase and position are fitted relative to element 0, so their own prior standard deviation is √2 σ | [`ML_RADAR_ALGORITHM_AND_MODEL.md`](design_doc/ML_RADAR_ALGORITHM_AND_MODEL.md) §9.4 now states the unit. On 2027-01-01, before the main run, the code comment and the docstring of `_fit_record` were corrected too; the code is unchanged (its syntax tree without docstrings equals the audited one). No data change |
| C4 | Info, fixed | [doa_analysis.py:110-127](../src/radar_sim/doa_analysis.py#L110-L127) | `load_run` checks each cell file's columns and row count, but not its trial column. The paired bootstrap assumes that row t is trial t in every cell. The diagnostic writes and validates that order, so only a hand-edited file could break the pairing | Fixed 2027-01-01, before the main run: `load_run` refuses a cell file whose trial column is not 0 to T − 1 in order (`test_a_cell_file_whose_trials_are_not_0_to_t_minus_1_in_order_is_refused`: two trials swapped, one repeated, one renumbered), with a planted bug. No data change |

Notes, not defects:

- My first brute-force Bartlett search disagreed at four estimates near
  ±90°. For the ideal half-wavelength array, −90° and +90° are one
  direction (audit B4). With the ends joined, the search agrees within
  0.002°. The package was right.
- ML differences up to 0.005° are the package's fine step (0.005°) against
  the brute force's 0.001°.
- In Study 1 and at scale 0 the plain fit is nearly singular (no coupling,
  plan §4.6). Its condition numbers are large, and method 5a often lands
  far off. That is the fit's null direction, not a D2 error.

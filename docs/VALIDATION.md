# How do we know the results are right?

A radar simulator is only worth presenting if you can say *why* its numbers deserve trust. This page lists the independent checks behind the package, the defects found in the original notebooks (all by running them), the defects found in this package's own first versions, and what is **not** validated. Everything is reproducible: `python -m pytest -q` runs the checks and the executed notebooks print the numbers quoted here.

## 1 · Checks against closed forms and theory

| Claim | Independent reference | Result | Where |
|---|---|---|---|
| Thermal noise | -174 dBm/Hz at 290 K, linear in bandwidth | within 0.05 dB; doubling B doubles the noise | `tests/test_radar_eq.py` |
| Radar equation | a hand calculation; the R^4 law | exact to 1e-12; 12.04 dB per range doubling; `max_range` inverts `radar_snr`; 16 integrated pulses double the range | `test_radar_eq.py` |
| Resolution, ambiguity, Doppler, FMCW | closed forms | exact, with the sign convention (approaching = positive) pinned | `test_radar_eq.py` |
| Pulse compression | LFM theory | peak at the true delay, gain equal to the pulse length, -3 dB width within one sample of 0.886 fs / B, first sidelobe -13.3 dB within 0.5 dB, Taylor weighting below -30 dB | `tests/test_waveforms.py` |
| Range-Doppler processing | the simulator's own truth | targets within one range cell and one velocity bin (+50 m/s, -30 m/s); processing gain equals compression times integration (N x M) within 3 % | `tests/test_rdmap.py` |
| Pulse cancellers | closed-form response | zero gain at DC and at the blind speeds, maximum gain 2 halfway, order N gives the N-th power | `test_rdmap.py` |
| CFAR false-alarm rates | Monte Carlo on exponential noise | CA, GO, SO and OS all within four standard deviations of the configured Pfa (1D and 2D); factor identities exact | `tests/test_cfar.py` |
| Detection probability | textbook values and Monte Carlo | 13.18 dB (constant target) and 21.14 dB (Rayleigh) for Pd 0.9 at Pfa 1e-6, against the textbook 13.2 and 21; simulated Pd within four standard errors | `test_cfar.py`, notebook 4 |
| Array pattern | formulas | beam peaks at +theta0 (not the mirror angle); half-power width within 2 % of 0.886 / (N d); uniform-array first sidelobe in the textbook range | `tests/test_array.py` |
| Cramér-Rao bound | the single-source closed form | matrix implementation equal to 1e-6; scales as 1/K exactly | `test_array.py` |
| MUSIC | the bound | RMS error within 0.9 to 1.15 of the bound at 10 dB; follows it to about -10 dB, then breaks down (47 % outliers at -15 dB) | `test_array.py`, notebook 5 |
| STAP clutter rank | Brennan's rule | 15, 22 and 29 significant eigenvalues for beta = 1, 2, 3 (rule: 15, 22, 29) | `tests/test_stap.py`, notebook 6 |
| SMI training loss | the Reed-Mallett-Brennan rule | simulated mean normalized SINR equal to (K+2-L)/(K+1) within 0.03 at K = 2L and 4L | `test_stap.py` |
| TDoA estimators | exact geometry; the Cramér-Rao bound | exact without noise; maximum likelihood within 0.9 to 1.15 of the bound; Chan within 0.85 to 1.2 with six receivers | `tests/test_tdoa.py` |
| Planar arrays | the original working definition; the linear array; the separable formula | port equals the original's second `planar_array_factor` (golden file from running it) for four array sizes and spacings; a single row equals the ULA to 1e-12; response equals the product of two linear-array factors; beam at +(az0, el0); az-cut half-power width within 3 % of 0.886/(N d) at broadside and within 5 % of the 1/cos scan law at 60°; grating lobe at the predicted (u, v); 2-D MUSIC finds two sources within 1° | `tests/test_planar.py`, notebook 10 |
| LMS beamformer | Wiener solution; closed-form LMS theory | NLMS converges to R⁻¹p within 6 %; for white input the mean weight error equals (1 − μσ²)ⁿ to three digits; excess MSE within 25 % of μ tr(R)/2 (measured 0.0183 against 0.0200) | `tests/test_adaptive_bf.py`, notebook 11 |
| Frost and RLS | the constraint; batch (weighted) least squares | w^H a = 1 held to 2e-16 at every step; RLS with no forgetting equals batch least squares to 1e-10; with forgetting λ it equals exponentially weighted least squares to 1e-6 | `test_adaptive_bf.py` |
| Range migration | the motion law itself; exact compensation; the keystone's defining property | the simulated echo follows r0 - v t - a t²/2 to 0.15 cell pulse by pulse; slow-time phase advances at the Doppler shift; fractional range shifts exact to 1e-3 cell; compensating with the true velocity and acceleration restores 1.000 of perfect integration at every velocity tested; the keystone recovers at least 0.75 of it (0.84 to 1.07 in notebook 12) without knowing the velocity; the Radon-Fourier search finds 220 m/s (unambiguous limit 150) to within 0.07 m/s while the Doppler FFT reports the folded -81 m/s; autofocus recovers velocity and acceleration to within one search step (11 of 12 trials down to -26.5 dB per sample) | `tests/test_migration.py`, notebook 12 |
| IQ imbalance | the closed-form image-rejection ratio | formula equal to a tone measurement to 1e-6 dB; model equals its complex form exactly | `tests/test_iq.py` |
| Vital signs | exact tones | phase-displacement round trip; rate within 5 mHz; interpolation recovers off-bin tones to 1 mHz | `tests/test_vitals.py` |
| Array model (Track D, D1) | the original `steering_vector`; an element-by-element formula; central differences; Monte Carlo of the draws | an ideal model, or every error type off, or scale 0, gives `steering_vector`, snapshots, MUSIC, the bound and `music_doa_single` bit for bit; steering with errors equals the direct formula to 1e-13; angle and parameter derivatives match central differences; switching one error type leaves the other draws unchanged; ranges and variances of the draws within 4 % of section 4.5 of the plan; the scale-1 prior covariance matches 20 000 draws within 5 % | `tests/test_array_model.py`, `test_array.py` |
| Snapshots through a model | the model covariance A P Aᴴ + σ²I | sample covariance of 40 000 snapshots within 2 % (relative Frobenius norm) | `test_array.py` |
| Two-source Cramér-Rao bound | the full Slepian-Bangs Fisher matrix (angles, Hermitian source covariance, noise power) | equal to 1e-8, for the ideal array and an array with errors (was a scratch probe of the audit; now permanent) | `test_array.py` |
| Maximum-likelihood DOA | brute force over every pair (0.5° grid) and every triple (2° grid); the Bartlett spectrum; the bound | criterion at least the brute-force optimum, angles within one grid step; one source: 8 × Bartlett exactly, estimate within one fine step of the Bartlett peak; RMSE within 0.9 to 1.15 of the bound at 10 dB; coherent sources at −20° and 25° resolved in more than 95 of 100 trials without smoothing; a source at 75° found | `tests/test_doa.py` |
| Grid ends and field of view (audit B4, B5) | known geometry | at d = 0.5 on an ideal array −90° and +90° count as one direction: sources at ±89.7° are refined across the ends, and a strong source at +90° is reported once beside a weak one at 20°; with position errors (ends distinct) an end peak at +90° is found; no estimate of `ml_doa`, `spectrum_doa` or `music_doa_single` with a model leaves [−90°, 90°] near either end | `test_doa.py` |
| MUSIC with a model | noise-free data | the true model is exact (within one fine step), the ideal model is biased by more than 0.1°; the normalized spectrum ignores a common gain | `test_doa.py` |
| Calibration (plain and regularized fit) | central differences; the known errors; the first-order null direction; the singular value decomposition; a linear-Gaussian closed form; Monte Carlo | residual Jacobian matches central differences; captures have the stated angles and 20 dB SNR; E‖v̂ − v‖² after phase alignment within 4 % of 7 s² over 2000 captures; with every coupling amplitude 0.178 the plain fit recovers all 35 errors to 1e-6 prior standard deviations from noise-free data; at zero coupling without position errors the stated null direction maps below 1e-8 and is listed; with position errors exactly one relative singular value is below 1e-8, the listed direction maps below 1e-8 and the stated one above 1e-3; the regularized solver equals the closed-form posterior mean to 1e-8 | `tests/test_calibration.py` |
| Calibration-limited bound | Fisher terms from numerical derivatives of every covariance; `stochastic_crb` for the true array | equal to 1e-5; with 10¹⁰ calibration snapshots the bound equals the known-array bound within 0.1 % (element-0 errors present); never below it | `test_calibration.py` |

## 1a · Stage D2 checks (Track D, benchmark `d2-v2`; run 2026-12-31)

On 2026-12-31, on the 8-thread Windows laptop (Python 3.12.9, NumPy 2.4.4, SciPy 1.17.1), the D2 and calibration test files gave 112 passed (`ML_RADAR_COMMANDS.md` §4, Step 1), and the full suite 260 passed in 13 minutes.

On 2027-01-01, after the audit fixes C3 and C4 (a comment and the trial-order check of the analysis), only `tests/test_doa_analysis.py` was run on the laptop: 17 passed (one new test). GitHub's CI runs the full suite. The same day, on another machine at commit `3cb9b03`, the author tested stop and resume by hand: two hard kills, one damaged task file, and resumes with other worker counts. All result files were byte-identical except `performance.json`.

| Claim | Independent reference | What the test asserts | Where |
|---|---|---|---|
| Checkpoint folder rules | the file system after each step | an existing checkpoint is refused without `--resume`; `--resume` needs the same fingerprint; a folder without a readable fingerprint is refused | `tests/test_checkpoint.py` |
| A run in two steps | two task lists in one checkpoint | each step loads only its own tasks and leaves the other's alone; without `other_keys` the other step's files are foreign; a key of both steps is refused; `read` returns one task and refuses a missing, foreign, copied or incomplete one, renaming nothing | `test_checkpoint.py` |
| Atomic task files | a disk that fails during the sync | the old file stays complete; no `.tmp` is taken for a task; floats, NaN and infinity read back exactly | `test_checkpoint.py` |
| Damaged task files | cut, foreign, invalid and moved files | each is renamed `.damaged`, reported, and its task runs again | `test_checkpoint.py` |
| Progress line | a fake clock | the count and the time left, exactly | `test_checkpoint.py` |
| Catalog | plan §5.10 | 348 cells (252 + 96), unique file-safe IDs, the 16 quick cells | `tests/test_doa_diagnostic.py` |
| Scene | snapshots rebuilt by hand from the same streams | X = A √p S + N with the true array; separation exact; calibration by the rule | `test_doa_diagnostic.py` |
| Common random numbers | two cells of a study | the same u and calibration captures; error draws scaled exactly (scale 2 = 4 × scale 0.5) | `test_doa_diagnostic.py` |
| Method inputs | recording stand-ins for the estimators | each method gets its array model (ideal, plain, regularized, true) and the sample covariance; MUSIC 2 the forward-backward average | `test_doa_diagnostic.py` |
| Bounds | a recording stand-in | prior s² Σ₁; at scale 0 the calibration-limited bound equals the Cramér-Rao bound | `test_doa_diagnostic.py` |
| Shared fits | both fits computed directly on the trial's captures | a trial's fit records are equal in two cells of a condition; the array rebuilt from the recorded parameters equals the fitted array bit for bit; each trial of a cell gets its own trial's fits; a run fits each trial of each condition once (plus the repeat) and its cells fit nothing | `test_doa_diagnostic.py` |
| Fit blocks | the trial range | blocks of at most 50 cover every trial exactly once (1 to 1,000 trials); 340 keys for the full run; foreign keys refused | `test_doa_diagnostic.py` |
| Repeat check | a fit whose evaluation count grows with the calls before it, as `lm` drifted | the block's repeat flag becomes 0, every trial of the cell records it, and only "Fits repeatable" fails | `test_doa_diagnostic.py` |
| Solver | a recording stand-in for SciPy's `least_squares` | both fits call it with method `trf` (the drift of `lm` is too rare for a run to catch reliably, so the choice is pinned) | `test_calibration.py` |
| Data checks | planted anomalies in real cell tables | each check fails on its anomaly and passes on real data | `test_doa_diagnostic.py` |
| Stop, kill and resume | an uninterrupted run | a stopped run, a killed run, a run with a damaged cell file, a run with a damaged fit file and a run on two workers give byte-identical files (except `performance.json`) | `test_doa_diagnostic.py` |
| Metrics | a brute-force scan with SciPy's quantile (Wilson); all permutations (matching); hand-made tables (threshold); per-resample recomputation (bootstrap) | equal | `tests/test_doa_metrics.py` |
| Analysis and gate | a synthetic run with closed-form metrics; the gate's limits | RMSE ratio exactly 2 with interval [2, 2]; planted outliers with their Wilson interval; the limits 1.5, 1.2 and 0.05 hold exactly at their edges; no gate on a partial, quick or other-seed run or on a failed data check; merged runs equal one run | `tests/test_doa_analysis.py` |
| Trial order (audit C4) | the paired bootstrap's rule that row t is trial t | a cell file with two trials swapped, one repeated or one renumbered is refused; the restored file is read again | `test_doa_analysis.py` |
| Known limit in the report (audit C1) | the audit's finding | `analysis.md` states C1 for methods 1, 2, 4a and 4b, after the data checks and before the studies' tables; since the C1 fix (§1b), for `d2-v2` runs only, as made before the fix | `test_doa_analysis.py` |
| Figures | a synthetic `analysis.json` | each line reads the right cells; four valid PNG files; never overwritten | `tests/test_doa_figures.py` |

## 1b · Audit fixes B2 to B6 and C1 (2027-01-01)

The fixes of [`RADAR_SIM_AUDIT.md`](RADAR_SIM_AUDIT.md) B2 to B6 and [`TRACK_D_D2_AUDIT.md`](TRACK_D_D2_AUDIT.md) C1, made after the D2 main run. On the Windows laptop only the test files of the changed modules ran: `test_cfar.py`, `test_rdmap.py`, `test_waveforms.py`, `test_array.py`, `test_doa.py` and `test_doa_analysis.py` (78 passed), and `test_doa_diagnostic.py` (33 passed). GitHub's CI runs the full suite. D2 was not rerun: the recorded `d2-v2` results (§1a, §5b, §5c) were made before the C1 fix.

| Claim | Independent reference | What the test asserts | Where |
|---|---|---|---|
| GO/SO factors for very small windows (audit B2) | Gandhi and Kassam's closed form, as two positive series | the factor gives the design Pfa to 1e-9 for SO with 1, 2 and 3 cells per side and GO with 1 at Pfa = 1e-6, and at 1e-3 with 1 and 12 cells; with one cell per side it equals 2/Pfa − 2 (SO) and (√(1 + 8/Pfa) − 3)/2 (GO); a clear error outside 1e-3 to 1e15 and for invalid arguments. A probe found every factor inside the old bracket bit-identical | `tests/test_cfar.py` |
| `find_peaks_2d` on an exhausted map (audit B3) | a hand count | a 3 × 3 map with `exclude=(2, 2)` gives one peak; a row of 7 cells gives its 3 peaks when 10 are asked for | `tests/test_rdmap.py` |
| Peaks on the grid ends (audit B4) | known geometry; `scipy.signal.find_peaks` | a noise-free source at +90° is found at the joined end with `wrap=True`, and at both ends without it; beside a weak source at 20°, both are found and the endfire one once; interior maxima equal those of `find_peaks`. With `wrap=True`, the earlier tests' scenarios give unchanged results (122 of 122 in a probe), and notebook 5's printed output is identical | `test_array.py` |
| `music_doa_single` inside the field of view (audit B5) | known geometry | noise-free sources at −89.8°, 89.8°, −89.95° and 89.7° are estimated within 0.01° and inside [−90°, 90°] (before: at the mirror angle beyond ±90°); an ideal model gives the same result exactly (D1 audit A3) | `test_array.py` |
| `peak_sidelobe_db` without sidelobes (audit B6) | closed form | 20 log10(0.5) for three samples; a clear error when the main lobe covers every sample | `tests/test_waveforms.py` |
| Spectrum refinement (audit C1) | the local maxima of the spectrum on a 1e-5° grid | with a higher peak 0.8° away, the lower peak is found within one fine step, not at its window's edge; a window without a local maximum keeps the coarse peak. A probe found ordinary estimates bit-identical (600 of 600: Bartlett, MUSIC, and MUSIC with the true model; one and two sources) | `tests/test_doa.py` |
| Benchmark versions in the analysis | the recorded `d2-v2` runs | a `d2-v2` run is read, and its `analysis.md` states C1 as made before the fix; a `d2-v3` run states no known limit; other versions are refused | `test_doa_analysis.py` |

## 1c · Scoring another estimator, the README's figure and the example (2027-01-01)

Added with the README rework, after the finding; no benchmark was run. The scorer's same-trial check was changed the same day, after it failed on another machine (`score-v2`, §5d). On the Windows laptop only the new and changed test files ran: `test_doa_score.py` (30 passed), `test_my_estimator.py` (3 passed) and `test_doa_figures.py` (6 passed). GitHub's CI runs the full suite. None of these tests needs bit-identical floating point between machines: recorded numbers are compared with tolerances, and a covariance only with a rebuild in the same process.

| Claim | Independent reference | What the test asserts | Where |
|---|---|---|---|
| The packaged reference is the recorded run | method 5b's RMSE and ratio in the recorded `analysis.json` of `d2-v2`, typed into the test | all six cells: 1,000 trials, no outliers, RMSE and ratio equal to 1e-12 (a probe on the Windows laptop found them bit-identical, also when read from the full run folder) | `tests/test_doa_score.py` |
| Scores follow the benchmark's rules | a recomputation with plain loops: sorted pairs, the 6.4° limit, pooled sums | a fake estimator with planted offsets, a 7° miss and a lost source: its outliers, RMSE and ratio, and method 5b's on the same trials, equal to 1e-12 | `test_doa_score.py` |
| Same trials, up to rounding | trials rebuilt with rounding-sized changes, or with another seed, trial or draw | a rebuild whose covariance moves by 1e-13 relative (so its digest changes), and whose realized powers, source power and calibration captures move by 1e-12, is scored. Another seed or trial is named by all five checked numbers. Another draw of one stream is named by the numbers it moves: angles (true angles, bound), signals, noise, array errors (calibration SNR, bound), calibration. Both in a one-source and a two-source cell. The scoring stops at such a trial before calling the estimator | `test_doa_score.py` |
| The record side of that check | tampered copies of the packaged extract | a recorded true angle, realized power or bound moved by 1e-12 relative is accepted; moved by 1e-6 it is refused, and named | `test_doa_score.py` |
| Only the covariance, the calibration and the count reach the estimator | a rebuild of each trial in the same process; the fields of `CalibrationData` | three positional arguments: the trial's 8 × 8 covariance (equal to the rebuild to 1e-12 in norm), calibration data with only its three fields, the rule's angles and 100 snapshots, and an `int` count | `test_doa_score.py` |
| Answers outside the contract are refused | the contract | more angles than sources, NaN, or an angle beyond ±90° raise with a clear message; a function that finds nothing scores all outliers, with NaN RMSE and ratio | `test_doa_score.py` |
| The extract copies text | a synthetic run folder with a distinct text in every field | every reference column of every trial as the same text; the manifest's source commit and SHA-256; an existing folder and another benchmark refused | `test_doa_score.py` |
| The example's calibration | noise-free captures (`calibration.exact_calibration`) of an array with gain, phase and position errors | the errors relative to element 0 to 1e-9; two sources on an exact covariance to 0.01°, where the nominal array is more than 0.1° off | `tests/test_my_estimator.py` |
| The README's figure | a synthetic `analysis.json` with a known pattern | the three methods from the right cells (scale 0 from the perfect array) and the bound as RMSE over the ratio; a cell where 5b lost a source is refused; five valid PNG files, never overwritten | `tests/test_doa_figures.py` |

## 2 · Mutation checks

A passing test suite proves little if the tests cannot fail. `python scripts/mutation_check.py` plants 129 deliberate bugs, one at a time (noise quadratic in bandwidth, a range exponent of 1/2, the original time-reversed matched filter, the original extra division by c in the Doppler phase, the original CFAR exponent, a mirrored array response, a wrong noise subspace, a missing factor of 2 in the bound, a wrong Brennan rule, a flipped Chan sign, and others) and checks that the tests notice. **All 129 are caught**: the 50 of version 0.3.0, the 21 that stage D1 of Track D adds (array model, the model argument, B4 and B5, maximum likelihood, calibration and the bound), the 40 of stage D2 (checkpoint and resume, the diagnostic's scene, methods, bounds, shared fits, data checks and publishing, the metrics, the gate, and the analysis's trial-order check), the 6 of the audit fixes B2 to B6 and C1 (§1b), and the 12 of the scorer, the README's figure and the example (§1c). The D1 result was measured on 2026-12-31 on Linux with Python 3.13: 71 of 71 caught, the D1 tests 54 of 54 and the full suite 161 of 161. The D2 result was measured on 2026-12-31 on the Windows laptop with Python 3.12.9. First, with benchmark `d2-v1`, 100 of 100 were caught. Then, with `d2-v2`, 110 of 110 were caught in 22 minutes; the 10 new bugs cover the solver, the shared fits, the repeat check, `Checkpoint.read` and pipes in table cells. After that check, every module was byte-identical to its state before the check. The 111th bug (audit C4: a cell file with its trials out of order is read) was added on 2027-01-01 and run alone, with the same steps as the script's `main`: caught, and every Python file byte-identical afterwards. The whole check was not run again then; GitHub's CI runs the test suite. The 112th to 117th bugs (the audit fixes, §1b) were added later that day and run alone in the same way: all caught, and every Python file byte-identical afterwards. The two earlier bugs inside the changed functions `spectrum_doa` and `music_doa_single` were run again too: both caught. The 118th to 126th bugs (§1c) were added with the README rework and run alone in the same way: all caught, and every Python file byte-identical afterwards. With `score-v2` (§5d) the bug for the same-trial check was changed, and the 127th to 129th were added: no tolerance in that check, and no check of the noise draw or of the calibration draw. Those four and the scorer's six other bugs were run alone in the same way: all caught, and every Python file byte-identical afterwards. Three survived their first round and each led to a new test: the vital-sign peak interpolation sign (hidden by a very fine FFT grid; now tested on a coarse grid) the RLS forgetting factor (only the λ = 1 case was tested; now compared with exponentially weighted least squares), and the motion-search step sizes (now pinned to the residual-phase condition).

## 3 · Defects found in the original notebooks

Each was verified by *executing* the original code, not only reading it (items marked "by reading" were checked in the source text only).

1. **The matched filter does not compress.** `np.correlate(rx, conj(tx[::-1]))` convolves instead of correlating: -3 dB width of 2000 samples (the whole window) instead of 5 (7.5 m, matching c/2B), and about 4 % of the coherent gain. The original's own saved range-Doppler figure shows horizontal stripes across all ranges, not points. (`radar.ipynb` cells 5, 7, 9, 10, 41; `radar_algo.ipynb` cell 12.)
2. **The Doppler phase is divided by c twice and has no carrier.** For a 100 m/s target the phase accumulated over 64 pulses is 8.8e-10 rad, so every target is a zero-Doppler target (`radar_algo.ipynb` cell 12).
3. **The CFAR threshold factor is wrong.** `10 ** ((-pfa ** (1 / (2 * train * 2))) - 1)` gives 0.0274 where 12.97 is needed (0.2 %); at a design Pfa of 1e-3 the original flags 97 % of a noise-only map (31 860 "false alarms", which its own printout shows). The processing-chain demo's "CFAR" is a fixed 15 dB over the neighbourhood mean, not tied to any Pfa (by reading).
4. **The "maximum range" function returns about one metre** (the notebook printed "0.0 km") and the range *grows* with the required SNR: it converts dB to linear only `if isinstance(x, float)` (so the integers it is called with are used as linear values), puts the SNR in the numerator and has no noise term (`radar.ipynb` cell 41).
5. **Noise power grows as B^10, with two extra divisions by 1000**: `10 ** (noise_dBm / 10 + 10 * log10(B / 1e6))` (`radar.ipynb` cell 2).
6. **The array factor steers to the mirror angle**: steering to +30 degrees puts the main lobe at -30 degrees (`radar.ipynb` cell 17).
7. **The "Chan's algorithm" TDoA solution is wrong even without noise** (error 1794 m with 30 m of range noise and a 1 km array); noise is also added to the reference TDoA entry, which is identically zero; the GDOP function describes time-of-arrival geometry, not TDoA (`radar_algo.ipynb` cell 17).
8. **The "STAP" cell uses uniform, data-independent weights**: a space-time beam pattern, not STAP (by reading, `radar_algo.ipynb` cell 9).
9. **The LFM chirps sweep more bandwidth than the sample rate** (100 MHz bandwidth at 10 to 20 MHz sampling, by reading the parameters), so the sweep aliases and c/2B is not achieved.
10. **The LMS beamformer never converges** (`radar_algo.ipynb` cell 19, run over 40 seeds): the original configuration leaves a response of −25 dB (−22 to −29 dB) at the target, so it cancels the signal, with an output error of 1.13 against a signal power of 0.5; ten times more samples does not help (−25 dB, error 0.87). The covariance eigenvalue spread is 1.2e7, so the signal mode would need about five million samples. The "48 dB of jammer suppression" it reports is measured against a broadside conventional beam that has an exact null on the target. The scenario also adds the *same* noise array to the target and the jammer terms (doubling it) and compares against an MVDR computed for a different noise level.
11. **The planar array factor is defined twice** in `radar.ipynb` cell 17: the first (mirrored) definition is shadowed by the second, which works. The code that actually runs is correct; the dead copy is a hazard.
12. **The range-migration section is theory only, and parts of it are wrong** (`radar_algo.ipynb` markdown cells 10 and 11; verified by measurement with the new simulator and by dimensional analysis): its strategy 1 corrects the *phase* only, and the measured Doppler-FFT peak is identical with and without that correction (0.230 against 0.224 at seven cells of walk); the claim that Doppler processing already removes linear range walk holds only while the target stays in one cell (the peak falls to 0.33 at five cells and 0.17 at ten); the described "keystone" shifts range samples by the target's delay, which needs the velocity, whereas the keystone transform rescales slow time per range frequency and needs none; and the acceleration matched filter `exp(j pi a_r c T_s^2 n^2 / f_c)` has units of metres squared in the exponent (the correct chirp rate is 2 a f_c / c).
13. **The machine-learning cells**: the synthetic classes are separable with three hand-made features (about 97 % held-out accuracy with a logistic regression); the GAN is trained on `np.random.rand` noise as its "real data"; the from-scratch network reports accuracy on its training data only (all by reading, except the 97 %, which was measured; TensorFlow models were not re-run).

## 4 · Defects found in this package's own first versions

These were caught by tests or while building the notebooks, which is the process working as intended:

* The first greatest-of / smallest-of CFAR factor used an integral formulation that lost precision to cancellation; replaced by direct integration and checked by Monte Carlo.
* A diagonal-loading convention relative to the trace made loading destructive for clutter covariances; it is now absolute (in noise power) and tested.
* A MUSIC experiment restricted the angle search to a window around the truth, which made gross errors impossible and hid the low-SNR breakdown; a global search with refinement replaced it (`music_doa_single`).
* The Gauss-Newton TDoA estimator diverged from poor starting points (errors of 10^18 m); Levenberg-Marquardt damping with step acceptance fixed it. Chan's first step is exactly degenerate for the original's symmetric layout; it now raises a clear error.
* The blind IQ estimator returned NaN for non-circular signals; it now returns |kappa| = 1 ("not applicable") and `compensate_iq` refuses it.

## 5 · Claims corrected after measurement

* Chan's closed form is **not** reliable with the minimum number of receivers at the original's noise level (RMS error more than ten times the bound with four receivers); damped maximum likelihood from the centroid reaches the bound. The notebook says so.
* At a clutter edge OS-CFAR produced *more* false alarms than CA-CFAR in these windows (GO the fewest, SO by far the most).
* With the signal inside the training snapshots, MVDR loses far more than the signal-free "2N snapshots = 3 dB" rule of thumb (about 11 dB at K = 2N).
* Brennan's rule is exact for integer beta; for beta = 0.5 the clutter spectrum leaks into extra eigenvalues.
* The vital-sign Welch error is about 1.7 to 1.9 breaths/min (not 3), and noise above about 0.7 per component produces gross unwrapping errors.
* I expected the original planar array factor to steer to the mirror angle, as the linear one does. Executing it showed the planar function that runs is correct (the mirrored copy is shadowed); the notebook and this page say so.
* My first keystone interpolation was accurate only for slowly rotating slow-time signals (recovered 0.49 of perfect integration at 140 m/s); demodulating a coarse Doppler estimate before interpolating fixed it (0.84), and the notebook shows both.
* After the original LMS fix attempts: a larger step reduces the error but does not restore the target response; RLS and Frost do, and Frost holds it exactly.

## 5a · Identifiability of the calibration (Track D, D1)

`scripts/d1_identifiability.py` recomputes the identifiability table and the condition number against coupling strength of plan section 4.6 with the tested code: noise-free calibration data, all 35 parameters fitted, the data Jacobian at the true errors with its columns scaled by the prior standard deviations. Command: `docs/design_doc/ML_RADAR_COMMANDS.md`, section 3. Run on 2026-12-31 (Linux, Python 3.13), 20 draws per row, default seed:

| Errors present, scale 1 | Condition number, median of 20 draws |
|---|---|
| Coupling only | 50.7 |
| All four types, coupling drawn | 72.7 |
| All four types, every coupling amplitude 0.178 | 32.5 |

| Coupling amplitude, uniform up to (gain, phase and position at scale 1) | Condition number, median of 20 draws | Plan's planning probe of 2026-12-30 |
|---|---|---|
| 0 | Singular in 20 of 20 draws | About 10¹¹: singular |
| 0.001 | 8750 | About 10⁴ |
| 0.01 | 916 | About 10³ |
| 0.03 | 336 | About 300 |
| 0.1 | 96.3 | About 100 |
| 0.178 (scale 1) | 55.6 | About 50 |

The condition number grows roughly as the inverse of the coupling amplitude, as the planning probe found, and the fit is singular without coupling. The singular directions are those of plan section 4.6: tested in `test_calibration.py` for zero coupling with and without position errors.

A second, independent implementation of the calibration-limited bound, written and run outside this repository on 2026-12-31, agrees with `calibration_limited_crb` to 3e-5.

These condition numbers are those of the data Jacobian at the true errors, so they do not depend on the solver of the fit. The probe's column "plain fit: largest error" does, in the singular rows: the fit's position along the null direction is arbitrary there. That column was not recorded above. After the solver change of §5b, `scripts/d1_identifiability.py --quick` ran without error.

## 5b · The D2 quick run and the calibration solver (Track D, D2, 2026-12-31)

The first quick run (`d2-v1`, `data\track_d\d2-v1-quick`, kept as it is) failed its data check "Common random numbers". The regularized fit's columns were identical in all 12 Study 1 cells, but the plain fit's columns took 4 different versions, although every cell fits the same captures. Probes, each a few seconds, found the cause:

| Probe | Finding |
|---|---|
| The plain fit of Study 1, trial 2, five times in one process | 65 evaluations the first time, 67 every later time (condition numbers 1756.550489… and 1756.550565…) |
| The residual function's outputs along the two paths | identical at the first evaluations; the solver's next step differed. The fit's inputs and residual code are deterministic; SciPy's `lm` (MINPACK) is not, here |
| `scipy.optimize.leastsq` (the same MINPACK code) | the same behavior; a small rank-deficient test problem was deterministic |
| Two processes, five fits each, with unrelated memory use between them, 30 trials per solver | `lm`'s plain fit differed in 1 of 30 trials; `trf`'s in 0 of 30; the regularized fit with either solver in 0 of 30 |
| `lm` in three fresh processes, the fit of trial 2 followed by a second fit | the result differed between the processes themselves (65 or 67 evaluations), and between the two fits in one of them; `trf` gave 49 evaluations in both fresh processes tried |
| Convergence and time | in the quick run's trials both solvers reach the evaluation cap in the same trials; `trf` is about 30% slower (656 against 497 ms per plain fit in Study 1) |

A likely mechanism, not proven: last-bit differences inside the compiled MINPACK code that depend on the process's memory layout, which the nearly singular plain fit (plan §4.6) amplifies along its null direction, while the well-conditioned regularized fit does not. `d2-v2` uses `trf`, fits each condition once, and checks in every fit task that the fit repeats bit for bit (plan §5.10, the change of 2026-12-31).

The recorded `d2-v2` quick run (`data\track_d\d2-v2-quick`, made with the committed code, 34 s with 7 workers) passed every data check, including "Fits repeatable" in its 3 fit tasks, with exit code 0. Earlier quick runs with 1, 3 and 7 workers gave byte-identical cell files. Their manifest and report differ only where the final commit changed them: the solver and trials per fit task in the manifest, and an escaped pipe in the report. The recorded run estimates the main run at 12.0 CPU-hours (cells 9.1, fits 2.8), about 1.7 hours with 7 workers. The time depends on the laptop's load: the earlier 7-worker run estimated 19.0 CPU-hours (2.7 hours), and the runs with 1 and 3 workers 9.7 and 8.8 CPU-hours.

## 5c · The D2 main run and the gate (Track D, D2, 2027-01-01)

The author made the main run `data\track_d\d2-v2` in PowerShell at commit `360ea34`: 348 cells of 1,000 trials, seed 20261231, 6 workers, one invocation of 2.31 hours (Python 3.12.9, NumPy 2.4.4, SciPy 1.17.1). Its source digest equals that of the checked-out code.

| Check | Result |
|---|---|
| The ten data checks, in the diagnostic's `report.md` and recomputed by the analysis | all pass |
| The gate, recomputed from the raw CSV files by a separately written script | all six ratios, outlier rates and decisions match |
| The gate, recomputed by a scratch script that does not import `radar_sim`: its own CSV reading, sorted matching, outlier rule, pooled ratio √(Σe²/ΣB) and bootstrap (another generator) | point values equal to 1e-12; intervals within 0.005 |
| The quick run `d2-v2-quick` (commit `04db44f`, 7 workers, fit tasks of 10 trials) against the main run | its 16 cell files equal the first 10 rows of the same cells, byte for byte |
| The analysis written into the run folder against one written to a scratch folder | identical `analysis.md` and `analysis.json` |

The gate fails: method 5b's RMSE is 0.98 to 1.26 times the calibration-limited bound in the six gate cells (the highest upper limit is 1.33), and neither 5b nor the oracle has an outlier there. The result and its limits are in [`docs/TRACK_D_FINDING.md`](TRACK_D_FINDING.md).

These results were made before the audit C1 fix (§1b), which changes methods 1, 2, 4a and 4b, not the gate's method 5b, the oracle or the bounds. They were not rerun.

## 5d · The scorer on another machine (2027-01-01)

The scorer's first version, `score-v1`, accepted a rebuilt trial only if the SHA-256 digest of its covariance matched the recorded one. That needs bit-identical floating point. On a clean Linux install (Python 3.13, NumPy 2.6.0) the author found that `examples/my_estimator.py --quick` stopped at trial 2 of the first condition, and 4 tests failed. Over 200 trials of two cells, only 109 and 60 digests matched, yet every angle was equal and the bound differed by at most 2e-13. The last bits of a covariance differ between machines, for example through the linear-algebra library or vectorized math functions; the digest changes with them.

`score-v2` compares numbers instead, each to a relative 1e-9, one check for each random draw of a trial:

| Draw | Recorded number compared |
|---|---|
| Angles | the true angles |
| Signals | `signal_power_ratio`, the realized source power over its setting |
| Noise | `noise_power_ratio`, the realized noise power over its setting |
| Array errors | the calibration-limited bound (which also depends on the angles) |
| Calibration | `cal_snr_ratio`, the realized calibration SNR over its setting (which also depends on the array) |

The packaged extract gained the three ratio columns, copied as text from the recorded `d2-v2` run; the other columns are unchanged, and the digest column is gone. The benchmark itself keeps its digest, because there it compares what the methods of one run on one machine received. Results therefore agree between machines up to rounding.

| Check | Result |
|---|---|
| The author's machine, with the check relaxed: calibrated maximum likelihood passed in as a user estimator | all six recorded results |
| The Windows laptop: the first 100 trials of each of the six cells | all pass; every compared number equal to the recorded one exactly |
| The same, each stream replaced by another generator in turn, 20 trials of a one-source and a two-source cell | always named by exactly the numbers that depend on that stream |
| Margin: the smallest relative change of a compared number between two neighbouring recorded trials | 4.5e-6 (`cal_snr_ratio`), 4,500 times the tolerance; a typical realized power changes by a few percent |
| The example estimator, full run on the Windows laptop | the same table as with `score-v1`, in 52 s instead of about 20 s: the check costs about 10 ms per trial, nearly all of it for the bound |

## 6 · What is not validated

* Absolute agreement with any hardware, measured data, or commercial simulator; no measured radar data is used anywhere.
* The machine-learning conclusions beyond the synthetic generator. This includes the Track D finding, which holds only in the simulated conditions listed in [`docs/TRACK_D_FINDING.md`](TRACK_D_FINDING.md) §2.
* Antenna patterns, array errors beyond the D1 model (gain, phase, axial position, reciprocal neighbor coupling), crosstalk, platform motion beyond Ward's idealized model, or real clutter statistics. See `docs/MODEL_AND_LIMITS.md`.

## 7 · Code audit

[`docs/RADAR_SIM_AUDIT.md`](RADAR_SIM_AUDIT.md) (2026-12-30) audits all 14 modules line by line. It checks every data generator against an independent reference, for example the two-source Cramér-Rao bound against a numerical Slepian-Bangs Fisher matrix (equal within 1.2e-10). Those probes are scratch scripts, not part of `pytest`. No finding changes a recorded result. The audit lists one modeling limitation (circulant clutter) and five edge cases, each with a fix that belongs in a later pull request. The five edge cases (B2 to B6) were fixed on 2027-01-01 (§1b); the clutter limitation (B1) stays open.

[`docs/TRACK_D_D1_AUDIT.md`](TRACK_D_D1_AUDIT.md) (2026-12-31) audits the code that stage D1 of Track D adds or changes.

[`docs/TRACK_D_D2_AUDIT.md`](TRACK_D_D2_AUDIT.md) (2027-01-01) audits the stage D2 tools and the recorded `d2-v2` quick run (plan §5.1 item 5). Scratch probes rebuilt the quick run's data independently:
- the covariance of all 160 trials, bit for bit;
- every fit, exactly;
- the Cramér-Rao bound, to 3.7e-10;
- all eight methods' estimates, by brute-force search;
- the report's outlier rates.

Over 2,000 trials per cell they also checked the generated data's statistics. The audit has four findings, none high. C1 (low; fixed on 2027-01-01 after the main run, §1b): `spectrum_doa` could return the edge of its refinement window, in 1 of 260 Bartlett estimates. C2 (info): the one-angle-at-a-time ML refinement can stop on a ridge, seen only with the singular plain fit in outlier trials. Neither affects the gate's method 5b, the oracle or the bounds. Both stayed open for the pull request with audit B2 to B6, so the main run kept benchmark `d2-v2`; its `analysis.md` states C1 as a known limit of methods 1, 2, 4a and 4b. That pull request fixed C1 (benchmark `d2-v3`, not run); the `d2-v2` results were made before the fix and are kept. C2 stays open. C3 (the unit of the fits' error column) and C4 (the analysis now refuses a cell file whose trials are not 0 to T − 1 in order) were fixed on 2027-01-01, before the main run, with no change of data, settings or limits.

# DOA estimation with array errors: algorithm and model

**Status, 2027-01-01.** This document explains the models and algorithms of
Track D of the [ML plan](ML_RADAR_DETECTION_PROPOSAL.md).

- Sections 3 and 4 describe the array code that existed before Track D, in
  [`radar_sim.array`](../../src/radar_sim/array.py).
- Sections 5 to 8 describe stage D1 (array model, calibration, bounds,
  maximum likelihood), verified on 2026-12-31.
- Sections 9 and 10 describe stage D2 (the diagnostic, its metrics and the
  gate), benchmark `d2-v2`. Its main run was made on 2027-01-01, and the
  gate failed: no useful room for ML in the tested conditions
  ([`TRACK_D_FINDING.md`](../TRACK_D_FINDING.md)). D3 does not start.
- The audit fixes of 2027-01-01 (B2 to B6 and C1) change `pick_peaks` and
  `music_doa_single` (§4) and the spectrum refinement (§8). The C1 fix
  makes the benchmark `d2-v3`, which has not been run; the recorded
  `d2-v2` results were made before it.
- Each phase updates this document with what it implemented (plan §2.2
  item 12).

Everything here is a software simulation, not measured hardware.

## 1. The problem

A line array of 8 elements receives one to three narrowband sources, and
the number of sources is known. The task is to estimate their directions of
arrival (DOA).

A real array has errors: element gains, phases and positions differ from
the design, and neighboring elements couple. The only information about
them is a short calibration (plan §2.3). Track D asks whether a learned
estimator could beat the strongest classical method, which is maximum
likelihood with an array model fitted to that calibration.

```mermaid
flowchart LR
    SRC["Sources<br/>1 to 3, known count"] --> ARR["Array with errors<br/>gain, phase, position, coupling"]
    ARR --> SNAP["Snapshots<br/>plus noise"]
    SNAP --> EST["DOA estimator<br/>Bartlett, MUSIC, maximum likelihood"]
    CAL["Calibration captures<br/>-40°, 0°, +40°"] --> FIT["Calibration fit<br/>plain or regularized"]
    FIT -->|array model| EST
    EST --> ANG["Angle estimates"]
```

| Method | Array model it uses | Role |
|---|---|---|
| Bartlett, MUSIC and maximum likelihood with the ideal model | Ideal | What ignoring the errors costs |
| Calibrated MUSIC and calibrated maximum likelihood | Fitted to the calibration data | The classical methods to beat. Calibrated maximum likelihood with the regularized fit decides the gate |
| Oracle | The true array, known only in simulation | Shows the cost of imperfect calibration |
| Two bounds | The true array known; or unknown, limited by the calibration | Reference levels for the accuracy |

## 2. Words used here

| Word | Meaning |
|---|---|
| Snapshot | One complex sample of all 8 elements at one time |
| Steering vector a(θ) | The response of each element to a unit plane wave from angle θ |
| Array model | A rule that gives a(θ) for every θ: ideal, fitted (calibrated) or true |
| Array errors | Per-element gain, phase and position errors, and coupling between neighbors |
| Scale | One factor (0, 0.5, 1 or 2) on the ranges of all error types that are on |
| Calibration capture | 100 snapshots of one source at a known angle (−40°, 0° or +40°), at 20 dB SNR |
| Plain fit, regularized fit | The two calibration fits (§6) |
| Oracle | Maximum likelihood with the true array |
| Outlier | A trial in which any source's error exceeds 6.4°, or the method finds too few peaks |
| Threshold SNR | The lowest SNR from which the outlier rate stays below 5% |
| Cramér-Rao bound | The smallest variance that an unbiased estimator can reach |
| Calibration-limited bound | A Cramér-Rao-type bound that treats the array errors as unknown (§7) |

## 3. Signal model (implemented)

Element k sits at x_k = k d, with spacing d = 0.5 wavelength. A plane wave
from angle θ, measured from broadside, reaches element k with the phase
2π x_k sin θ, so the ideal steering vector is

a(θ)_k = exp(+j 2π x_k sin θ)   (`steering_vector`).

With K sources, snapshot t is

x(t) = A s(t) + n(t),   A = [a(θ₁) … a(θ_K)],

with source signals s(t) and white noise n(t) of power σ². Its covariance
is R = A P Aᴴ + σ² I, where P is the source covariance.

- `simulate_snapshots` draws complex Gaussian sources, uncorrelated or fully
  coherent, plus white complex Gaussian noise.
- `sample_covariance` forms R̂ = (1/N) Σₜ x(t) x(t)ᴴ from N snapshots.

## 4. Classical estimators that exist (implemented)

| Estimator | Function | Spectrum or criterion | Notes |
|---|---|---|---|
| Bartlett | `bartlett_spectrum` | aᴴ R̂ a / N² | Resolves sources about one beamwidth apart: 12.7° at broadside for 8 elements |
| MVDR (Capon) | `mvdr_spectrum` | 1 / (aᴴ R̂⁻¹ a), with optional diagonal loading | |
| MUSIC | `music_spectrum`, `music_doa_single` | 1 / ‖E_nᴴ a‖², where E_n holds the noise eigenvectors | Resolves closer sources; breaks down at low SNR |
| Forward-backward averaging | `forward_backward` | ½ (R̂ + J R̂* J), J the exchange matrix | Valid only for an ideal, centro-symmetric array |
| Spatial smoothing | `spatial_smoothing` | The average covariance of all shifted subarrays | Decorrelates coherent sources; needs a shift-invariant array |
| Stochastic Cramér-Rao bound | `stochastic_crb` | σ²/(2N) {Re[(Dᴴ P⊥_A D) ⊙ (P Aᴴ R⁻¹ A P)ᵀ]}⁻¹, D = da/dθ | Ideal line array only; uncorrelated sources |

`music_doa_single` searches the full field of view (−90° to +90°) on a
coarse grid and then refines around the best point. Its test checks that
its RMSE lies within 0.9 to 1.15 of the bound at 10 dB
([`VALIDATION.md`](../VALIDATION.md)). Since the audit fixes of
2027-01-01 its fine grid stays inside [−90°, 90°] (B5), and `pick_peaks`
also counts maxima on the grid ends, with the keyword `wrap` joining the
two ends when they are one direction (B4).

## 5. Array model and array errors (implemented, D1: `array_model`)

The true steering vector is

a(θ) = G C a₀(θ; x + δ),

- a₀(θ; x + δ): the ideal phases at the perturbed positions x + δ, along
  the array axis;
- C: reciprocal neighbor coupling. It is the identity plus one coefficient
  c_k on both off-diagonal entries of each neighbor pair (k, k + 1);
- G = diag(g): the complex receiver gains.

| Error | Range at scale 1 | Distribution |
|---|---|---|
| Gain | ±1 dB | Uniform in dB of amplitude |
| Phase | ±10° | Uniform |
| Position | ±0.05 wavelength | Uniform |
| Coupling | Amplitude up to 0.178 (−15 dB) | Amplitude uniform, phase uniform |

With every error off, the model gives today's steering vectors bit for bit
(plan §2.2 item 2): an ideal `ArrayModel` calls `steering_vector` itself.

- **Parameters.** `parameter_derivatives` gives ∂a/∂η for the 35
  calibration parameters (§6), analytically: e_k a_k for a log-gain, j e_k a_k
  for a phase, G C (j 2π sin θ e_k a₀,k) for a position, and G (E + Eᵀ) a₀
  (and j times it) for a coupling part. `steering_derivative` gives ∂a/∂θ.
- **Draws.** `draw_array_errors` always draws all four types, in a fixed
  order, and then discards those that are off, so a switch changes no
  other draw. Scale 0 gives the ideal model.
- **Reference element.** `reference_model` rewrites a model with zero
  errors on element 0. Its steering vectors are the true ones divided by
  g₀ e^{j2πδ₀ sin θ}: the same directions, so the same projectors.
- **Prior.** `scale1_prior_covariance` is σ²(I + 11ᵀ) per relative element
  type (element 0 has errors too) and A²/6 per coupling part.

## 6. Calibration (implemented, D1: `calibration`)

Each calibration capture gives an estimate of the steering vector at its
known angle: the principal eigenvector v̂ᵢ of the capture's sample
covariance. The fit adjusts 35 error parameters η, measured relative to
element 0, so that the model's steering vectors match these estimates up to
each capture's unknown complex amplitude.

| Fit | Minimizes | Meaning |
|---|---|---|
| Plain | Σᵢ ‖P⊥ᵢ(η) v̂ᵢ‖² | Least squares. Singular where the data cannot separate two parameters |
| Regularized | Σᵢ ‖P⊥ᵢ(η) v̂ᵢ‖² / sᵢ² + ½ ηᵀ Σ₁⁻¹ η | Maximum a posteriori: each residual is weighted by its expected noise sᵢ², and the Gaussian prior Σ₁ has the scale-1 error variances |

**Why the prior matters.** With three captures, weak coupling cannot be
told apart from position errors. To first order, two changes cancel:

- raising the real part of the coupling on pairs 0–1, 2–3, 4–5 and 6–7;
- raising the positions of elements 1, 3, 5 and 7, by 0.446 wavelength per
  unit of coupling.

This direction is exact only when the position errors are zero. With
position errors the fit is still singular at zero coupling, along a
different direction, which the conditioning report lists (correction of
2026-12-31).

At zero coupling the plain fit is singular. Its
condition number falls roughly as the inverse of the coupling amplitude,
from about 10⁴ at 0.001 to about 50 at 0.178 (plan §4.6). The prior pins
the direction. The plan's §4.6 gives the weights, the prior's standard
deviations and the tests.

**How it is computed.**

- The capture amplitude is removed in closed form: rᵢ = v̂ᵢ − a cᵢ with
  cᵢ = aᴴv̂ᵢ / aᴴa. The Jacobian is analytic:
  ∂c/∂η_m = d_mᴴv̂/aᴴa − (aᴴv̂) 2 Re(aᴴd_m)/(aᴴa)², ∂r = −(d c + a ∂c).
- Real and imaginary parts are stacked; SciPy's trust-region reflective
  solver (`least_squares`, method `trf`) minimizes the sum of squares from
  η = 0, with tolerances of 10⁻¹⁴ and at most 2,000 evaluations. The prior
  enters as extra rows L⁻¹η/√2 with Σ₁ = LLᵀ.
- **Why not Levenberg-Marquardt.** SciPy's `lm` (MINPACK) was the solver
  until 2026-12-31. On the nearly singular plain fit (zero coupling) it took
  different paths from the same inputs, 65 or 67 evaluations, depending on
  what the process had computed before, even between fresh processes. The
  D2 quick run showed it as plain fits that differed between cells of one
  condition. `trf` repeated its fits bit for bit in every test, in 30 of 30
  stress trials (two processes, five fits each, with unrelated memory use in
  between), where `lm` differed in 1 of 30. In the quick run's trials both
  solvers failed to converge in the same trials, which reach the
  evaluation cap. `trf` is about 30% slower.
- **Noise weight.** sᵢ² = λ₁σ² / (N (λ₁ − σ²)²) is the variance of each of
  the seven components of v̂ᵢ orthogonal to v, so E‖v̂ᵢ − v‖² = 7 sᵢ² after
  phase alignment (not 8 sᵢ²: the component along v does not vary to first
  order).
- **Conditioning report.** The singular values of the data Jacobian with
  its columns scaled by the prior standard deviations, the condition
  number, and every direction whose relative singular value is below 10⁻⁸
  plus the three weakest, each in named parameters.

## 7. Bounds (implemented, D1: `array.stochastic_crb`, `calibration`)

- **Stochastic Cramér-Rao bound for any array model.** The formula of §4,
  with D = da/dθ taken from the array model. It holds when the array is
  known exactly.
- **Calibration-limited bound.** A hybrid Cramér-Rao bound on the angles in
  which the 35 error parameters are unknown. Its information has three
  parts: the Gaussian error prior, the three calibration captures, and the
  trial's own snapshots. Each data part follows the Slepian-Bangs formula
  J_mn = N tr(R⁻¹ ∂R/∂m R⁻¹ ∂R/∂n). The source covariances and noise powers
  are unknown too. It is approximate, because the true errors are uniform,
  not Gaussian (plan §4.7). It is computed on the reference model (§5); the
  trial's source covariance becomes S⁻¹PS⁻ᴴ and each capture's power
  p_c/|s_c|², where s is the scalar per angle between the two models, so
  every covariance stays that of the true array.

## 8. Maximum-likelihood DOA (implemented, D1: `doa`)

Deterministic maximum likelihood for K known sources maximizes

tr(P_A R̂),   P_A = A (AᴴA)⁻¹ Aᴴ,

over the K angles. P_A projects onto the span of the K steering vectors.

- **One source.** The criterion is aᴴ R̂ a / aᴴa, so for the ideal array it
  peaks where the Bartlett spectrum peaks.
- **Coherent sources.** Maximum likelihood needs no spatial smoothing for
  them, unlike MUSIC.
- **Search.** A global coarse grid over −90° to +90° (0.5°), then local
  refinement (±0.5°, 0.005° steps), one angle at a time, until no angle
  moves. One source: every grid point. Two sources: every pair, with the
  closed form tr(G⁻¹Q) = (g_jj q_ii + g_ii q_jj − 2 Re(g_ij q_ji)) /
  (g_ii g_jj − |g_ij|²). Three sources: alternating projection on the grid,
  with tr(P_[B a] R) = tr(P_B R) + aᴴP⊥RP⊥a / aᴴP⊥a.
- **Grid ends (audit B4, B5).** When a(−90°) = a(+90°), as on an ideal
  array at half-wavelength spacing, the two ends are one grid point and a
  local window continues across them. Otherwise each end is a grid point
  with one neighbor. Local windows are clipped to [−90°, 90°], so no
  estimate leaves the field of view.
- **Spectrum peaks.** `spectrum_doa` takes the highest local maxima of any
  spectrum (Bartlett, MUSIC) on the same kind of grid, each refined
  locally. MUSIC with an array model normalizes the null spectrum by ‖a‖².
- **Refinement to a local maximum (audit C1, fixed 2027-01-01).**
  `window_peak` takes the largest value of the local window, unless it lies
  on an open edge of the window, where the spectrum continues beyond it.
  There it is on the slope of a higher neighbouring peak, so the highest
  local maximum inside the window is taken instead, or the coarse peak if
  there is none. Before the fix the largest value was taken even on an
  open edge; benchmark `d2-v2` has that behaviour.

## 9. The D2 diagnostic (implemented, D2: `doa_diagnostic`; main run 2027-01-01)

The diagnostic measures the eight methods of §1 in many conditions, with
the frozen settings of plan §5.10 (benchmark version `d2-v2`). Changing any
of them needs a new benchmark version. `d2-v2` replaced `d2-v1` on
2026-12-31, before any full run: the fits use `trf` (§6) and run once per
condition (§9.6), and the data check "Fits repeatable" was added (§9.5).
`d2-v3` (2027-01-01, not run) differs from `d2-v2` only in the C1 fix of
the spectrum refinement (§8), which changes methods 1, 2, 4a and 4b. The
recorded runs are `d2-v2`.

| Study | Array | Question | Cells |
|---|---|---|---|
| Study 1 | Perfect | Where does each method break down (threshold SNR)? | 252: SNR −20 to +20 dB in 2 dB steps × 20 or 200 snapshots × one source, or two 6.4° or 12.8° apart × center width ±2° or ±60° |
| Study 2 | Errors of each type alone and all together, at scale 0.5, 1 and 2, plus scale 0 | What do the errors cost, after calibration? | 96: 16 conditions × SNR 0, 10 and 20 dB × one source, or two 12.8° apart; 100 snapshots; width ±60° |

A cell has 1,000 trials. Its ID names its factors, for example
`s1_c02_two06.4_k020_snr+00` (Study 1, width ±2°, two sources 6.4° apart,
20 snapshots, 0 dB) or `s2_all_x1.0_two12.8_snr+10` (Study 2, all error
types at scale 1, two sources 12.8° apart, 10 dB).

### 9.1 One trial

```mermaid
flowchart TD
    S["Five random streams<br/>from (study, trial)"] --> ANG["Angles: c = w u<br/>sources at c -/+ sep/2"]
    S --> ERR["True array<br/>errors of the cell's types, times its scale"]
    S --> SIG["Snapshots X = A sqrt(p) S + N<br/>R = X X^H / K"]
    S --> CAL["Calibration captures<br/>-40, 0, +40 deg, 20 dB, 100 snapshots"]
    ERR --> SIG
    ERR --> CAL
    CAL --> FITS["Plain fit and regularized fit"]
    SIG --> M["8 methods, all on the same R"]
    FITS --> M
    ERR --> M
    ERR --> B["Bounds: CRB, calibration-limited bound"]
    M --> ROW["One row of the cell's table"]
    B --> ROW
```

1. **Angles.** The center is c = w u, with u uniform on [−1, 1]. One source
   sits at c; two sources at c − Δ/2 and c + Δ/2.
2. **True array.** `draw_array_errors` with the cell's error types and
   scale (§5). In Study 1 and at scale 0 it is the ideal array.
3. **Snapshots.** Unit-power complex Gaussian signals (2 × 200) and noise
   (8 × 200) are drawn. The cell uses the first k rows and the first K
   columns: X = A(θ) √p S + σ N, with p the source power for the cell's SNR
   and σ² = 1. Every method gets R̂ = X Xᴴ / K.
4. **Calibration.** New captures of the true array in every trial, by the
   calibration rule (plan §2.3), and both fits of §6. The captures are the
   same in every cell of a condition, so the fits are computed once per
   condition and trial, in the run's first step (§9.6), and each cell
   rebuilds both fitted arrays from the saved parameters, bit for bit. A fit
   that did not converge is used as it is; its convergence flag is recorded.
5. **Methods.** The eight estimates; each method's input covariance is
   digested and compared with R̂'s digest.
6. **Bounds.** Per source, in deg²: the Cramér-Rao bound for the true array,
   and the calibration-limited bound with the prior s² Σ₁ of the scale under
   test (plan §8 item 14). At scale 0 the two are the same.

### 9.2 Random numbers

Each trial has five named streams: angles, signals, noise, array errors and
calibration. Stream j of trial t in study s is
`default_rng(SeedSequence(20261231, spawn_key=(s, t, j)))`.

- A stream depends only on the study, the trial and its name: never on the
  cell, the order of the cells or the number of workers.
- **Common random numbers.** Trial t of a study uses the same draws in every
  cell; the cell only scales them or uses part of them:
  - the same u in every cell, so c / w is the same;
  - the same signals and noise, of which a cell uses the first source and
    the first 20 or 100 of the 200 snapshots;
  - the same error draws, scaled; switching a type off discards its draws
    and changes no other draw (§5);
  - the same calibration captures, so the same fits in every cell of a
    condition (study, error set, scale).

  Differences between SNRs, scales and error sets therefore come from the
  factor, not from new luck. A data check confirms both points.

### 9.3 Methods

| No. | Method | Array model | Covariance |
|---|---|---|---|
| 1 | Bartlett | Ideal | R̂ |
| 2 | MUSIC | Ideal | Forward-backward average of R̂ |
| 3 | Maximum likelihood | Ideal | R̂ |
| 4a, 4b | MUSIC | Plain fit, regularized fit | R̂ (forward-backward averaging needs an ideal array, plan §8 item 1) |
| 5a, 5b | Maximum likelihood | Plain fit, regularized fit | R̂ |
| 6 | Oracle: maximum likelihood | True array | R̂ |

The searches use D1's defaults (§8). Method 5b is the classical side of the
gate.

### 9.4 The per-trial table

One CSV per cell, one row per trial, floats written with their shortest
exact text. Columns:

| Columns | Content |
|---|---|
| `trial`, `true_0`, `true_1`, `center`, `inside_span` | Trial number, sorted true angles (NaN for a missing second source), center, every source within ±40° |
| `signal_power_ratio`, `noise_power_ratio` | Realized powers of the unit draws used, over 1 |
| `cal_rule_ok`, `cal_snr_ratio` | The captures follow the rule; mean of (λ₁ − σ̂²) / (p ‖a‖²) over the three captures |
| `err_<type>_max`, `err_<type>_ms` | Largest magnitude and mean square of each error type of the true array (dB, deg, wavelength, \|c\|) |
| `plain_*`, `reg_*` | Each fit: converged (0 or 1), residual evaluations, condition number, and the largest parameter error \|η̂ − η\| in units of `scale1_prior_std`, the per-element scale-1 standard deviation σ of its type. The condition numbers (§6) are scaled the same way. For gain, phase and position the parameters are relative to element 0, so their own prior standard deviation is √2 σ (the diagonal of Σ₁) |
| `fits_repeatable` | 1 if the fit task behind this trial's fits repeated its first fit bit for bit (§9.5) |
| `crb_0`, `crb_1`, `clb_0`, `clb_1` | Both bounds per source (deg²) |
| `input_digest`, `inputs_identical` | Digest of R̂; 1 if every method received it |
| `<method>_found`, `<method>_0`, `<method>_1` | Number of estimates and the sorted estimates (NaN where none) |

### 9.5 Data checks

`report.md` opens with them, and the analysis recomputes them. A run passes
a check if every cell passes it; the gate is not read on a run that fails
one. T is the number of trials, k the number of sources, K the number of
snapshots, s the scale and W the scale-1 range.

| Check | Limit | Where the standard error comes from |
|---|---|---|
| No NaN | None outside the padding; estimate slots filled exactly up to the number found; bounds finite and positive | — |
| Angles | \|c\| ≤ w; separation equal to Δ to 1e-9°; mean of c / w within 5 SE of 0 | u uniform on [−1, 1] has variance 1/3, so SE = 1/√(3T) |
| Realized SNR | Mean source and noise power ratios within 5 SE of 1 | \|z\|² of a unit complex Gaussian has mean 1 and variance 1; kKT source values give SE = 1/√(kKT), 8KT noise values SE = 1/√(8KT) |
| Array errors | Zero for types that are off; for types that are on, every value within sW and the mean square within 5 SE of (sW)²/3 | x uniform on [−sW, sW] (or \|c\| on [0, sW]) has E x² = (sW)²/3 and var x² = 4(sW)⁴/45; M = 8 values per array (7 for coupling) give SE = (sW)² √(4/45) / √(MT) |
| Calibration | Captures at −40°, 0°, +40° with 100 snapshots; mean ratio within 5 SE of 1 | The ratio is close to the capture's realized source power, the mean of 100 unit values; 300 values per trial give SE = 1/√(300T). The noise terms add a relative variance of about 2/(K p‖a‖²) ≈ 3·10⁻⁵ and a bias of about 10⁻⁴, small against 1.8·10⁻³ at T = 1,000 |
| Identical inputs | Every method received R̂ | — |
| Study 1 oracle | Equal to method 3 exactly: the true array is the ideal one | — |
| Bounds | Calibration-limited bound ≥ Cramér-Rao bound (to 1e-9 relative), equal at scale 0 | Not knowing the errors can only lose information |
| Fits repeatable (`d2-v2`) | Each fit task fits its first trial a second time, after the rest of its block; both results bit-identical | A fit that depends on the process's earlier work would differ here, as `lm`'s did (§6) |
| Common random numbers | c / w equal in every cell of a study (to 1e-12); fits equal in every cell of a condition | — |

### 9.6 Checkpoint and resume (`checkpoint`)

A full run takes hours. Each finished task is kept on disk at once, so a
stop loses at most the tasks that were running (plan §2.2 item 13).

```mermaid
flowchart TD
    O{"Checkpoint folder<br/>exists?"} -->|no| N["Create it, write the fingerprint"]
    O -->|yes, no --resume| R1["Refuse"]
    O -->|yes, --resume| F{"Same fingerprint?"}
    F -->|no| R2["Refuse"]
    F -->|yes| L["Load finished tasks;<br/>set damaged files aside"]
    N --> FIT["Step 1: the missing fit tasks;<br/>save each one at once"]
    L --> FIT
    FIT --> RUN["Step 2: the missing cells, each reading<br/>its condition's fits; save each one at once"]
    RUN --> W["Write outputs to output.partial"]
    W --> V["Read every file back and compare"]
    V --> P["Rename output.partial to output"]
    P --> D["Delete the checkpoint"]
```

- **Tasks, in two steps.**
  1. **Fit tasks**: both fits of 50 trials of one condition, then the
     block's first trial fitted once more (the check "Fits repeatable").
     17 conditions × 20 blocks = 340 tasks. Key:
     `fits_<condition>_t<first>-<last>`, for example
     `fits_s2_all_x1.0_t0050-0099`. About 1 to 2 minutes without coupling
     (the plain fit is nearly singular, 1.2 to 2.1 s per trial), 7 seconds
     with it.
  2. **Cells**: one cell; 40 seconds to 3 minutes at 1,000 trials. It reads
     its condition's fits with `Checkpoint.read`, which refuses a missing,
     foreign or incomplete file. Each step's call of `run_tasks` names the
     other step's keys (`other_keys`), so neither takes the other's files
     for foreign ones.
- **Fingerprint.** The run's `manifest.json`: settings, cells, seed, git
  commit, a digest of the package source and the versions, and the command
  without `--output`, `--workers` and `--resume`. No timestamps. Every task
  file stores the fingerprint's digest and its own key.
- **Atomic writes.** Each file is written to `<name>.tmp`, flushed, synced to
  the disk and renamed over its real name; the folder is synced where the
  system allows it. A rename is atomic, so a stop never leaves half a file
  under a real name.
- **Damaged files.** A task file that cannot be read, names another key or
  fingerprint, or is incomplete is renamed `.damaged`, reported, and its
  task runs again.
- **Workers.** With more than one, tasks run in processes started with
  `spawn`, each with one BLAS thread (a multi-threaded BLAS may sum in
  another order and change the last digits). The command-line process also
  sets one thread before NumPy loads.
- **Progress.** One line per finished task: the count, the task, a summary
  (a fit task: both fits' convergence and "repeatable" or "NOT REPEATABLE";
  a cell: method 5b's and the oracle's outliers), the time so far and the
  time left (this step's mean time per task times the tasks missing).

**Why a resumed run is byte-identical.** A fit task's result depends only on
its condition and its trials' streams; a cell's on its own factors, its
trials' streams and its condition's saved fits. The outputs are computed
only from the saved results, and the run uses the values as they read back
from their task files, exactly as a resumed run loads them. No repeatable
file holds a time; run times and memory go to `performance.json` only. The
tests compare a stopped and resumed run, a killed and resumed run, a run
with a damaged cell file, a run with a damaged fit file and a two-worker run
with an uninterrupted one, file by file. The quick run of 2026-12-31 gave
the same files with 1, 3 and 7 workers.

## 10. Metrics, intervals and the gate (implemented, D2: `doa_metrics`, `doa_analysis`)

### 10.1 Point metrics

| Metric | Rule | Why |
|---|---|---|
| Matching | Sort the estimates and the true angles, then pair them | In one dimension this minimizes the total squared error (rearrangement inequality); a missing estimate sorts last |
| Outlier | Any source's error above 6.4° in magnitude, a missing estimate, or fewer estimates than sources | 6.4° is half the broadside beamwidth |
| Outlier rate | Outliers over trials, with the 95% Wilson score interval (z = 1.959964) | The Wilson interval stays inside [0, 1] and works at rates near 0 |
| RMSE | √(Σe² / n) over the non-outlier trials, pooled over sources | |
| Ratio to the bound | √(Σe² / ΣB) over the same trials and sources | Pooled: a mean of per-trial ratios would weight the trials with small bounds more |
| Ratio to the oracle | RMSE over the oracle's RMSE, each over its own non-outlier trials | The cost of imperfect calibration; reported, not deciding |
| Bias | Mean error over the non-outlier trials, pooled over sources | |
| Ratio to the Cramér-Rao bound | As the ratio to the bound, with the known-array bound | For the sanity values of plan §5.8 |

The Wilson interval is the set of rates p with |x/n − p| ≤ z √(p(1 − p)/n):
centre (p̂ + z²/2n) / (1 + z²/n), half-width
z √(p̂(1 − p̂)/n + z²/4n²) / (1 + z²/n).

### 10.2 Paired bootstrap

The intervals of RMSE, the ratios, the bias, the rate difference to the
oracle and the threshold SNR come from one paired bootstrap over trials.

- 2,000 resamples of the T trial numbers, drawn with replacement from seed
  20261231, the same for every cell, method and SNR of the analysis.
  Because trial t is the same scene everywhere (§9.2), a resample compares
  methods, and SNRs, on the same scenes.
- **Row t is trial t.** The counts pair trials by their row, so the analysis
  refuses a cell file whose `trial` column is not 0 to T − 1 in order (audit
  C4). The diagnostic always writes them in that order; only an edited file
  could break the pairing.
- **Counts.** Row b of a 2,000 × T matrix C counts how often each trial was
  drawn in resample b. Every statistic above is a ratio of sums over trials,
  so its value in each resample is (C · per-trial sums) / (C · per-trial
  counts): one matrix product, equal to recomputing the statistic on each
  resampled set of trials (a test checks this).
- **Interval.** The values of rank floor(0.025 B) = 50 and
  ceil(0.975 B) − 1 = 1,949 (counted from 0) of the sorted resampled values.
  Resamples where the statistic is undefined (no trial kept) are left out;
  infinite thresholds are kept.

### 10.3 Threshold SNR

On each Study 1 curve (width, source set, snapshots) and for each method:
walk down from +20 dB while the outlier rate stays below 5%. The threshold is
the lowest SNR reached; "above +20 dB" if the rate at +20 dB is 5% or more,
"at or below −20 dB" if it is below 5% everywhere. A rate of exactly 5% is
not below 5%. The bootstrap applies the same rule to each resample's rate
curve.

### 10.4 Calibration, calibrated span and sanity values

- **Calibration**, per condition: each fit's convergence rate with its
  Wilson interval, and the 5th, 50th and 95th percentiles (nearest rank) of
  its condition number and of its largest parameter error. The fits are the
  same in every cell of a condition, so its first cell is used.
- **Calibrated span**, for every cell of width ±60°: the share of trials
  with every source inside ±40°, and method 5b's outlier rate and RMSE
  inside and outside (plan §8 item 5). Outside the gate.
- **Sanity values**: the measured values next to the author's probes of
  plan §5.8. Nothing is tuned toward them.

### 10.5 The gate

On the six cells with every error type on at scale 1 (SNR 0, 10 and 20 dB,
one source or two 12.8° apart), method 5b leaves room for ML in a cell if:

- its RMSE ratio to the calibration-limited bound is at least 1.5 and the
  lower end of its interval is above 1.2; or
- its outlier rate is at least 0.05 above the oracle's and the lower end of
  the interval of the difference is above 0.

The gate passes if any cell has room. It is read only on a full run (all
348 cells, 1,000 trials, seed 20261231, not `--quick`) whose data checks all
pass; otherwise `analysis.md` says "Not read" and why, and gives no
decision. Several runs (for example Study 1 and Study 2 run separately) are
merged when their settings, code and versions are the same and no cell
appears twice.

After the data checks, `analysis.md` states the known limits of the run's
benchmark version (`doa_analysis.KNOWN_LIMITS`). For `d2-v2` that is audit
C1: the spectrum refinement of methods 1, 2, 4a and 4b can return the edge
of its ±0.5° window on the slope of a stronger peak, and the run was made
before the fix. The gate's method 5b uses the maximum-likelihood search
and is not affected. `d2-v3` has the fix and no known limit. The analysis
(`d2-analysis-v3`) reads both versions.

### 10.6 Figures (`scripts/doa_figures.py`)

| Figure | Shows |
|---|---|
| `fig1_outlier_rate_k020.png`, `fig1_outlier_rate_k200.png` | Study 1: outlier rate against SNR, one line per method; rows the center width, columns the source set; a dashed line at the 5% threshold rate |
| `fig2_rmse_ratio_one.png`, `fig2_rmse_ratio_two12.8.png` | Study 2, all error types: RMSE over the oracle's (left) and over the calibration-limited bound (right) against the error scale, one row per SNR, log axis; dashed lines at 1 and at the gate's 1.5 |
| `d2_readme_two12.8_snr+20.png` | The README's lead figure: two sources 12.8° apart at 20 dB, the RMSE in degrees against the error scale for methods 2 and 3 (no calibration) and 5b, and the calibration-limited bound as a dashed line (5b's RMSE over its ratio, valid because 5b keeps every trial there); one panel, large text, every line named at its end |

Each method keeps its color in figures 1 and 2. The lead figure shows three
methods only and uses the palette's first three colors. Every plotted value
is also in `analysis.md`.

### 10.7 Scoring another estimator (`doa_score`)

The finding invites a further question: can any estimator, learned or
classical, do better on the same trials? `doa_score.score_estimator` answers
it for one estimator at a time, with the benchmark's own trials, metrics and
reference.

**Contract.** The estimator is called once per trial as
`estimator(covariance, calibration, n_sources)`: the trial's 8 × 8 sample
covariance R̂ (100 snapshots), its `CalibrationData` (the three captures of
§6) and the source count k. The nominal array (8 elements, half a wavelength
apart) is public. The estimator returns at most k angles in degrees within
±90°; fewer means a lost source. More than k angles, NaN or an angle beyond
±90° stop the scoring with an error. It never receives the true array, the
true angles or the bounds.

**Same trials.** The scorer rebuilds trial t of a cell with
`doa_diagnostic.trial_inputs(cell, t, 20261231)`, as the benchmark did.
Before the estimator sees it, the rebuild must reproduce recorded numbers of
the trial to a relative 1e-9 (`SAME_TRIAL_RTOL`), one check for each of the
trial's five random draws:

| Draw | Recorded number |
|---|---|
| Angles | the true angles |
| Signals | the realized source power over its setting (`signal_power_ratio`) |
| Noise | the realized noise power over its setting (`noise_power_ratio`) |
| Array errors | the calibration-limited bound of each source |
| Calibration | the realized calibration SNR over its setting (`cal_snr_ratio`) |

Together they fix R̂ up to rounding. A mismatch, from another simulator
version or a damaged reference, stops the scoring and names the numbers that
differ, because scores on other trials would not be comparable. Results
agree between machines up to rounding. R̂ itself is not compared: the
benchmark's digest of it (§9.4) shows that every method of one run received
the same matrix, but it changes with the last bit, and the last bits differ
between machines. The first version, `score-v1`, compared that digest and
failed on another machine (`docs/VALIDATION.md` §5d). The check costs about
10 ms per trial, nearly all of it for the bound.

**Same metrics.** Errors, outliers, the RMSE and the ratio to the
calibration-limited bound come from `doa_metrics` exactly as in §10.1, with
the recorded bounds. Method 5b's score on the same trials comes from its
recorded estimates; over all 1,000 trials it equals the recorded analysis
to 1e-12 (bit for bit on the machine of the run).

**Reference.** The package holds an extract of the recorded main run for the
six gate cells (`src/radar_sim/reference/d2-v2/`, about 0.9 MB): per trial
the true angles, the three realized power ratios, the calibration-limited
bound of each source and method 5b's estimates, copied as text by
`extract_reference`. A run folder of the benchmark (`run_dir`) gives any of
the 348 cells. Benchmarks `d2-v2` and `d2-v3` are both accepted: they share
the trials, the bounds and method 5b, since C1 changed spectrum methods
only. The scorer's version is `score-v2`.

**Fair use.** The scored trials are public, so a score on them means little
if the estimator was tuned on them. Train and tune with other seeds
(`trial_inputs` takes any seed), then score once.

**The example** (`examples/my_estimator.py`) fits each element's gain, phase
and position error relative to element 0 in closed form. The principal
eigenvector v_c of capture c is the steering vector at θ_c up to a complex
factor, so q_ck = (v_ck / a0_k(θ_c)) / (v_c0 / a0_0(θ_c)) = (g_k / g_0)
exp(j2π(δ_k − δ_0) sin θ_c). The mean of ln|q_ck| over the captures gives
the log-gain, and a least-squares line through the phases of q_ck against
2π sin θ_c gives the phase (intercept) and the position (slope). Errors
relative to element 0 multiply each steering vector by one factor per angle,
which changes no estimate. The fit ignores coupling and uses no prior, so
MUSIC with it lies between MUSIC without calibration and method 5b: for two
sources at 20 dB, an RMSE of 0.71° against 0.090° for 5b (ratios to the
bound 10.2 and 1.26). With exact calibration data of an array without
coupling it recovers the errors to 1e-9 and the directions to 0.01°
(`tests/test_my_estimator.py`).

## 11. Roadmap and status

| Phase | Content | Status |
|---|---|---|
| PR 0 | The plan, Amendment 1, the commands file and this document | Merged |
| PR 1, stage D1 | §5 to §8 | Verified 2026-12-31 (54 D1 tests, 71 planted bugs caught); merged (#3) |
| PR 2, stage D2 | §9 and §10 | Benchmark `d2-v2` on `track-d-d2-diagnostic`: tests, planted bugs and the quick run passed 2026-12-31. Audit 2027-01-01 ([`TRACK_D_D2_AUDIT.md`](../TRACK_D_D2_AUDIT.md)): four findings, none high; C3 and C4 fixed the same day, C1 and C2 left for the PR with audit B2 to B6. Main run 2027-01-01 (2.31 h with 6 workers), every data check passed |
| Audit fixes | B2 to B6 ([`RADAR_SIM_AUDIT.md`](../RADAR_SIM_AUDIT.md)) and C1 | 2027-01-01, after the main run: a test and a planted bug each (117 in total). Benchmark `d2-v3` (C1), not run |
| Gate | Plan §6 | Failed 2027-01-01: method 5b within 1.26 times the calibration-limited bound, no outliers ([`TRACK_D_FINDING.md`](../TRACK_D_FINDING.md)) |
| README rework | The lead figure, `doa_score` (§10.7) and the example estimator | 2027-01-01, after the finding: tests and a planted bug each; no benchmark run. The same day the same-trial check moved from a digest to recorded numbers with a tolerance (`score-v2`), after it failed on another machine (129 planted bugs in total) |
| D3 | A learned estimator | Not started: the gate failed |

## 12. Results so far

- **Planning probe, 2026-12-30.** A noise-free probe of the calibration
  geometry found the null direction of §6 and the conditioning table in
  plan §4.6. It is a planning check; D1 recomputes it with tested code.
- **D1, verified 2026-12-31** on another machine (Linux, Python 3.13): 54 of
  54 D1 tests, 161 of 161 in the full suite, 71 of 71 planted bugs caught;
  an independent version of the calibration-limited bound agrees to 3e-5.
  The identifiability probe (20 draws, default seed) gave median condition
  numbers of 50.7 (coupling only), 72.7 (all types) and 32.5 (every
  |c| = 0.178), falling with the coupling limit from 8,750 at 0.001 to 55.6
  at 0.178, and a singular fit at zero coupling in 20 of 20 draws
  ([`VALIDATION.md`](../VALIDATION.md)).
- **D2, quick runs of 2026-12-31** (smoke tests, not for analysis). The
  `d2-v1` quick run failed its data check "Common random numbers": the plain
  fit's columns took 4 different versions in the 12 Study 1 cells, while the
  regularized fit's were identical everywhere. The cause was the `lm` solver
  (§6). The `d2-v2` quick run passed every data check, gave the same files
  with 1, 3 and 7 workers, and estimated the main run at about 2 to 3 hours
  on the 8-thread laptop ([`ML_RADAR_COMMANDS.md`](ML_RADAR_COMMANDS.md),
  section 4). No main run yet.
- **D2, stop and resume by hand, 2027-01-01**, on another machine at commit
  `3cb9b03`: two hard kills, one damaged task file, and resumes with other
  worker counts. All result files were byte-identical except
  `performance.json`.
- **D2, main run of 2027-01-01** (`data\track_d\d2-v2`, commit `360ea34`,
  2.31 hours with 6 workers). Every data check passed.
  - **The gate fails.** In the six gate cells, method 5b's RMSE is 0.98
    to 1.26 times the calibration-limited bound, and neither 5b nor the
    oracle has an outlier. The gate was recomputed independently from the
    raw CSV files, with the same result ([`VALIDATION.md`](../VALIDATION.md)
    §5c).
  - **The finding**, no useful room for ML in the tested conditions, is in
    [`TRACK_D_FINDING.md`](../TRACK_D_FINDING.md). It gives its limits and
    three practical results:
    - maximum likelihood resolves close sources 8 to 12 dB below MUSIC's
      threshold (6.4° apart);
    - the regularized calibration fit avoids the plain fit's near-singular
      cases;
    - errors grow 1.5 to 3 times outside the calibrated ±40°.
- **Audit fixes, 2027-01-01** (B2 to B6 and C1, after the main run). The
  `d2-v2` results above were made before the C1 fix and were not rerun.
  The fix changes methods 1, 2, 4a and 4b only (benchmark `d2-v3`).
- **The author's probes** (plan §5.8) are for sanity only. Nothing is
  tuned toward them.

## 13. Files

| File | Content | Status |
|---|---|---|
| [`src/radar_sim/array.py`](../../src/radar_sim/array.py) | Steering vectors, spectra, covariance tools, the stochastic bound | D1 adds the optional array model; audit fixes B4 and B5 (2027-01-01) |
| [`tests/test_array.py`](../../tests/test_array.py) | Its tests against closed forms | Exists |
| [`src/radar_sim/array_model.py`](../../src/radar_sim/array_model.py) | Array model, its derivatives, error draws, prior | D1 |
| [`src/radar_sim/doa.py`](../../src/radar_sim/doa.py) | Spectrum peaks, maximum-likelihood DOA, grid ends | D1; audit fix C1 (2027-01-01) |
| [`src/radar_sim/calibration.py`](../../src/radar_sim/calibration.py) | Calibration captures, both fits, conditioning, calibration-limited bound | D1 |
| `tests/test_array_model.py`, `test_doa.py`, `test_calibration.py` | Their tests (plan §4) | D1 |
| [`scripts/d1_identifiability.py`](../../scripts/d1_identifiability.py) | Noise-free identifiability probe (the author runs it) | D1 |
| [`src/radar_sim/checkpoint.py`](../../src/radar_sim/checkpoint.py) | Checkpoint and resume: fingerprint, atomic task files, worker pool, publishing | D2 |
| [`src/radar_sim/doa_diagnostic.py`](../../src/radar_sim/doa_diagnostic.py) | The diagnostic: cells, trials, methods, bounds, data checks, outputs (`python -m radar_sim.doa_diagnostic`) | D2 |
| [`src/radar_sim/doa_metrics.py`](../../src/radar_sim/doa_metrics.py) | Matching, outliers, Wilson intervals, pooled RMSE and ratios, the paired bootstrap, threshold SNR | D2 |
| [`src/radar_sim/doa_analysis.py`](../../src/radar_sim/doa_analysis.py) | The analysis and the gate (`python -m radar_sim.doa_analysis`) | D2 |
| [`scripts/doa_figures.py`](../../scripts/doa_figures.py) | The two figures of plan §5.7, from `analysis.json` | D2 |
| `tests/test_checkpoint.py`, `test_doa_metrics.py`, `test_doa_diagnostic.py`, `test_doa_analysis.py`, `test_doa_figures.py` | Their tests, including stop, kill and resume | D2 |
| [`src/radar_sim/doa_score.py`](../../src/radar_sim/doa_score.py) | Scoring another estimator on the recorded trials (§10.7) | README rework |
| [`src/radar_sim/reference/d2-v2/`](../../src/radar_sim/reference/d2-v2/) | The recorded reference of the six gate cells, package data | README rework |
| [`examples/my_estimator.py`](../../examples/my_estimator.py) | The example estimator (§10.7) | README rework |
| `tests/test_doa_score.py`, `test_my_estimator.py` | Their tests | README rework |
| [`ML_RADAR_DETECTION_PROPOSAL.md`](ML_RADAR_DETECTION_PROPOSAL.md) | The plan: phases, tests, gate | Active |
| [`ML_RADAR_COMMANDS.md`](ML_RADAR_COMMANDS.md) | The commands the author runs | D1 and D2 |
| [`TRACK_D_REVIEW_BRIEF.md`](TRACK_D_REVIEW_BRIEF.md) | The review brief, verbatim | Recorded |

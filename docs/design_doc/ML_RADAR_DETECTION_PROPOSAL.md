# ML-assisted radar processing: Track D plan

**Status:** revision 3 with Amendment 1, 2026-12-30. Simulator-only. This is
the active plan: Track D, stages D1 and D2, then a decision gate. D1 is
implemented and verified (PR 1, 2026-12-31). D2's settings are frozen in
§5.10 (2026-12-31), and its code and tests are written (PR 2). **D2's main
run was made on 2027-01-01, and the gate failed** (§6, Result): no useful
room for ML in the tested conditions
([`TRACK_D_FINDING.md`](../TRACK_D_FINDING.md)). D3 does not start. No
model is trained under this plan. The audit fixes B2 to B6 and C1 followed
on 2027-01-01, after the main run (§5.1 item 5); the recorded `d2-v2`
results were made before the C1 fix.

**Inputs**, in order of precedence:

1. **Amendment 1** (2026-12-30), recorded verbatim in Appendix A. It amends
   the brief: two calibration fits, a calibration-limited bound, a new gate
   and the angle distributions. Where the amendment and the brief differ,
   the amendment wins.
2. The [review brief](TRACK_D_REVIEW_BRIEF.md) "Track D (DOA estimation),
   stages D1 and D2 only" (2026-12-30). Where this plan and the brief
   disagree, the brief wins. Where the brief leaves a detail open, §8 lists
   it with a planning value.
3. The author's working rules of 2026-12-30, taken from serdes-simulator:
   comments, code in modules, audits, run folders, a commands file, an
   analysis tool and an algorithm document (§2.2 items 6, 7 and 9 to 12).
4. Revision 2 of this plan (2026-12-29). Its Tracks A, B and C moved
   unchanged to [`DEFERRED_TRACKS.md`](DEFERRED_TRACKS.md).
5. This repository at `d33083e` (v0.3.0).

**Tracks:**

| Track | Question | Status |
|---|---|---|
| D | Does a learned DOA estimator have real room to improve on the strongest classical method when the array has errors? | Gate failed 2027-01-01: no useful room for ML in the tested conditions; D3 not started (§6) |
| A, B | Can ML choose the clutter-processing and CFAR profile sooner than conventional search? | Deferred, unchanged: [`DEFERRED_TRACKS.md`](DEFERRED_TRACKS.md) §4–§10 |
| C | Can a learned detector replace CFAR? | Deferred, unchanged: [`DEFERRED_TRACKS.md`](DEFERRED_TRACKS.md) §12 |

The method is the one of serdes-simulator's V2 plan
([`DEFERRED_TRACKS.md`](DEFERRED_TRACKS.md) §3): the strongest classical
method and the bound come first, gates are fixed before each run, ML comes
only after a gate shows room, and a negative result counts as a result.

## 1. Goal

Find out whether a learned DOA estimator has any real room to improve on
the strongest classical method when the array has errors.

- The strongest classical method is **calibrated maximum likelihood**:
  maximum-likelihood DOA with an array model fitted to the calibration data
  (§2.3) by the regularized fit (§4.6).
- Two references measure it:
  - the **calibration-limited bound** (§4.7): the best accuracy that the
    available information allows while the array errors are unknown;
  - the **oracle**: maximum likelihood given the true array, which only a
    simulation knows. The gap to the oracle is the cost of imperfect
    calibration, which no method can remove completely.
- There is room for ML only where calibrated maximum likelihood falls
  clearly short of the calibration-limited bound, or has clearly more
  outliers than the oracle, with all error types on (§6).

This plan trains no model. It stops after D2 and reports.

**Why this question.** Revision 2's first gate asked whether maximum
likelihood or array errors leave MUSIC room to improve. It would have passed
at once, for the wrong reason:

- A rough probe (400 trials, 2 dB steps, equal-power sources) found that two
  sources 6.4° apart with 20 snapshots break down at about +10 dB with MUSIC
  and at about −2 dB with maximum likelihood. Uncalibrated MUSIC with array
  errors was about 5.6 times the bound at 10 dB.
- Both gaps are room for a better *classical* method, not for ML. The real
  question is what remains after calibration and maximum likelihood.
- With a perfect array, a learned estimator could beat maximum likelihood in
  the threshold region mainly through the angle prior it learns from its
  training data, and only while that prior holds. Study 1 (§5.5) therefore
  describes the threshold, and no gate depends on it.

## 2. Rules for every phase

### 2.1 Scope

**In scope:** an 8-element line array with half-wavelength spacing and a
known number of sources; classical DOA estimators, an array-error model,
classical calibration and a classical diagnostic.

**Out of scope:** Tracks A, B and C; neural networks and CNNs; planar
arrays; README headline changes; license changes; new runtime dependencies.
The package keeps NumPy and SciPy as its only dependencies.

### 2.2 Working rules

1. **One branch and one PR per phase,** into `main`. Claude does not merge
   and does not push. The author pushes each branch and opens its PR.
2. **New simulator terms are off by default.** With all of them off, outputs
   are bit-identical to today's `array` functions. A test proves it with
   exact equality (`np.array_equal`), not with a tolerance.
3. **Independent references.** Every new function is tested against a closed
   form, a brute-force search or a second implementation, and gets a planted
   bug in [`scripts/mutation_check.py`](../../scripts/mutation_check.py).
4. **Full field of view.** Every method searches −90° to +90°. No search is
   ever restricted to a window around the truth: in this repository that
   once hid MUSIC's breakdown ([`VALIDATION.md`](../VALIDATION.md)).
5. **Named random streams.** Randomness comes from `SeedSequence` children
   created up front, one per purpose: angles, source signals, noise, array
   errors and calibration data. New streams are appended at the end. All
   methods of a trial get the same data.
6. **Experiment tools**, as in serdes-simulator, are package modules run as
   `python -m radar_sim.<tool>`. Each has:
   - `main(argv)` with argparse;
   - a `--quick` mode;
   - a refusal to write into an existing output folder;
   - a `manifest.json` (version, git commit, command, seeds, settings) and
     a `report.md`;
   - an injectable measuring function (`measure=`), so that tests can fake
     it.

   Each measurement tool has a separate, reusable **analysis tool** that
   measures nothing (§5.9).
7. **Who runs what.** Claude runs unit tests, the mutation check, `--quick`
   smoke runs (the brief) and noise-free probes of a few seconds. Every
   command that generates data for analysis is listed, with its estimated
   time, in [`ML_RADAR_COMMANDS.md`](ML_RADAR_COMMANDS.md), and the author
   runs it. Each run writes to its own new folder under `data\track_d\`.
   When a run is done, Claude analyzes it on the author's request.
8. **Fixed limits.** Settings and limits are fixed and committed before the
   run that tests them, and never changed after seeing its results.
   Negative results are reported plainly.
9. **Readable code, commented as in serdes-simulator.** A module docstring;
   a docstring for each function and class (purpose, arguments, units); an
   inline comment on nearly every statement or small block, saying what it
   does, why, and in which units. Tests too: each says what it checks and
   why. Settings are frozen dataclasses that validate in `__post_init__`.
   The code runs on Python 3.10 and 3.12.
10. **Code lives in Python modules, not in notebooks.** Every estimator,
    model, metric and tool is written in `src/radar_sim/` or `scripts/`,
    where it is tested and can be reused. A notebook only wraps that code
    to present it: it calls the package, prints and plots, and defines no
    algorithm of its own.
11. **Audit before exit**, as in serdes-simulator's V1 audit. Before a
    phase's PR goes to review, Claude audits its code line by line against
    the references and checks the data it generates against independent
    expectations. The findings, and what was fixed, go in the PR
    description; a finding that stays open also goes in this plan. §4.8 and
    §5.9 list the checks.
12. **An algorithm-and-model document**, as in serdes-simulator.
    [`ML_RADAR_ALGORITHM_AND_MODEL.md`](ML_RADAR_ALGORITHM_AND_MODEL.md)
    explains, in plain words and equations, every model and algorithm of
    Track D, the words used, the files and the results so far. Each phase
    updates it with what it implemented.
13. **Checkpoint and resume for long runs** (the author's requirement of
    2026-12-31, after an interrupted 3-hour SerDes run lost all its data).
    Every tool whose run takes more than a few minutes:
    - splits the work into tasks (in D2, one task is one cell) and saves
      each finished task at once: a temporary file, `fsync`, then a rename;
    - keeps the tasks in `<output>.checkpoint/`, with a fingerprint of the
      settings, the seed, the git commit and the versions, and no
      timestamps;
    - refuses an existing checkpoint without `--resume`, and refuses
      `--resume` when the fingerprint differs. Otherwise only the missing
      tasks run;
    - derives every random stream from cell and trial numbers, never from
      the order of the tasks or the number of workers, so a resumed run
      gives byte-identical results;
    - writes run times and memory, which are not repeatable, to a separate
      file that is not part of that comparison;
    - writes the final outputs to a temporary folder, checks them, renames
      the folder, and only then deletes the checkpoint;
    - prints one line per finished task with the count and the time left,
      gives each worker one BLAS thread, and has a `--workers` option.

    Tests kill a run partway, resume it and compare the result with an
    uninterrupted run. They also cover a damaged task file and a wrong
    fingerprint, with planted bugs. The rules for long runs (WSL with
    `nohup`, `python3 -u`, keeping the PC awake, spotting a stall,
    resuming) are in [`ML_RADAR_COMMANDS.md`](ML_RADAR_COMMANDS.md).

### 2.3 Calibration rule

For a given array, the only information about its errors that any method
may use, now or later, is its **calibration data**:

- one source at each of the known angles −40°, 0° and +40°;
- 20 dB SNR and 100 snapshots each.

A learned method in D3 could learn the error *distribution* from simulated
training arrays. Those are other draws, never the array under test.

## 3. Phase sequence

```mermaid
flowchart TD
  P0["PR 0: this plan"] --> A0{"The author approves"}
  A0 --> P1["PR 1, stage D1: estimators, array model, array errors, calibration, bounds"]
  P1 --> A1{"Tests, mutation check and audit pass; the author approves"}
  A1 --> F2["PR 2, stage D2, first commit: settings and limits frozen in this plan"]
  F2 --> T2["D2 tool and its audit; Claude runs --quick only"]
  T2 --> U2["The author runs the full diagnostic"]
  U2 --> G{"Gate after D2, on the full run"}
  G -->|fails| S["Stop. Finding: calibration plus maximum likelihood is enough"]
  G -->|passes| J["Name the cells with room; first test classical joint estimation of angles and array errors"]
  J --> D3["Only then propose a D3 plan"]
  D3 --> A3{"The author's approval"}
```

| Phase | Branch (proposed) | Content | Claude runs | The author does | Exit |
|---|---|---|---|---|---|
| PR 0 | `track-d-pr0-plan` | This plan with Amendment 1, the brief, Tracks A–C moved | Link check | Review, push, open the PR | The author's approval |
| PR 1 (D1) | `track-d-d1-classical` | §4 | Tests, mutation check, a noise-free identifiability probe, the audit | Review, push, open the PR | §4.8 |
| PR 2 (D2) | `track-d-d2-diagnostic` | §5 | Tests, `--quick`, the audit | The full run | The gate (§6) |
| D3 | — | §7, context only | — | Approve a plan, or stop | — |

- **PR 0 contains:**
  - this plan, with Amendment 1 in Appendix A;
  - [`DEFERRED_TRACKS.md`](DEFERRED_TRACKS.md): revision 2 with only its
    header and §11 replaced (a diff against revision 2 shows nothing else);
  - the brief, recorded verbatim;
  - [`ML_RADAR_COMMANDS.md`](ML_RADAR_COMMANDS.md): setup and test commands
    now, a section per stage later (§2.2 item 7);
  - [`ML_RADAR_ALGORITHM_AND_MODEL.md`](ML_RADAR_ALGORITHM_AND_MODEL.md):
    the models and algorithms of Track D (§2.2 item 12);
  - the README links and the CHANGELOG entry.
- **Branches.** Each PR starts from `main` after the previous one is merged.
  If one must start earlier, it branches from the previous PR's branch and
  moves after the squash merge:
  `git rebase --onto origin/main <merged-branch> <next-branch>`.
- **Report after each PR:**
  1. what changed, with the test and mutation-check results;
  2. anything that contradicts the brief or this plan;
  3. for PR 2: the exact full-run command and its estimated time;
  4. after the author sends the full-run output: the gate result and a
     recommendation.

## 4. Stage D1 (PR 1): classical estimators and array errors

### 4.1 Order of work

1. The array model, with the all-off bit-identity test (§4.2).
2. `simulate_snapshots`, `music_spectrum`, `music_doa_single` and
   `stochastic_crb` accept it (§4.2, §4.4).
3. Multi-source estimates from the Bartlett and MUSIC spectra (§4.2).
4. Maximum-likelihood DOA (§4.3).
5. The array-error model (§4.5).
6. Calibration: the plain and the regularized fit, with the conditioning
   report (§4.6).
7. The calibration-limited bound (§4.7).
8. Planted bugs, the audit and documentation (§4.8).

### 4.2 Array model

Today every [`array`](../../src/radar_sim/array.py) function builds ideal
steering vectors itself, from the number of elements and the spacing
(`steering_vector`). D1 adds an array model that the simulator, the
estimators and the bound accept:

- a frozen dataclass (name proposed: `ArrayModel`) with element positions
  in wavelengths along the array axis, complex element gains and a coupling
  matrix. It returns the steering vectors a(θ) and their derivatives with
  respect to θ and to the error parameters, which the bounds need (§4.7);
- the true steering vector is a(θ) = G C a₀(θ; x + δ): the ideal phases at
  the perturbed positions x + δ, then the neighbor coupling C, then the
  receiver gains G = diag(g);
- with no model given, the existing code runs unchanged. A model without
  errors gives the same numbers bit for bit; the simplest way is to let it
  call `steering_vector` itself.

| Function that accepts the model (default unchanged) | Why |
|---|---|
| `simulate_snapshots` | Data from the true array, for the trials and the calibration captures |
| `music_spectrum`, `music_doa_single` | Brief, PR 1 item 2 |
| The new maximum-likelihood estimator | Brief, PR 1 item 1 |
| `stochastic_crb` | D2 shows the bound for the true array (§8 item 2) |
| The new calibration-limited bound | Amendment 1 B (§4.7) |

D2 also needs multi-source estimates from the Bartlett and MUSIC spectra:
the highest peaks of a full-field spectrum, each refined locally, as
`music_doa_single` does for one source. D1 adds that function, so that the
D2 tool calls only tested estimators.

Two findings of [`RADAR_SIM_AUDIT.md`](../RADAR_SIM_AUDIT.md) apply to the
new searches (the author's decision of 2026-12-31). Both are tested, with
planted bugs:

- **B4:** the multi-source search and maximum likelihood find peaks at the
  ends of the −90° to +90° grid. At half-wavelength spacing on an ideal
  array, −90° and +90° are the same direction, so the two ends count as one
  grid point and its neighborhood spans both ends.
- **B5:** no estimate leaves [−90°, +90°]; local refinement is clipped to
  the field of view.

`pick_peaks` and `music_doa_single` keep their old behavior by default; a
later PR fixes them. Done 2027-01-01: `pick_peaks` counts the grid ends
(with the keyword `wrap` for ends that are one direction), and
`music_doa_single` clips its fine grid with or without a model. D1 also adds the two-source Slepian-Bangs check of
`stochastic_crb` as a permanent test.

### 4.3 Maximum-likelihood DOA

- **Criterion:** deterministic maximum likelihood for 1 to 3 sources with a
  known count. Maximize tr(P_A R̂) over the angles, where R̂ is the sample
  covariance and P_A = A (AᴴA)⁻¹ Aᴴ projects onto the steering vectors
  A = [a(θ₁) … a(θ_K)].
- **Search:** a global coarse search over −90° to +90°, then local
  refinement. One or two sources: an exhaustive coarse grid. Three sources:
  alternating projection (one angle at a time, the others held) is
  acceptable.
- **Model:** any array model (§4.2).

| Test | Reference |
|---|---|
| Agrees with a brute-force grid search over the full field of view: the same criterion value or better, and angles within one grid step | Brute force |
| One source, ideal array: equals the Bartlett peak, because the criterion is then aᴴR̂a / aᴴa with aᴴa = 8 | Closed form |
| One source at high SNR: RMSE close to `stochastic_crb` (planning: within 0.9 to 1.15, as MUSIC is today) | The bound |
| Two coherent sources: resolved without spatial smoothing, which MUSIC needs (`test_coherent_sources_need_smoothing`) | Known geometry |
| A source at 75° is found, so a search narrowed to ±60° is caught | Known geometry |

### 4.4 MUSIC with an array model

- `music_spectrum` and `music_doa_single` accept the model. Without it, they
  are unchanged.
- When a model's steering vectors differ in norm across angles (gain
  errors, coupling), the null spectrum is normalized: ‖E_nᴴ a‖² / ‖a‖².
- Tests: a model without errors gives today's output exactly. With errors,
  MUSIC with the true model is exact on noise-free data, and MUSIC with the
  ideal model is biased.
- Forward-backward averaging and spatial smoothing assume an ideal,
  shift-invariant line array, so they do not apply to a calibrated model
  (§8 item 1).

### 4.5 Array-error model

Per element. Each error type can be switched on separately. One scale
factor s ∈ {0, 0.5, 1, 2} multiplies the ranges of all types that are on.

| Error | Range at s = 1 | Planning distribution |
|---|---|---|
| Gain | ±1 dB | Uniform in dB of amplitude (20 log₁₀ \|g\|) |
| Phase | ±10° | Uniform |
| Position | ±0.05 wavelength, along the array axis | Uniform |
| Coupling between neighbors | Up to −15 dB, an amplitude of 0.178 | Reciprocal: one coefficient per neighbor pair, so C is symmetric. Amplitude uniform up to 0.178 s, phase uniform |

- Every element gets its own draw, element 0 included. The calibration
  measures the errors relative to element 0 (§4.6).
- The errors come from their own named stream, so switching one type on or
  off changes no other draw.
- With every type off, or s = 0, the model is the ideal array, and the
  simulator reproduces today's `array` bit for bit.

### 4.6 Classical calibration (Amendment 1 A)

**Input:** the calibration data only (§2.3).

**What both fits share:**

- **Steering-vector estimates.** For each capture i, the principal
  eigenvector v̂ᵢ of its sample covariance.
- **Parameters η, 35 real numbers.** For elements 1 to 7: log-gain (neper),
  phase (radian) and position (wavelength), each relative to element 0, the
  reference (brief). For the 7 neighbor pairs: the real and imaginary parts
  of the reciprocal coupling coefficient. Coupling is fitted in real and
  imaginary parts because an amplitude-and-phase form has no defined phase
  at zero coupling. A common gain, phase or position shift of all elements
  changes no DOA and cannot be estimated.
- **All four error types, in every condition** (§8 item 4): the fits do not
  know which errors are present. D2 reports both fits (§5.4).
- **Unknown amplitudes.** Each capture's unknown complex amplitude is
  removed in closed form. The residual is rᵢ(η) = P⊥ᵢ(η) v̂ᵢ, where P⊥ᵢ(η)
  projects onto the complement of the model's steering vector at the
  capture's angle.

| Fit | Minimizes over η | Starts from |
|---|---|---|
| Plain least squares | Σᵢ ‖rᵢ(η)‖² | The ideal array, η = 0 |
| Regularized least squares | Σᵢ ‖rᵢ(η)‖² / sᵢ² + ½ ηᵀ Σ₁⁻¹ η | The ideal array, η = 0 |

**The regularized fit** is the maximum a posteriori estimate under a
Gaussian model. Its two ingredients are explicit arguments, written to every
manifest. Neither is a hidden default:

- **Noise weight sᵢ²:** the expected variance of each of the seven complex
  components of v̂ᵢ orthogonal to the true steering direction v,
  sᵢ² = λ₁σ² / (N_c (λ₁ − σ²)²). Here λ₁ is the capture's largest
  eigenvalue, σ² its noise power (the mean of the other seven eigenvalues)
  and N_c = 100 its number of snapshots. After phase alignment, the
  component of v̂ᵢ along v does not vary to first order, so
  E‖v̂ᵢ − v‖² = 7 sᵢ², not 8 sᵢ² (correction of 2026-12-31). The objective
  of the regularized fit is unchanged: the residual rᵢ lies in the same
  seven-dimensional complement.
- **Prior Σ₁:** zero mean, with the variance of each scale-1 distribution of
  §4.5. It stays at scale 1 at every scale. Element 0 has errors too, so the
  relative log-gains, phases and positions of elements 1 to 7 have
  covariance σ²(I + 11ᵀ) for each type, where σ² is that type's per-element
  variance. The coupling parts are independent.

| Parameter | Scale-1 distribution (§4.5) | Prior standard deviation, per element |
|---|---|---|
| Log-gain | Uniform, ±1 dB | 1/√3 dB (0.0665 neper) |
| Phase | Uniform, ±10° | 10°/√3 = 5.77° |
| Position | Uniform, ±0.05 wavelength | 0.05/√3 = 0.0289 wavelength |
| Coupling, real and imaginary part each | Amplitude uniform up to 0.178, phase uniform | 0.178/√6 = 0.0727 |

**Conditioning report**, for both fits, at the solution:

- the singular values of the Jacobian of the residuals, with its columns
  scaled by the prior standard deviations, so that the numbers do not depend
  on units;
- the condition number;
- the null directions, as named parameter combinations: every direction
  whose relative singular value is below 10⁻⁸, and always the three weakest.
  The report never drops a direction.

**Identifiability, counted before any run.** Each capture gives 8 complex
numbers, minus 2 real numbers for its unknown amplitude, so the three
captures give 42 real equations.

| Errors fitted | Real unknowns | Expected |
|---|---|---|
| Gain and phase | 14 | Well posed |
| Position | 7 | Well posed from the ±40° captures. The 0° capture carries no position information |
| Reciprocal coupling | 14 | Probably well posed |
| All, reciprocal coupling | 35 | Possible by count, but singular at zero coupling (below) |
| All, non-reciprocal coupling | 49 | Not identifiable |

**Position and coupling at weak coupling** (Amendment 1 A). Reciprocity does
not separate them when the coupling is weak. To first order, two changes
leave the three calibration vectors unchanged when made together:

- the real part of the coupling on the alternate pairs 0–1, 2–3, 4–5 and
  6–7 rises by ε;
- the positions of the odd elements 1, 3, 5 and 7 rise by 0.446 ε
  wavelength, which is ε sin(πu) / (πu) with u = sin 40°.

This direction is exact only when the position errors are zero; gain and
phase errors do not change it. With position errors the fit is still
singular at zero coupling, but along a different direction: the Jacobian
maps the stated one to about 0.06 of its largest singular value
(correction of 2026-12-31). At zero coupling the fit is therefore singular,
whatever the gain, phase and position errors. A noise-free probe
(2026-12-30) measured this. It used the
scaled Jacobian, 20 draws per row, and gain, phase and position errors at
scale 1:

| Coupling amplitude, uniform up to | Condition number, median of 20 draws |
|---|---|
| 0 | About 10¹¹: singular, along the direction above |
| 0.001 | About 10⁴ |
| 0.01 | About 10³ |
| 0.03 | About 300 |
| 0.1 | About 100 |
| 0.178 (scale 1) | About 50 |

The condition number grows roughly as the inverse of the coupling
amplitude. Consequences:

- With the coupling off, the plain fit is singular along this direction and
  can drift along it. This covers the conditions with gain, phase or
  position errors only, and Study 1. The regularized fit is not singular,
  because the prior pins the direction.
- D1 recomputes this table with the tested code and records it in
  [`VALIDATION.md`](../VALIDATION.md). D2 reports the distribution of each
  fit's condition number per condition (§5.7).

**Tests.** Exact recovery is tested only where the errors are identifiable.
Elsewhere, the tests check that the null directions are reported.

| Test | Reference |
|---|---|
| Identifiable case, noise-free data: all four types on, every coupling amplitude 0.178. The plain fit recovers the errors to numerical precision | The known errors |
| Zero coupling and zero position errors (gain and phase errors may be on), noise-free data. The report lists the null direction above. The Jacobian maps that direction below 10⁻⁸ of its largest singular value. The fitted model still reproduces the data | The first-order analysis above |
| Zero coupling with position errors, noise-free data. One relative singular value is below 10⁻⁸, and the report lists the actual null direction: the right singular vector of that value, which the Jacobian maps below 10⁻⁸ | The singular value decomposition |
| A linear-Gaussian problem: the regularized fit equals the closed-form posterior mean | Closed form |
| The noise weight: over many noise draws, E‖v̂ᵢ − v‖² after phase alignment equals 7 sᵢ² | Monte Carlo |

### 4.7 Calibration-limited bound (Amendment 1 B)

A hybrid Cramér-Rao bound on the angles, with the array errors as unknown
nuisance parameters. It is computed for each trial, at that trial's true
angles, errors, source powers and noise power.

- **Unknown parameters:**
  - the angles;
  - the 35 error parameters η (§4.6);
  - the trial's source covariance (Hermitian, K × K) and noise power;
  - each calibration capture's source power and noise power (§8 item 13).

  Only the calibration angles are known.
- **Information:** the sum of three terms:
  1. the Gaussian error prior, Σ₁⁻¹ on η (§4.6; at scales other than 1,
     §8 item 14);
  2. the three calibration captures, each with one source at its known
     angle, 20 dB SNR and 100 snapshots;
  3. the trial's own snapshots, which carry information about the angles
     and the errors together.

  Each data term follows the Slepian-Bangs formula for N zero-mean complex
  Gaussian snapshots with covariance R: J_mn = N tr(R⁻¹ ∂R/∂m R⁻¹ ∂R/∂n).
- **Bound:** the angle block of the inverse of the total information, in
  deg² per source.
- **Approximate.** The true errors are uniform, not Gaussian, so the prior
  term only approximates the information they carry. The data terms are
  also evaluated at each trial's true errors, not averaged over the prior.
  The bound is a reference level, not a strict lower bound.
- **In D2** the bounds are pooled with the squared errors over the same
  trials (§5.7). The gate's RMSE test uses this bound (§6).

| Test | Reference |
|---|---|
| The calibration noise goes to zero (very many calibration snapshots), in an identifiable case with every coupling amplitude at 0.178. The bound tends to `stochastic_crb` for the true array (§8 item 2) | The known-array bound |
| The Fisher terms match those built from numerical derivatives of R | Numerical derivatives |
| The bound is never below `stochastic_crb` for the true array, because unknown nuisance parameters can only raise a bound | Schur-complement inequality |

### 4.8 Exit of D1

- The full test suite and the mutation check pass, and every new planted
  bug is caught.
- The all-off test passes with exact equality.
- **The audit** (§2.2 item 11):
  - every new and changed function is read line by line against its
    reference;
  - the data that D1's code generates is checked against independent
    expectations: the sample covariance of simulated snapshots against the
    model covariance, the error draws' ranges and variances against §4.5,
    and the calibration captures' angles and SNR;
  - the findings and their fixes are listed in the PR description.
  - **Done 2026-12-31:** [`TRACK_D_D1_AUDIT.md`](../TRACK_D_D1_AUDIT.md).
    Two findings stay open, for the later PR that fixes audit B2 to B6:
    A3, with an explicit ideal model `music_doa_single` clips its fine grid
    (B5), so near ±90° it can differ from `model=None`; A4, a model with
    errors overrides the `spacing_wavelengths` argument without a check.
    A3 was resolved by that PR's B5 fix on 2027-01-01; A4 is still open.
- The identifiability report (noise-free, per error combination) and the
  conditioning against coupling strength (§4.6) are in the PR description
  and in [`VALIDATION.md`](../VALIDATION.md).
- Updated:
  - `docs/VALIDATION.md`: the new checks;
  - [`docs/MODEL_AND_LIMITS.md`](../MODEL_AND_LIMITS.md): the error model's
    assumptions (narrowband, positions along the axis, reciprocal neighbor
    coupling), the Gaussian prior and the approximate bound;
  - `README.md`: the module list;
  - [`ML_RADAR_ALGORITHM_AND_MODEL.md`](ML_RADAR_ALGORITHM_AND_MODEL.md):
    what D1 implemented (§2.2 item 12);
  - `CHANGELOG.md`.
- The report of §3.

Not in D1: source counting (MDL, AIC), root-MUSIC, ESPRIT and an unknown
number of sources (§10).

## 5. Stage D2 (PR 2): classical diagnostic

### 5.1 Order of work

1. Freeze the settings in this plan, and commit (§5.2).
2. Metric and interval functions, with tests (§5.7).
3. The measurement tool: studies, `--quick`, `manifest.json`, `report.md`
   with its data checks, and `measure=` (§5.9).
4. The analysis tool and the figure script (§5.9).
5. The audit of the tools and of the `--quick` data (§2.2 item 11).
   **Done 2027-01-01:** [`TRACK_D_D2_AUDIT.md`](../TRACK_D_D2_AUDIT.md).
   Four findings, none high, none affecting method 5b, the oracle or the
   bounds. Decided 2027-01-01: benchmark `d2-v2` is kept for the main run.
   - Fixed in PR 2 before the main run, with no change of data, settings
     or limits:
     - C3: the unit of the fits' error column, stated in the docs and in
       the code comment;
     - C4: the analysis refuses a cell file whose trials are not 0 to
       T − 1 in order, because the paired bootstrap matches trials by row.
   - Left for the PR with audit B2 to B6:
     - C1: `spectrum_doa` can return the edge of its ±0.5° refinement
       window on the slope of a stronger peak (methods 1, 2, 4a and 4b; 1
       of 260 Bartlett estimates in the quick run). `analysis.md` states it
       as a known limit of those methods. **Fixed 2027-01-01** in that PR,
       after the main run, as benchmark `d2-v3` (not run). The `d2-v2`
       results were made before the fix and are kept; the analysis states
       C1 for them.
     - C2: `ml_doa`'s one-angle-at-a-time refinement can stop on a ridge,
       seen only with the nearly singular plain fit, in outlier trials.
       Still open.
6. The D2 section of [`ML_RADAR_COMMANDS.md`](ML_RADAR_COMMANDS.md), with
   the time estimated from `--quick`, and the D2 part of
   [`ML_RADAR_ALGORITHM_AND_MODEL.md`](ML_RADAR_ALGORITHM_AND_MODEL.md).
7. The author runs the full diagnostic and the analysis tool. **Done
   2027-01-01:** `data\track_d\d2-v2` at commit `360ea34`, 2.31 hours with
   6 workers, every data check passed.
8. On the author's request, Claude checks the run's data checks, analyzes
   the output and records the result against the gate (§6): in PR 2 if it
   is still open, otherwise in a small follow-up PR. **Done 2027-01-01, in
   PR 2:** the gate fails (§6, Result).

### 5.2 First commit: freeze the settings

The first commit of PR 2 writes every setting and limit of §5 and §6 into
this plan, with the open points of §8 decided, before any run. If the
`--quick` timing forces a smaller trial count, that is a separate commit
with its reason, still before the full run. Nothing changes after the full
run.

### 5.3 Setup

- 8 elements, half-wavelength spacing, known source count.
- Each trial draws its own source angles, signals and noise. In Study 2 it
  also draws new array errors and new calibration data.
- All methods of a trial process the same data.

### 5.4 Methods

| # | Method | Array model | Covariance |
|---|---|---|---|
| 1 | Bartlett | Ideal | Sample |
| 2 | MUSIC | Ideal | Forward-backward averaged; spatial smoothing added for coherent sources (none in D2, §8 item 10) |
| 3 | Maximum likelihood | Ideal | Sample |
| 4a | Calibrated MUSIC, plain fit | Plain fit (§4.6) | Sample (§8 item 1) |
| 4b | Calibrated MUSIC, regularized fit | Regularized fit (§4.6) | Sample |
| 5a | Calibrated maximum likelihood, plain fit | Plain fit | Sample |
| 5b | Calibrated maximum likelihood, regularized fit: the classical side of the gate (§6) | Regularized fit | Sample |
| 6 | Oracle: maximum likelihood with the true array (simulation only) | True | Sample |

Both fits use the same calibration data of the trial, and both are reported
(Amendment 1 A). Two bounds are shown with the methods:

| Bound | Array errors | Role |
|---|---|---|
| Stochastic Cramér-Rao bound for the true array (brief) | Known exactly | The limit when the array is known; the oracle approaches it at high SNR |
| Calibration-limited bound (§4.7) | Unknown; information from the prior, the calibration data and the trial's snapshots | The reference of the gate's RMSE test (§6) |

### 5.5 Study 1: threshold, perfect array

| Factor | Values |
|---|---|
| SNR | −20 to +20 dB in 2 dB steps (21 values) |
| Snapshots | 20 and 200 |
| Sources | One; two, 6.4° apart; two, 12.8° apart |
| Center angle | Uniform over ±2° (the main result) and, as a second result, uniform over ±60° (Amendment 1 D) |

Here the true array is the ideal one, so the oracle equals method 3. The
calibrated methods still pay for the noise in their calibration data. With
the plain fit they also pay for its null direction at zero coupling (§4.6).
The sanity values of §5.8 apply to the main result, near broadside.

### 5.6 Study 2: array errors

| Factor | Values |
|---|---|
| Errors | Each type alone (gain, phase, position, coupling), and all together |
| Scale | 0, 0.5, 1 and 2 (scale 0 is the perfect array, run once) |
| SNR | 0, 10 and 20 dB |
| Snapshots | 100 |
| Sources | One; two, 12.8° apart |
| Center angle | Uniform over ±60° (Amendment 1 D) |

Every trial draws new array errors and new calibration data. The gate uses
only the conditions with all error types on at scale 1 (§6). The others are
reported.

### 5.7 Metrics and figures

All metrics come with 95% intervals:

- **Outlier rate.** A trial is an outlier if any source's error exceeds
  6.4°, half the beamwidth (`radar_eq.ula_beamwidth_deg(8, 0.5)` is 12.7°
  at broadside), or if the method finds fewer peaks than there are sources.
- **Threshold SNR:** the lowest SNR from which the outlier rate stays below
  5% at every higher SNR of the grid.
- **RMSE of the non-outlier trials,** pooled over sources, with two ratios:
  - to the calibration-limited bound (§4.7): √(Σe² / ΣB), with the squared
    errors e² and the bounds B pooled over the same trials and sources
    (Amendment 1 C);
  - to the oracle's RMSE, each over its own non-outlier trials. This ratio
    shows the cost of imperfect calibration, not room for ML
    (Amendment 1 C).
- **Bias.**
- **Calibration conditioning:** the distribution of each fit's condition
  number, per condition (§4.6).
- **Runtime per estimate** and **peak memory.**

Figures:

1. outlier rate against SNR (Study 1), one panel per angle distribution;
2. RMSE against array-error scale (Study 2): relative to the oracle (brief)
   and, in a second panel, relative to the calibration-limited bound.

### 5.8 Sanity check

The author's rough probes, for sanity only. Do not tune toward them.

| Source | Setting | Value |
|---|---|---|
| Brief | Two sources 6.4° apart, 20 snapshots, near broadside: compare with Study 1's main result | Threshold about +10 dB for MUSIC and −2 dB for maximum likelihood |
| Brief | Uncalibrated MUSIC with array errors, 10 dB | About 5.6 times the bound |
| Amendment 1 E | All errors at scale 1, 20 dB, 100 snapshots; calibrated maximum likelihood with the regularized fit; one source | RMSE 1.75 times the oracle's and 1.16 times the calibration-limited bound |
| Amendment 1 E | The same, two sources | 1.70 and 1.27 times |
| Amendment 1 E | Plain fit of all four types, with only gain, phase or position errors present | 6% to 16% outliers |

If D2 finds something very different, find out why before reporting.

### 5.9 Tools, commands and outputs

As in serdes-simulator, D2 has a measurement tool and a separate analysis
tool. Both are package modules (names proposed):

| Tool | What it does | What it writes |
|---|---|---|
| `python -m radar_sim.doa_diagnostic` | Runs Study 1 and Study 2 (§2.2 item 6) | `manifest.json`, `report.md` (data checks first) and the per-trial results, in a new run folder |
| `python -m radar_sim.doa_analysis` | Measures nothing. Reads one or more run folders and computes the metrics, the intervals and the gate | `analysis.md` and `analysis.json`, in the run folder or in `--output`. It changes nothing else |
| `scripts/doa_figures.py` | Draws the two figures of §5.7 from `analysis.json` | PNG files in `--output` |

- **Reusable.** The analysis tool can be rerun on any run folder. Its
  metric and interval functions are importable and tested against
  independent references:
  - a brute-force binomial computation for the intervals;
  - hand-made tables for the threshold rule;
  - all permutations for the matching rule.
- **Data checks.** `report.md` opens with checks computed from the run's own
  data:
  - the realized SNR, the drawn angles, the array errors and the
    calibration angles, against their settings;
  - identical inputs for all methods of a trial;
  - no NaN.

  Their limits are frozen with the settings (§5.2). The gate is not read on
  a run that fails one.
- **Dependencies.** The figures use matplotlib from the `[notebooks]` extra,
  imported only by the figure script. The package keeps NumPy and SciPy
  only.
- **Commands.** PR 2 adds a D2 section to
  [`ML_RADAR_COMMANDS.md`](ML_RADAR_COMMANDS.md), laid out like
  serdes-simulator's commands file:
  1. check the code;
  2. the quick run;
  3. the main run, with its estimated time;
  4. the analysis;
  5. the figures;
  6. a table of the output files.
- **Data folders.** Every run writes to its own new folder under
  `data\track_d\` (planned: `data\track_d\d2-v2\`).
  - The folder stays local and out of git; PR 2 adds `/data/` to
    `.gitignore`.
  - No folder is changed after its run, except that the analysis tool may
    add its two files.
  - Data for any later ML training or verification is made the same way: by
    a tool and a command in the commands file, into its own folder.
- **Claude's analysis** of a run reads the analysis tool's output. When
  Claude reruns the tool, it writes with `--output` to a scratch folder
  outside the repository, never into the recorded run.
- **Long runs** (§2.2 item 13). The measurement tool keeps every finished
  task (a block of calibration fits, or a cell) in `<output>.checkpoint/`;
  after a stop, the same command with `--resume` runs only the missing
  tasks, and the result is
  byte-identical to an uninterrupted run, except for `performance.json`.
  The commands file gives the rules for running it.
- **Calibration convergence.** Every trial records whether each of its two
  fits converged (the author saw the plain fit fail in about 1 of 250
  trials). The analysis reports the rate per condition. A fit that did not converge is
  used as it is.

### 5.10 Frozen settings (2026-12-31)

This section is the first commit of PR 2 (§5.2). The author accepted the
planning values of §8 items 5 to 11 and 14 on 2026-12-31. Everything below
is fixed before any run. Benchmark version: **`d2-v2`**, recorded in every
output (`d2-v1` until the change of 2026-12-31 at the end of this section).

**Scene**

| Setting | Value |
|---|---|
| Array | 8 elements, half-wavelength spacing, known source count |
| Noise | Complex white Gaussian, power σ² = 1 per element |
| SNR | p / σ² per source and per element; every source has the same power p |
| Sources | Uncorrelated complex Gaussian signals; no coherent sources (§8 item 10) |
| Center angle | c = w u with u uniform on [−1, 1]; w = 2° or 60° (§5.5, §5.6) |
| Two sources | θ₁ = c − Δ/2 and θ₂ = c + Δ/2, with Δ = 6.4° or 12.8° |
| Calibration | New calibration data in every trial of both studies, by the rule of §2.3. Both fits run in every trial, once per condition (the change at the end of this section). In Study 1 they fit a perfect array, so the calibrated methods pay only for calibration noise and, with the plain fit, for its null direction (§4.6) |
| Array errors (Study 2) | Drawn in every trial (§4.5) |

**Cells.** One cell is one combination of the factors below; one cell task
of the measurement tool is one cell (the fit tasks come first, see the
change at the end of this section).

| Study | Factors | Cells |
|---|---|---|
| 1 | SNR −20 to +20 dB in 2 dB steps (21) × snapshots 20 and 200 × sources (one; two, 6.4° apart; two, 12.8° apart) × center width 2° and 60° | 252 |
| 2 | Errors (gain, phase, position, coupling, all) × scale 0.5, 1 and 2, plus scale 0 once (no errors) × SNR 0, 10 and 20 dB × sources (one; two, 12.8° apart); 100 snapshots; center width 60° | 96 |

- **Trials per cell:** 1,000 (§8 item 8), 348,000 in total. If the
  `--quick` timing rules this out, a separate commit with its reason
  changes it before the full run.
- **Quick mode** (`--quick`, not for analysis): 10 trials per cell in 16
  cells. Study 1: width 2°, SNR 0 and 10 dB, both snapshot counts, all
  three source sets. Study 2: all errors at scale 1, and scale 0; 10 dB;
  both source sets.

**Random numbers** (§2.2 item 5). Each trial has five named streams, in this
order: angles, source signals, noise, array errors, calibration data. Stream
j of trial t in study s comes from `SeedSequence(seed, spawn_key=(s, t, j))`,
with the root seed 20261231. New streams get new numbers at the end.

- So a stream depends only on the study, the trial number and its name,
  never on the order of the cells or the number of workers.
- **Common random numbers across cells:** trial t of a study uses the same
  draws in every cell. The cell only scales them (SNR, error scale) or uses
  part of them (the first source, the first 20 of 200 snapshots, the error
  types that are on). Differences between SNRs, scales and conditions
  therefore come from the factor, not from new luck, as between methods.
  Cells are still evaluated, and the gate decided, cell by cell.
- Every method of a trial gets the same sample covariance.

**Methods** (§5.4). The searches use D1's defaults: spectrum peaks on a 0.2°
grid, maximum likelihood on a 0.5° grid, both refined within ±0.5° in
0.005° steps, at most 20 alternating passes. The regularized fit uses the
scale-1 prior Σ₁ and the noise weights sᵢ² (§4.6).

**Bounds.** The stochastic Cramér-Rao bound for the true array, and the
calibration-limited bound with the prior of the scale under test,
s² Σ₁, for all four error types (§8 item 14). At scale 0, including all of
Study 1, the calibration-limited bound is the Cramér-Rao bound for the true
array.

**Metrics** (§5.7):

| Metric | Definition |
|---|---|
| Matching | Estimates and true angles both sorted: this minimizes the total squared error (§8 item 6) |
| Error | Estimate minus true angle, in degrees |
| Outlier | Any source's error above 6.4° in magnitude, or fewer estimates than sources |
| Outlier rate | Its fraction of the trials; 95% Wilson score interval, z = 1.959964 (§8 item 7) |
| Threshold SNR | The lowest SNR of the grid from which the outlier rate is below 5% at that SNR and every higher one; "above +20 dB" if the rate at +20 dB is 5% or more, "at or below −20 dB" if it is below 5% everywhere (§8 item 11) |
| RMSE | √(Σe² / n) over the non-outlier trials, pooled over sources |
| Ratio to the bound | √(Σe² / ΣB) over the same non-outlier trials and sources, B the calibration-limited bound |
| Ratio to the oracle | RMSE over RMSE of the oracle, each over its own non-outlier trials |
| Bias | Mean error over the non-outlier trials, pooled over sources |
| Intervals of RMSE, ratios, rate differences and the threshold SNR | Paired bootstrap over trials: 2,000 resamples, 95% percentile interval, resampling seed 20261231; the same resampled trials for every method and SNR of a study |
| Calibration | Each fit's convergence rate (Wilson interval) and the 5th, 50th and 95th percentiles of its condition number, per condition |
| Calibrated span | The share of trials with every source inside ±40°, and method 5b's outlier rate and RMSE separately for those trials and for the rest (§8 item 5), outside the gate |
| Runtime | Wall time per estimate for each method, each calibration fit and each bound, per cell, in `performance.json` (§8 item 9) |
| Peak memory | `tracemalloc` peak per method, in a separate short pass after the main run: one trial of a two-source cell of each study, in `performance.json` |

The gate (§6) is unchanged. It needs a full run: every cell, 1,000 trials,
no `--quick`, and every data check passed.

**Data checks.** `report.md` and the analysis compute them per cell from the
run's own data. A run passes a check if every cell passes it. T is the
number of trials, k the number of sources, K the number of snapshots, s
the error scale, and SE a standard error.

| Check | Limit |
|---|---|
| No NaN | None outside the padding (the second true angle of one source; estimate slots beyond the number found); every bound finite and positive |
| Angles | \|c\| ≤ w; the separation equals Δ to 1e-9°; the mean of c / w within 5 SE of 0, SE = 1/√(3T) |
| Realized SNR | Mean realized source power over p within 5 SE of 1, SE = 1/√(kKT); mean realized noise power over σ² within 5 SE of 1, SE = 1/√(8KT) |
| Array errors | Zero in Study 1, at scale 0 and for every type that is off. For each type that is on: every value within s times its range, and the mean square within 5 SE of (sW)²/3, SE = (sW)² √(4/45) / √(MT), W the scale-1 range, M = 8 values per array (7 for coupling) |
| Calibration | Every trial's captures at −40°, 0° and +40° with 100 snapshots; the mean of (λ₁ − σ̂²) / (p‖a‖²) over captures and trials within 5 SE of 1, SE = 1/√(300T) |
| Identical inputs | Every method of every trial received the same sample covariance (a digest of it, compared in the trial) |
| Study 1 oracle | The oracle's estimates equal those of method 3 exactly, because the true array is the ideal one |
| Bounds | The calibration-limited bound is at least the Cramér-Rao bound (to 1e-9, relative), and equal to it at scale 0 |
| Fits repeatable (added in `d2-v2`) | Each fit task fits its first trial a second time, after the other trials of its block; both results are bit-identical |
| Common random numbers | c / w equal in every cell of a study (to 1e-12); the fit columns equal in every cell of a condition |

**Outputs** of `python -m radar_sim.doa_diagnostic`, in the run folder:

| File | Content | Repeatable |
|---|---|---|
| `manifest.json` | Benchmark version, settings, cells, seed, git commit, a digest of the package source, versions, the command without `--output`, `--workers` or `--resume` | Yes |
| `report.md` | The data checks first, the fits' convergence, then the outlier rate of every method in every cell | Yes |
| `cells/<cell>.csv` | One row per trial: true angles, the estimates of all 8 methods, both bounds, both fits' convergence, condition number and error, the data-check quantities | Yes |
| `performance.json` | Run times, peak memory, the commands and workers used | No: excluded from the byte-identical comparison |

**Checkpoint and resume** (§2.2 item 13). A run has two steps of tasks: fit
tasks (50 trials of one condition each), then cells. The fingerprint is
`manifest.json`. A damaged task file is renamed `.damaged`, reported, and
its task runs again. The analysis tool reads the finished run folder only.

**Change of 2026-12-31: benchmark `d2-v2`, before any full run.** The quick
run of `d2-v1` failed its data check "Common random numbers" in the plain
fit's columns: the plain fit differed between cells of one condition,
although every cell fits the same captures.

- **Cause.** SciPy's Levenberg-Marquardt solver (`lm`, MINPACK), on the
  nearly singular plain fit (§4.6), gave results that depended on what the
  process had computed before: the same inputs took a 65- or a 67-evaluation
  path, in one process and between fresh processes. The regularized fit was
  not affected. Probes are recorded in `docs/VALIDATION.md` §5b.
- **Changes.** No setting above changes: scene, cells, streams, methods,
  bounds, metrics, the limits of the existing data checks and the gate stay
  as they are.
  1. Both fits use SciPy's trust-region reflective solver (`trf`), with the
     same tolerances and the same cap of 2,000 evaluations (D1's
     `calibration` module). It repeated its results bit for bit in every
     test.
  2. The fits of a trial are computed once per calibration condition (study,
     error set, scale), in checkpointed fit tasks of 50 trials, before the
     cells. Every cell reads its condition's fits. By common random numbers
     these are the fits every cell would compute itself, and the run time
     falls from about 97 CPU-hours (the `d2-v1` quick run's estimate) to the
     estimate in `ML_RADAR_COMMANDS.md`.
  3. A new data check, "Fits repeatable" (table above), recorded per trial in
     the column `fits_repeatable`.
- **Kept.** "Common random numbers" stays; with shared fits it now tests that
  every cell read its own condition's fits.

## 6. Decision gate after D2

Amendment 1 C replaces the brief's gate. The classical side is calibrated
maximum likelihood with the regularized fit (method 5b). There is room for
ML only if, in at least one condition at scale 1 with **all** error types
on, method 5b has either:

- an RMSE at least 1.5 times the calibration-limited bound (§4.7), with the
  lower 95% limit of the ratio above 1.2; or
- an outlier rate at least 5 percentage points above the oracle's, with the
  95% interval of the difference excluding zero.

How the gate is read:

- **The RMSE ratio** is √(Σe² / ΣB) over the non-outlier trials of
  method 5b. The squared errors and the bounds are pooled over the same
  trials and sources. Its interval comes from the paired bootstrap (§8
  item 7).
- **Cells.** Six, all with every error type on at scale 1: SNR 0, 10 and
  20 dB, times one source or two sources 12.8° apart. Each limit applies
  cell by cell, to its point estimate and to its interval. No further
  multiplicity correction is applied.
- **Reported, but not deciding:**
  - the conditions with one error type;
  - the other scales;
  - the plain fit and calibrated MUSIC;
  - the RMSE ratio to the oracle, which shows the cost of imperfect
    calibration, not room for ML.
- **Which run.** The gate is decided on the full run, never on `--quick`,
  and only on a run whose data checks pass (§5.9).

| Result | Next step |
|---|---|
| Fails | Recommend stopping, and draft the finding "calibration plus maximum likelihood is enough" |
| Passes | Name the cells with room. Then, first, test classical joint estimation of the angles and the array errors, in its own PR, with its criterion fixed before its run (§8 item 15). Only then propose a D3 plan. D3 does not start without the author's approval |

### Result (2027-01-01): the gate fails

Read on the full main run `data\track_d\d2-v2` (benchmark `d2-v2`, commit
`360ea34`), whose ten data checks all pass:

| Gate cell | Method 5b: RMSE / bound [95 %] | Outlier rate 5b − oracle [95 %] | Room |
|---|---|---|---|
| `s2_all_x1.0_one_snr+00` | 1.02 [0.97, 1.08] | 0.000 [0.000, 0.000] | no |
| `s2_all_x1.0_one_snr+10` | 1.04 [0.99, 1.10] | 0.000 [0.000, 0.000] | no |
| `s2_all_x1.0_one_snr+20` | 1.13 [1.07, 1.20] | 0.000 [0.000, 0.000] | no |
| `s2_all_x1.0_two12.8_snr+00` | 0.98 [0.94, 1.03] | 0.000 [0.000, 0.000] | no |
| `s2_all_x1.0_two12.8_snr+10` | 1.04 [1.00, 1.09] | 0.000 [0.000, 0.000] | no |
| `s2_all_x1.0_two12.8_snr+20` | 1.26 [1.19, 1.33] | 0.000 [0.000, 0.000] | no |

- **Neither rule is met in any cell.** Methods 5b and 6 had no outliers in
  these cells.
- **The gate was recomputed twice from the raw CSV files**, by a
  separately written script and by an independent script. All six ratios,
  outlier rates and decisions match ([`VALIDATION.md`](../VALIDATION.md)
  §5c).
- **The next step follows the table above.** The finding "calibration plus
  maximum likelihood is enough" is written as
  [`TRACK_D_FINDING.md`](../TRACK_D_FINDING.md): no useful room for ML in
  the tested conditions, with its limits.
- **Stopping.** Classical joint estimation (§8 item 15) is not needed,
  and D3 does not start.

## 7. D3, for context only (not implemented)

One small MLP that estimates the array-error parameters from the same
calibration data, followed by classical DOA. It would be compared with one
direct covariance MLP and with all the methods of §5.4, on unseen array
errors and a different angle distribution.

A D3 plan would also have to settle:

- **The prior.** A network trained on simulated arrays learns the error
  distribution as a prior. The regularized fit (§4.6) already gives the
  classical side such a prior, and the calibration-limited bound (§4.7)
  counts it, so the gate measures room beyond it.
- **Joint estimation first.** If the gate passes, classical joint
  estimation of the angles and the array errors is tested before any D3
  plan (§6).
- **Gates and later stages** (robustness, holdout), fixed before any run as
  here. Revision 2's gates GD1–GD3, its hypothesis H_DOA and its stages
  D3–D5 were dropped.

## 8. Open points

Points that the brief leaves open, with their status. On 2026-12-30 the
author decided items 1 to 4 and 12, and the center angle of item 5 (Appendix A); on 2026-12-31 item 13, and items 5 to 11 and 14 (§5.10).
Each open item has a planning value that stands until the phase shown
decides it.

| # | Point | Value | Status |
|---|---|---|---|
| 1 | Forward-backward averaging and spatial smoothing assume an ideal, shift-invariant line array. With array errors or a calibrated model they do not hold | Ideal-model MUSIC keeps forward-backward averaging, as the brief says. Calibrated MUSIC, maximum likelihood and the oracle use the sample covariance. Spatial smoothing only with the ideal model | Decided 2026-12-30 |
| 2 | D2 shows the bound for the true array, but D1's list does not extend `stochastic_crb` | D1 adds the array model to `stochastic_crb`, tested against numerical derivatives. The default stays unchanged | Decided 2026-12-30 |
| 3 | Coupling: reciprocal or not | Reciprocal (§4.5). Non-reciprocal coupling cannot be identified from three captures when positions are fitted too. Even reciprocal coupling cannot be told apart from position errors at zero coupling (§4.6) | Decided 2026-12-30 |
| 4 | Which error types the calibration fits | All four, in every condition and in Study 1, by both fits (§4.6): the calibration does not know which errors are present | Decided 2026-12-30 (Amendment 1 A) |
| 5 | Source angles | **Center angle:** Study 2 uniform over ±60°; Study 1 uniform over ±2° (main result) and ±60° (second result). **Planning, for the rest:** equal powers and uncorrelated sources, the same draw for every method. Also reported, outside the gate: whether every source lay inside the calibrated span (±40°). The 6.4° outlier limit is defined at broadside, so it is stricter near ±60°, where the beam is wider. It is the same for every method | Center angle decided 2026-12-30 (Amendment 1 D); the rest decided 2026-12-31 (§5.10) |
| 6 | Matching estimates to sources | The permutation with the smallest total squared error | Decided 2026-12-31 (§5.10) |
| 7 | Interval methods | Wilson score intervals for rates; a paired bootstrap over trials (2,000 resamples) for ratios, differences and the threshold SNR | Decided 2026-12-31 (§5.10) |
| 8 | Trials per cell | 1,000, about ±1.4 percentage points at a 5% rate, unless the `--quick` timing rules it out | Decided 2026-12-31 (§5.10) |
| 9 | Runtime and memory | Wall time per estimate, with the calibration timed separately. Peak memory from `tracemalloc`, in a separate short pass so that it does not slow the main run | Decided 2026-12-31 (§5.10) |
| 10 | Coherent sources | None in D2, because the brief's studies have none, so spatial smoothing is not used there. D1's tests cover coherent sources | Decided 2026-12-31 (§5.10) |
| 11 | Threshold outside the grid | Reported as "above +20 dB" or "at or below −20 dB" | Decided 2026-12-31 (§5.10) |
| 12 | D2 needs multi-source estimates from the Bartlett and MUSIC spectra, which the brief's D1 list lacks | D1 adds them (§4.2) | Decided 2026-12-30 |
| 13 | Nuisance parameters of the calibration-limited bound | Each calibration capture and the trial have their own unknown source powers and noise power | Decided 2026-12-31 |
| 14 | The prior inside the calibration-limited bound at scales other than 1. The gate uses scale 1 only, where the two readings agree | The prior of the scale under test. At scale 0 the errors are known to be zero, so the bound equals `stochastic_crb` for the true array | Decided 2026-12-31 (§5.10) |
| 15 | The step after a passed gate: classical joint estimation of angles and array errors (Amendment 1 C) | Its method, and the criterion that decides whether a D3 plan follows, are fixed in its own plan before its run | Not needed: the gate failed on 2027-01-01 (§6, Result) |

## 9. What the repository has today

- [`array`](../../src/radar_sim/array.py), for an ideal line array only:
  - `steering_vector`;
  - Bartlett, MVDR and MUSIC spectra, and `pick_peaks`;
  - `forward_backward` and `spatial_smoothing`;
  - `simulate_snapshots`, with uncorrelated or fully coherent sources;
  - `stochastic_crb`;
  - `music_doa_single`: one source, a global search with refinement.
- `radar_eq.ula_beamwidth_deg`: the half-power beamwidth,
  0.886 / (N d cos θ) radians.
- [`tests/test_array.py`](../../tests/test_array.py): the bound against its
  closed form; MUSIC within 0.9 to 1.15 of it at 10 dB and breaking down at
  −20 dB; coherent sources that need smoothing.
- [`scripts/mutation_check.py`](../../scripts/mutation_check.py): four
  planted bugs in `array`.
- [Notebook 5](../../notebooks/05_array_processing_and_doa.ipynb): MUSIC
  against the bound.

Missing, and added by D1:

- the array model;
- maximum-likelihood DOA;
- multi-source peak estimates;
- the array-error model;
- the plain and the regularized calibration fit;
- the bound for an arbitrary array;
- the calibration-limited bound.

## 10. Deferred

- Source counting (MDL, AIC) and an unknown number of sources.
- Root-MUSIC and ESPRIT.
- Partially correlated and coherent sources in the diagnostic.
- Classical joint estimation of angles and array errors: the first step if
  the gate passes (§6), before any D3 plan.
- Any learned estimator, until the gate passes and the author approves a
  D3 plan. This includes revision 2's raw-snapshot input comparison and its
  hybrid in which a network proposes angles for maximum likelihood to
  refine.
- Planar and wideband DOA.
- Tracks A, B and C: [`DEFERRED_TRACKS.md`](DEFERRED_TRACKS.md).

## 11. Changes from revision 2

| Revision 2 | Revision 3 | Why |
|---|---|---|
| One plan with four tracks | Track D only; A, B and C moved unchanged to `DEFERRED_TRACKS.md` | Brief, PR 0 |
| First gate (GD0): maximum likelihood or array errors against MUSIC | The gate compares calibrated maximum likelihood (regularized fit) with the calibration-limited bound and with the oracle's outlier rate, all errors on, scale 1 (§6) | GD0 shows room for a better classical method, not for ML (§1); Amendment 1 C |
| Gates GD1–GD3, hypothesis H_DOA, stages D1–D5 | Stages D1 and D2, the gate, D3 as context only | Brief |
| A benchmark prior: 1–3 sources over ±60°, 10–1,000 snapshots, correlation 0–1, an unknown-count variant | Study 1 and Study 2 (§5.5, §5.6), with a known count; Study 1's main result near broadside | Brief; Amendment 1 D |
| Calibrated variants, with unspecified calibration data | The calibration rule (§2.3); a plain and a regularized fit (§4.6) | Brief; Amendment 1 A |
| The stochastic bound for an ideal array | Also the calibration-limited bound (§4.7) | Amendment 1 B |
| Working rules from serdes-simulator | Also: inline comments, code in modules rather than notebooks, an audit before each exit, run folders, a commands file, a separate analysis tool and an algorithm document (§2.2) | The author's rules of 2026-12-30 |
| D1 with MDL and AIC counting | D1 with calibration; counting deferred | Brief |
| Learned estimators: two hybrids, a direct MLP, a raw-snapshot comparison | D3 context: a calibration MLP and a direct covariance MLP | Brief |

## Appendix A. Amendment 1, 2026-12-30

The author sent this on 2026-12-30. It is recorded verbatim, except for its
closing paragraph, which gave instructions for committing PR 0. It amends
the brief. Where the two differ, the amendment wins.

- Its items 1 to 3 are §8 items 1 to 3; its item 4 is §8 item 12.
- Its section numbers (§4.6, §6, §8 item 4) refer to this plan.

```text
Items 1, 2 and 3: accepted. Item 4 (two-source estimates in D1): accepted.
Before committing PR 0, update the plan as below. This AMENDS the brief: keep
the brief verbatim, and record this as "Amendment 1, 2026-12-30" in the plan.
Where they differ, the amendment wins.

A. Calibration: two fits, both reported
 - Plain least squares, as planned.
 - Regularized least squares: residuals weighted by their expected noise, plus
   a Gaussian prior with the variance of each scale-1 error distribution.
   Documented and explicit, never a hidden default. The prior stays at scale 1
   at every scale.
 - Both fit all four error types in every condition (§8 item 4: accepted).
 - §4.6: position and coupling become inseparable as coupling goes to zero,
   even with reciprocity. Report conditioning against coupling strength. Test
   exact recovery only where it is identifiable; elsewhere, test that the null
   directions are reported.

B. New bound in D1
 - Calibration-limited bound: a hybrid Cramer-Rao bound on the angles, with
   the array errors as nuisance parameters. Information = error prior +
   the three calibration captures + the trial's snapshots. Source covariance
   and noise power are unknown.
 - Tests: tends to stochastic_crb for the true array as calibration noise goes
   to zero in an identifiable case; Fisher terms match numerical derivatives.
 - State that it is approximate, because the true errors are not Gaussian.

C. New gate after D2 (replaces §6)
 The classical side is calibrated ML with the regularized fit. There is room
 for ML only if, in at least one scale-1 condition with ALL error types on:
 - its RMSE is at least 1.5 times the calibration-limited bound, with the
   lower 95% limit above 1.2; or
 - its outlier rate is at least 5 points above the oracle's, with the 95%
   interval of the difference excluding zero.
 For the RMSE ratio, pool squared errors and bounds over the same trials.
 Conditions with one error type are reported but do not decide the gate.
 Keep the oracle ratio in the report. It shows the cost of imperfect
 calibration, not room for ML.
 If the gate passes, first test classical joint estimation of angles and array
 errors. Only then propose D3.

D. Angles
 - Study 2: center uniform over +/-60 degrees, as planned.
 - Study 1: main result with the center uniform over +/-2 degrees; +/-60 as a
   second result. The +10 dB and -2 dB sanity values apply near broadside only.

E. My rough probe, for sanity only. Do not tune toward it.
 All errors, scale 1, 20 dB, 100 snapshots, regularized fit:
 one source 1.75x oracle and 1.16x the new bound;
 two sources 1.70x and 1.27x.
 Plain fit of all types with only gain, phase or position errors present:
 6 to 16% outliers.
```

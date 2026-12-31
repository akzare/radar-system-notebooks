# DOA estimation with array errors: algorithm and model

**Status, 2026-12-30.** This document explains the models and algorithms of
Track D of the [ML plan](ML_RADAR_DETECTION_PROPOSAL.md).

- Sections 3 and 4 describe code that exists today, in
  [`radar_sim.array`](../../src/radar_sim/array.py).
- Sections 5 to 9 describe what stages D1 and D2 will implement. None of it
  is implemented yet.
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
([`VALIDATION.md`](../VALIDATION.md)).

## 5. Array model and array errors (planned, D1)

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
(plan §2.2 item 2).

## 6. Calibration (planned, D1)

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

At zero coupling the plain fit is singular along this direction. Its
condition number falls roughly as the inverse of the coupling amplitude,
from about 10⁴ at 0.001 to about 50 at 0.178 (plan §4.6). The prior pins
the direction. The plan's §4.6 gives the weights, the prior's standard
deviations and the tests.

## 7. Bounds (planned, D1)

- **Stochastic Cramér-Rao bound for any array model.** The formula of §4,
  with D = da/dθ taken from the array model. It holds when the array is
  known exactly.
- **Calibration-limited bound.** A hybrid Cramér-Rao bound on the angles in
  which the 35 error parameters are unknown. Its information has three
  parts: the Gaussian error prior, the three calibration captures, and the
  trial's own snapshots. Each data part follows the Slepian-Bangs formula
  J_mn = N tr(R⁻¹ ∂R/∂m R⁻¹ ∂R/∂n). The source covariances and noise powers
  are unknown too. It is approximate, because the true errors are uniform,
  not Gaussian (plan §4.7).

## 8. Maximum-likelihood DOA (planned, D1)

Deterministic maximum likelihood for K known sources maximizes

tr(P_A R̂),   P_A = A (AᴴA)⁻¹ Aᴴ,

over the K angles. P_A projects onto the span of the K steering vectors.

- **One source.** The criterion is aᴴ R̂ a / aᴴa, so for the ideal array it
  peaks where the Bartlett spectrum peaks.
- **Coherent sources.** Maximum likelihood needs no spatial smoothing for
  them, unlike MUSIC.
- **Search.** A global coarse search over −90° to +90°, then local
  refinement. For three sources, alternating projection: one angle at a
  time, the others held.

## 9. The diagnostic and the gate (planned, D2)

| Study | Array | Question |
|---|---|---|
| Study 1 | Perfect | Where does each method break down (threshold SNR)? |
| Study 2 | Errors of each type alone and all together, at four scales | What do the errors cost, after calibration? |

The gate (plan §6) asks whether calibrated maximum likelihood with the
regularized fit is clearly worse than the calibration-limited bound, or
has clearly more outliers than the oracle. The test uses scale 1 with every
error type on. If the gate fails, the finding is that calibration plus
maximum likelihood is enough. If it passes, classical joint estimation of
angles and errors comes first, and only then a D3 plan.

## 10. Roadmap and status

| Phase | Content | Status |
|---|---|---|
| PR 0 | The plan, Amendment 1, the commands file and this document | Under review |
| PR 1, stage D1 | §5 to §8 | Not started |
| PR 2, stage D2 | §9 | Not started |
| Gate | Plan §6 | — |
| D3 | A learned estimator | Only after a passed gate and your approval |

## 11. Results so far

- **Planning probe, 2026-12-30.** A noise-free probe of the calibration
  geometry found the null direction of §6 and the conditioning table in
  plan §4.6. It is a planning check; D1 recomputes it with tested code.
- **Your probes** (plan §5.8) are for sanity only. Nothing is tuned toward
  them.

## 12. Files

| File | Content | Status |
|---|---|---|
| [`src/radar_sim/array.py`](../../src/radar_sim/array.py) | Steering vectors, spectra, covariance tools, the stochastic bound | Exists; D1 extends it |
| [`tests/test_array.py`](../../tests/test_array.py) | Its tests against closed forms | Exists |
| D1 and D2 modules | Array model, errors, calibration, maximum likelihood, bounds, the diagnostic and its analysis | Named in PR 1 and PR 2 |
| [`ML_RADAR_DETECTION_PROPOSAL.md`](ML_RADAR_DETECTION_PROPOSAL.md) | The plan: phases, tests, gate | Active |
| [`ML_RADAR_COMMANDS.md`](ML_RADAR_COMMANDS.md) | The commands you run | Setup and tests now |
| [`TRACK_D_REVIEW_BRIEF.md`](TRACK_D_REVIEW_BRIEF.md) | The review brief, verbatim | Recorded |

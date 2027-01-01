# Deferred tracks A, B and C: ML-assisted profile selection and a learned detector

**Status:** deferred on 2026-12-30, when a review made Track D the active
plan. This file is revision 2 of
[`ML_RADAR_DETECTION_PROPOSAL.md`](ML_RADAR_DETECTION_PROPOSAL.md)
(2026-12-29), moved unchanged except for two things: this header, and §11
(Track D), which is now a pointer because Track D's current plan is in that
file. Simulator-only. Nothing in it is implemented, and it makes no field or
hardware claim.

**How to read it:**

- Section numbers are those of revision 2, so the cross-references in the
  text still work. References to §11 and its subsections (§11.2, §11.7)
  lead to the pointer.
- Statements about the repository describe it at `d33083e` (v0.3.0).
- The Track D material that remains here (verdict item 7, its rows in §2
  and §3.1, and §14–§17) is the revision-2 version, kept for the record.
- A track restarts only with the author's approval. Its gates are then
  reviewed against the Track D findings and fixed again before any run.

**Inputs:**

- revision 1 of this document: an ML warm start refined by a constrained
  contextual Bayesian optimizer;
- `serdes-simulator` at `main` `21b65f4`: the
  [V2 plan](https://github.com/akzare/serdes-simulator/blob/main/docs/design_doc/ML_EQUALIZER_V2_PLAN.md)
  (revision 3), the
  [V1 audit](https://github.com/akzare/serdes-simulator/blob/main/docs/design_doc/ML_EQUALIZER_V1_AUDIT.md)
  and the Stage 1a results;
- `predictive-maintenance-notebooks`:
  `docs/design_doc/REPO_ALIGNMENT_PROPOSAL.md` (2026-12-29);
- this repository at `d33083e` (v0.3.0).

**Tracks:**

| Track | Question | Order |
|---|---|---|
| D | Does a learned DOA estimator beat MUSIC and maximum likelihood where they fall short of the bound? (§11) | First: its classical baselines and its bound already exist |
| B | Can one CPI plus a learned residual choose the processing profile as well as several CPIs of analytic selection? (§4–§10) | Second: the main hypothesis of profile selection |
| A | The same profile selection with several CPIs (§5.4) | A one-time check inside the profile-selection study |
| C | Can a learned detector replace CFAR? (§12) | After profile-selection Stage 1a, which builds its scenes and truth |

Tracks A and B keep the names of their SerDes counterparts (§3.2). Tracks C
and D have no SerDes counterpart, but they follow the same method:
classical baselines and bounds first, gates fixed before each run, and a
negative result counts as a result.

## 1. Verdict

1. **Keep the goal, and say exactly what ML replaces.** The goal is still to
   choose a legal clutter-processing and CFAR profile from a short
   observation, sooner than conventional search, without breaking the
   false-alarm budget. In this main plan, ML replaces the *selection step*:
   today a fixed profile, a hand-made switching rule such as VI-CFAR, or a
   search. It does not replace the canceller, the Doppler FFT or the CFAR.
   serdes-simulator splits the work the same way: ML ranks CTLE settings,
   and FFE/DFE adaptation stays conventional. Whether a learned detector can
   replace CFAR is tested separately, in Track C.
2. **Physics first.** Where its assumptions hold, radar theory already
   predicts the ranking. In homogeneous exponential clutter, CA-CFAR with the
   largest legal window has the smallest CFAR loss, and a canceller's clutter
   attenuation and target loss follow from the slow-time covariance. An
   analytic selector computed from the baseline observation (V2.0) is
   therefore the primary baseline, and every ML result is compared with it
   scene by scene. It is the radar counterpart of SerDes V2.0, which computes
   COM online from an estimated pulse.
3. **Expect today's simulator to be degenerate.** Its clutter is homogeneous
   Gaussian, centered on zero Doppler and independent between range cells.
   One constant profile is probably near-oracle there. That is the radar
   version of SerDes V1, where one CTLE corner won 54 of 72 test scenarios and
   the policy fell back to conventional search in 67 of 72. SerDes fixed this
   by redesigning its benchmark on physical grounds, and its Stage 1a gate
   then passed for all four receiver profiles. Stage 1 here measures the
   degeneracy before any model exists. The scene profile is fixed by physical
   arguments, never chosen because it makes ML look good.
4. **ML is re-scoped** to what the analytic model cannot get from a short
   observation: heavy-tailed clutter whose tail one CPI cannot pin down,
   heterogeneous scenes (clutter edges, interfering targets) and non-Gaussian
   clutter spectra. The claim becomes: *a learned residual lets a radar that
   observes one CPI choose as well as a radar that first spends several more
   CPIs characterizing the clutter.* It mirrors the SerDes claim that a
   learned correction lets a baud-rate receiver match one that takes an extra
   half-UI measurement.
5. **Count radar time, not candidates.** Reprocessing a captured CPI with
   another profile costs compute, not dwell time, so counting candidate
   evaluations would overstate any benefit. The primary efficiency metric is
   the number of CPIs needed to reach a verified profile at the false-alarm
   budget.
6. **Most of any gain will probably come from the analytic selector, not
   from ML.** Report it that way. If ML misses its gate, the result is "the
   analytic selector is enough", and it is published as such.
7. **Run DOA first (Track D).** A learned DOA estimator has validated
   classical competitors and a hard bound already in this repository, so it
   is the quickest honest ML-versus-classical result. MUSIC reaches the
   Cramér-Rao bound above its threshold SNR, so the room lies in the
   threshold region and under array errors (§11).
8. **Test replacing CFAR directly, but gated (Track C).** In homogeneous
   clutter a learned detector cannot gain more than CA-CFAR's remaining CFAR
   loss, about 0.5–2 dB at Pfa 10⁻⁶. Its real test is whether its
   false-alarm rate holds on clutter it never saw (§12).

## 2. Revision 1, point by point

| Revision 1 | Revision 2 | Why |
|---|---|---|
| The ML warm start is the first selector | The analytic selector V2.0 comes first and is the primary baseline | In SerDes V1 the small regret came from the fallback, not the model; the SerDes reviewer made the physics-only predictor the main baseline |
| Nothing checks that the profile choice matters | A problem-relevance diagnostic and gate G0 come before any ML | SerDes V1 was nearly degenerate (§1) |
| Constrained contextual Bayesian optimizer | Rank, measure the top K (1–3), check consistency, escalate to conventional search. Bayesian optimization and calibrated stopping are deferred | SerDes V1 and V2 both defer it: it adds complexity before the simple policy has shown a benefit |
| The model outputs a profile and an out-of-distribution signal | The model predicts a residual on the analytic figure of merit. The fallback uses measured-versus-predicted consistency and a k-NN distance calibrated on validation | In SerDes a min/max box over the features rejected even interpolation families (V1 audit A5). `pdm_sim` already tests a k-NN distance with nominal-quantile calibration |
| Pd and Pfa per profile | A continuous label, detectability loss in dB at the declared false-alarm rate, plus stratified Pd. Feasibility comes from an empirical false-alarm bound. Label noise is measured first | Pd saturates and is binomially noisy. A regret in dB is comparable with the SerDes eye-SNR regret |
| "Fewer full candidate evaluations" | Acquisition CPIs are primary; compute and candidate count are secondary | §1 item 5 |
| One comparison of six methods | A baseline ladder and an attribution grid that separate the evaluator, physics and ML effects (§6) | SerDes review item 6 |
| Phases with deliverables | Gates fixed before each run (G0–G3), a pre-registered pass bar, one small PR per stage | SerDes V2 §8–9; predictive-maintenance §7 |
| LMS/NLMS kept "where appropriate" | The NLMS predictor is a documented control, not a catalog entry | Notebook 3: it cancels stationary targets along with the clutter |
| No end-to-end learned detector | Track C tests one, gated by its ceiling over CA-CFAR and by false-alarm control on unseen clutter (§12) | "Can ML replace CFAR?" deserves a direct test rather than a deferral |
| No DOA estimation | Track D tests a learned DOA estimator against MUSIC, maximum likelihood and the Cramér-Rao bound, as the first ML experiment (§11) | Its baselines and its bound already exist and are validated |
| Legal discrete actions; frozen waveform, PRF, CPI, gain and ADC; leakage rules; false-alarm evidence; operational boundary | Unchanged | Still right; kept in §13 |

## 3. One pattern, three repositories

### 3.1 What each repository owns

This extends the ownership table of the predictive-maintenance alignment
proposal (§3 there).

| | serdes-simulator | predictive-maintenance-notebooks | radar-system-notebooks |
|---|---|---|---|
| Question | Which CTLE setting at link-up? | Is a running link drifting toward failure? | Which processing profile for this scene, from a short observation? Can learned components replace CFAR or MUSIC? |
| ML supports | Ranking a CTLE catalog | Raising an alarm | Ranking a legal clutter-processing and CFAR catalog; detection (Track C) and DOA estimation (Track D) as tests |
| Stays conventional | FFE/DFE adaptation, clock recovery | The DSP that produces the telemetry | Range compression and the Doppler FFT; the canceller and CFAR outside Track C |
| Classical baseline | Reference CTLE, coarse-to-fine search | Fixed CMIS-style thresholds | Fixed validated profile, VI-CFAR-style switching, search; MUSIC (Track D) |
| Physics baseline | COM online from an estimated pulse (V2.0) | Physics features T3 (gate G3 there) | Analytic selector from estimated clutter statistics (V2.0); maximum likelihood and the Cramér-Rao bound (Track D) |
| Main metric | Eye-SNR regret in dB; acquisition symbols | Warning lead time at a false-alarm budget | Detectability regret in dB at a false-alarm budget; acquisition CPIs; DOA error relative to the bound |
| Never contains | Detectors, alarm evaluation | Channel or receiver models | Waveform, PRF, gain or other transmit and hardware control |

The life cycle has the same four steps in both systems: acquisition (here,
profile selection on entering a mode or a new environment), operation (the
CFAR adapts cell by cell), monitoring (false-alarm drift, which is the
predictive-maintenance problem) and recovery (rollback to the last-known-good
profile).

### 3.2 SerDes V2 elements and their radar counterparts

| SerDes V2 | Radar revision 2 |
|---|---|
| CTLE catalog, 625 or 1,715 tuples | Legal profile catalog, up to 1,080 entries (§4.2) |
| Reference CTLE `ctle-S0-L2-M2-H2` | Reference profile R0 (§4.2) |
| Three short known-pattern bursts | One or more baseline CPIs processed with R0 (§5.1) |
| CMIS minimum eye SNR in dB | Detectability loss in dB at the declared false-alarm rate (§4.3) |
| Physics selector V2.0: COM from an estimated pulse | Analytic selector V2.0: predicted loss and false-alarm rate per profile (§5.2) |
| Fast evaluator: fewer symbols, independent streams | Field-observable evaluator: injected synthetic targets and exceedance counts on the capture (§5.3) |
| Track B, baud-rate receiver; Track A, with a T/2 burst | Track B, one CPI; Track A, several CPIs (§5.4) |
| H_ML: close ≥ 80% of the baud-rate-to-T/2 gap | H_ML: close ≥ 80% of the one-CPI-to-multi-CPI gap (§5.4) |
| Acquisition symbols | Acquisition CPIs, plus compute (§5.6) |
| Receiver profiles P1–P4, each with its own dataset | Operating modes M1 and M2, each with its own dataset (§4.1) |
| Stress matrix, test-only families T1 and T2, calibrated stress | Scene matrix, test-only families S1 and S2, calibrated stress (§7) |

### 3.3 Where radar differs, and what follows

- **All profiles see the same capture.** Every profile can reprocess one
  buffered raw CPI, so common random numbers are physically real here. In
  SerDes they are not: hardware measures candidates one after another, with
  independent noise (V2 plan §3.5). A paired comparison on one capture is
  realistic. Generalizing to the next CPI still needs independent captures.
- **The objective cannot be observed in the field.** SerDes measures eye SNR
  on a known training pattern. A radar in an unknown scene has no target
  truth. Labels come only from simulation, controlled scenes or digitally
  injected targets (§5.3). A known transmitted waveform alone does not make
  detection supervised.
- **The false-alarm budget cannot be checked in one CPI.** A 128 × 256 map
  has 32,768 cells and, at Pfa 10⁻⁶, expects 0.03 false alarms. Showing
  Pfa ≤ 10⁻⁶ at 95% confidence with no false alarm observed needs about
  3 × 10⁶ cells, about 92 such maps. Each profile's false-alarm rate must
  therefore be *predicted* from the clutter statistics and verified over long
  runs. That prediction is where a model, analytic first and learned only if
  needed, cannot be avoided. It plays the role that eye SNR plays for BER in
  SerDes.

### 3.4 Flow

The DSP chain does not change: raw pulses, range compression, canceller,
Doppler FFT, CFAR. The selector only sets the canceller, the Doppler window
and the CFAR configuration.

```mermaid
flowchart LR
  A["Baseline CPI with reference profile R0"] --> B["Estimates: noise, clutter spectrum, amplitude shape, heterogeneity"]
  B --> C["Analytic selector V2.0: predicted loss and false-alarm rate for every legal profile"]
  C --> D{"ML gate G3 passed?"}
  D -->|no| E["Rank the profiles"]
  D -->|yes| F["Add the learned residual V2.1"]
  F --> E
  E --> G["Evaluate the top K on the capture: injected targets, exceedances, residue"]
  G --> H{"Consistent with the prediction and inside the training support?"}
  H -->|yes| I["Verify on independent CPIs"]
  H -->|no| K["Conventional search or the validated fixed profile"]
  I -->|pass| J["Promote; keep the last-known-good profile"]
  I -->|fail| K
```

## 4. Profile-selection benchmark: scenes, catalog and score

### 4.1 Scene profile `ml-radar-profile-sim-v1`

The values are planning values, frozen in Stage 1. Every new term is off by
default, and with all of them off the simulator reproduces today's `rdmap`
bit for bit, as serdes-simulator requires of each new model term.

| Element | Today (`rdmap`) | Revision 2 | Reason |
|---|---|---|---|
| Clutter amplitude | Complex Gaussian | Compound Gaussian (K-distributed) with shape ν; ν → ∞ is today's model. The texture correlation in range and across CPIs is declared | Real clutter is heavy-tailed ([MODEL_AND_LIMITS.md](../MODEL_AND_LIMITS.md)), and the CFAR factors assume exponential power |
| Clutter spectrum | Gaussian, centered on zero Doppler | Gaussian with a mean velocity (moving clutter such as weather or sea) and a spread | A canceller's notch at zero Doppler misses moving clutter |
| Spatial structure | Homogeneous, independent between range cells | Range-varying clutter-to-noise ratio (CNR) with 0–2 edges | Notebook 4: GO controls false alarms at an edge, and SO is the worst there |
| Targets | Point targets, integer-sample delays | 0–5 per map, Swerling 0 or 1, fractional range and Doppler offsets, interferers inside one CFAR window | Masking (notebook 4) and straddle loss |
| Harmless variation | None | Noise-floor and CNR drift within specification, in every family | Without it a trivial selector looks perfect (predictive-maintenance §6) |
| Noise | White complex Gaussian | Unchanged | — |
| Waveform, PRF, CPI, gain, ADC | Fixed | Fixed | Ambiguity, coverage and hardware safety are not ML knobs |
| Operating modes | — | Pre-registered: M1, a short CPI (16 pulses); M2, a long CPI (128 pulses). Each has its own dataset and results | As with the SerDes receiver profiles P1–P4, a mode is not a factor inside one dataset |

### 4.2 Legal profile catalog

The catalog version is part of every result. Planning values:

| Control | Codes | Notes |
|---|---|---|
| Slow-time filter | None, 2-pulse or 3-pulse canceller | `rdmap.pulse_canceller` shortens slow time by its order, so each profile has its own Doppler grid; the matching rule maps truth onto it |
| Doppler window | Rectangular, Hann, Chebyshev | Trades leakage of residual clutter against resolution |
| CFAR | 1-D CA, GO, SO or OS along range, with 8, 12 or 16 training and 2 or 3 guard cells per side; 2-D CA with the same sizes | 30 configurations. 2-D GO, SO and OS join only after they are implemented and validated |
| Threshold offset | 0, +1, +2 or +3 dB above the factor for the declared Pfa | The only way an exponential-model CFAR can meet a budget in heavy-tailed clutter. A small legal set, not a free threshold |

That gives up to 3 × 3 × 30 × 4 = 1,080 profiles per mode. A geometry is
legal only if it fits the mode's map and the required map regions stay
testable. The reference profile R0 is the 2-pulse canceller, the Hann window
and 1-D CA-CFAR with 12 training and 2 guard cells per side, with no offset.

### 4.3 Score, constraint and label check

- **False-alarm policy.** Declare the budget and its unit before testing:
  per tested cell, per map or per second. A profile is *feasible* in a scene
  if the one-sided 95% upper bound of its false-alarm rate, counted with
  truth on target-free cells, is within the budget. Infeasible profiles get
  no score, and the oracle is the best feasible profile. A scene with no
  feasible profile is reported as such and counts as a failure for every
  method.
- **Score.** D(c) is the target SNR at which profile c reaches Pd = 0.9, per
  declared target stratum. It is referred to the target's integrated SNR in
  its range-Doppler cell without clutter or processing losses. The loss is
  L(c) = D(c) − D_ideal, with D_ideal from
  `cfar.required_snr_db(0.9, pfa, model)`. It collects the canceller, window,
  straddle, CFAR and clutter-residue losses in one number. Regret is
  L(c) − L(oracle), and lower is better. Also report Pd at a fixed SNR and
  the weakest important stratum, as revision 1 required.
- **Estimation.** In simulation, inject targets at a grid of SNRs in each
  scene, fit Pd(SNR) with a monotone curve, read off D, and give a bootstrap
  interval.
- **Label check, before any ML.** With common random numbers, a
  profile-minus-reference difference should repeat across seeds much more
  tightly than the absolute value does (SerDes: 0.003 dB against 0.034 dB).
  Measure both spreads in Stage 1a and count the near-ties within that noise.
  The regret bars of §9 are checked against it before the holdout run.

### 4.4 Problem-relevance diagnostic

Computed per mode and family, from the exhaustive truth-based evaluation
only:

- the oracle headroom over R0;
- the regret of the best constant profile, chosen leave-one-family-out;
- the number of profiles within label noise of the best;
- how often R0, the best constant profile and the oracle meet the budget.

It is reported for every family and never used to drop scenes.

## 5. Profile-selection design

### 5.1 Reference observation

1. Process N_ref CPIs with R0: one for Track B, several (planning: 8) for
   Track A. R0 is the safe baseline the radar runs anyway.
2. Before estimating, censor the cells that R0 detects and their guard
   cells, so targets do not contaminate the clutter estimates.
3. Charge every CPI to the acquisition cost.

### 5.2 Analytic selector (V2.0)

**Estimates,** per range region, each with an interval:

- the noise floor, robust, from Doppler bins away from the clutter;
- the CNR, mean clutter velocity and spread, from slow-time lags 0–2
  (pulse-pair), with the fit residual;
- the amplitude shape ν, from the normalized intensity moment
  E[I²]/E[I]² = 2(1 + 1/ν);
- heterogeneity: edge positions from CNR steps, the variability index and
  mean ratio of each CFAR window (the VI-CFAR statistics), and the count of
  strong outliers.

**Prediction for every legal profile:**

- canceller and window: the clutter residue and the target response from the
  estimated slow-time covariance (wᴴRw), averaged over the declared
  target-velocity strata;
- CFAR loss in homogeneous exponential clutter: for a Swerling 1 target, each
  variant's Pd is its false-alarm formula with α replaced by α/(1 + SNR), so
  [`cfar`](../../src/radar_sim/cfar.py) already contains the pieces;
- where no closed form applies (edges, interferers, K clutter): evaluate the
  profiles on a *replica*, synthetic CPIs drawn from the fitted model with
  injected targets at the declared strata. The replica uses only observable
  estimates, so it is legal at deployment, and it is exact when the fitted
  model is right. Its compute is charged;
- each profile's false-alarm rate, from the fitted amplitude model and the
  threshold offset.

**Choice:** the lowest predicted loss among the profiles whose predicted
false-alarm rate is inside the budget, with a margin set on validation.

**Identifiability.** SerDes found that one reference observation cannot
separate its two noise terms (V2 plan §3.4). The radar version: Stage 2
reports which parameters one CPI can pin down, for example ν near the
Gaussian limit or the texture correlation, and what selection costs when a
parameter is held at a default. The selector does not fall back silently to
the Gaussian model.

### 5.3 Field-observable evaluator (DSP, not ML)

For each shortlisted profile, on a copy of the buffered raw capture:

1. Inject synthetic returns of the known transmitted waveform at declared
   SNR and velocity strata, spaced more than one CFAR window apart and away
   from R0's detections. Process the copy and count the injected targets
   found: this is the injected-target Pd.
2. Count the exceedances everywhere else. This is an upper bound on the
   false alarms, because real targets also exceed.
3. Measure the clutter residue after the canceller.

**Limits:**

- Injected returns are ideal point targets. They measure detection of the
  known waveform in the real clutter, not detection of real targets.
- Exceedances overstate false alarms, and one CPI cannot resolve a low
  false-alarm rate (§3.3).
- Each CPI holds only a limited number of injected targets, so ranking many
  profiles this way costs CPIs.
- Injected data never reaches the operational output.

Stage 3 compares this evaluator with the truth-based full evaluator; it
enters the loop only if gate G2 passes. In simulation the full evaluator,
truth-based Monte Carlo over many independent CPIs, produces the labels. Its
final measurement is reported and never used for selection.

### 5.4 ML (V2.1 and later): a residual on the analytic selector

- **Track B, one CPI.** L̂(c) = L_phys,1(c) + f_θ(x, c) and
  log P̂fa(c) = log Pfa_phys,1(c) + g_θ(x, c).
  - Model: one small MLP (2 × 32) with two outputs.
  - Target: the label minus the one-CPI analytic prediction.
  - Inputs: the analytic predictions, their gap to the best predicted
    profile, the profile controls, and compact context: noise floor, CNR,
    clutter velocity and spread, ν with its interval, the VI and MR
    statistics, the outlier count and the mode.
  - Competitors: one-CPI analytic selection (the lower bound) and multi-CPI
    analytic selection (which costs N_ref − 1 more CPIs).
- **H_ML (pre-registered):** on held-out scene families, Track B closes at
  least 80% of the regret gap between one-CPI and multi-CPI analytic
  selection, at the same false-alarm and evaluation budgets.
- **Track A, several CPIs.** A residual on multi-CPI analytic selection. Its
  headroom should be about zero in Gaussian families. Run it once as a
  check, and stop if its residual RMSE is below the label noise.
- **Feature tiers,** as in predictive-maintenance §7: run the residual on T1
  map-level features (exceedance and detection counts, noise floor), then
  T1+T2 (DSP estimates: spectrum, VI and MR, residue), then T1+T2+T3 (the
  analytic predictions). The grid shows whether the physics features add
  anything.
- **Where physics is weak,** for physical reasons only, none chosen by
  observed error:
  1. heavy tails that one CPI cannot estimate (ν, texture correlation);
  2. heterogeneity: edges, interferers, clutter patches;
  3. non-Gaussian clutter spectra (a held-out axis);
  4. combinations of straddle and fluctuation without closed forms;
  5. nonlinearity, such as ADC clipping on strong clutter. This is an
     optional later stage; its analytic competitor is a Bussgang
     linearization, as in SerDes.

### 5.5 Selection and stopping

1. Rank all legal profiles by predicted loss, and drop those predicted to
   break the budget.
2. Evaluate the top K (1–3, chosen on validation) with the field-observable
   evaluator.
3. **Consistency check:** if the injected-target Pd, the exceedance rate or
   the clutter residue differs from its prediction by more than τ (the
   validation p99), escalate to conventional search or the validated fixed
   profile.
4. **Support check:** compute the k-NN distance from the context to the
   training scenes and convert it to its nominal quantile on validation.
   `pdm_sim` already tests this method. Reimplement it here rather than
   import it, so this package keeps NumPy and SciPy as its only
   dependencies.
5. Verify the choice on independent CPIs, and never feed the verification
   back. Keep the last-known-good profile for rollback. Never continue after
   an invalid measurement or a failed verification.

Calibrated sequential stopping and Bayesian optimization are deferred to
V2.4.

### 5.6 Acquisition cost

CPIs = N_ref + Σᵢ N_fresh,i + N_fallback + N_verify

Compute = profile reprocessing + replica evaluations + model inference

- Reprocessing a capture costs compute only. A fresh acquisition costs a
  CPI: 12.8 ms for 128 pulses at 10 kHz, the setup of notebook 3.
- Every method is charged the same way and pays the same verification.
  Candidate count is secondary.
- State the assumed CPI duration and the compute per profile, and show the
  break-even. ML pays only by saving CPIs (Track B) or by fitting a
  real-time compute budget, not by skipping cheap reprocessing.

## 6. Profile-selection baselines and attribution grid

**Ladder,** at equal budgets:

1. R0, the fixed validated profile;
2. the best constant profile on the development scenes;
3. VI-CFAR-style switching between CA, GO and SO (Smith and Varshney, 2000),
   with a fixed canceller rule;
4. coarse-to-fine search over the catalog;
5. the analytic selector V2.0 with a top-K shortlist;
6. the analytic selector plus the ML residual (V2.1);
7. the exhaustive oracle (simulation only).

**Attribution grid:**

| | Coarse-to-fine | Analytic-guided | Analytic + ML |
|---|---|---|---|
| Full evaluator (truth, simulation only) | Baseline | B-full | C-full |
| Field-observable evaluator | A | B | C |

A minus the baseline is the evaluator effect, B − A the physics effect and
C − B the ML effect.

## 7. Scene matrix (Tracks A, B and C)

### 7.1 Training factors

Independent factors, sampled by Sobol or Latin hypercube, per mode:

| Factor | Range (planning) | Basis |
|---|---|---|
| CNR | 0–50 dB | Notebook 3 uses 40 dB |
| Clutter spread | 0.1–2 m/s at X band | Notebook 3 uses 0.5 m/s |
| Mean clutter velocity | 0–10 m/s | Weather and sea clutter |
| Amplitude shape ν | 0.5–20, plus Gaussian | K-distributed clutter |
| Clutter edges | 0–2 per map, steps of 10–30 dB | Notebook 4 |
| Targets | 0–5 per map; SNR across the detectability range; velocities over the unambiguous interval, including near zero and near the blind speeds; Swerling 0 or 1 | — |
| Interferer spacing | 0–2 CFAR windows | Masking |
| Fractional offsets | Uniform in range and Doppler | Straddle |
| Harmless drift | Noise floor ±1 dB, CNR ±2 dB | Predictive-maintenance §6 |

### 7.2 Test-only families (never in training)

- **S1, clutter edge with interferers:** an edge and 2–3 targets within one
  window. The CFAR variants trade failure modes here, and notebook 4 shows
  that no variant is best everywhere.
- **S2, spiky moving clutter:** ν ≤ 1 with a mean velocity, and slow
  targets.
- **Calibrated stress:** lower the target SNR until R0 just reaches Pd 0.5 at
  the budget, so the profile decides whether the target is detected. This
  follows the calibration recipe of SerDes V2 §7.2.

### 7.3 Held-out axes

An unseen ν range, a non-Gaussian clutter spectrum, unseen edge heights, an
extrapolated CNR band and more targets than in training. Each is reported
separately (interpolation versus extrapolation).

### 7.4 Size, splits and records

- At least 400 training and 150 validation scenes per mode (planning, as in
  SerDes).
- Split by scene family, never by adjacent CPIs of one realization.
- All profiles of a scene share its random streams: named `SeedSequence`
  children, with new streams appended at the end so the old ones stay
  identical.
- The fresh holdout is not inspected before the policy is frozen.
- Tools follow the serdes-simulator pattern: `main(argv)` with `--quick`;
  refuse an existing output directory; write `manifest.json` (benchmark ID,
  versions, git commit, command, seeds, catalog version, false-alarm policy,
  matching rule, file checksums) and a readable `report.md`; make the
  measuring function injectable for tests.
- If data ever moves between repositories, use the predictive-maintenance
  rule: versioned files with a manifest, and no shared package, server or
  agent in the data path.

## 8. Profile-selection gates

All gates are fixed in Stage 0, before any run. The values are proposals.

| Gate | Stage | Question | Passes if | Otherwise |
|---|---|---|---|---|
| G0 | 1 | Does the profile choice matter? | In at least one mode, on the full scene profile of §4.1: mean oracle headroom over R0 ≥ 0.5 dB, **and** best-constant regret ≥ 0.2 dB | Headroom alone: publish "use this fixed profile" and stop. Neither: stop, because this simulator cannot show a benefit |
| G1 | 2 | Does the analytic selector earn its place? | V2.0 mean regret ≤ 0.2 dB on validation, and below both the best constant profile and VI-CFAR-style switching | Fix the estimator before any ML |
| G2 | 3 | Can the field-observable evaluator be trusted? | Its choice adds ≤ 0.1 dB mean regret under the full evaluator. Rank correlation, top-K overlap and flip rate are reported against full-versus-full repeats | Keep it out of the loop: analytic selection with conventional fallback only |
| G3 | 5 | Does ML have headroom? | One-CPI analytic mean regret ≥ 0.1 dB on validation | Stop: the analytic selector is enough |

## 9. Profile-selection pass bar

Pre-registered, on a fresh holdout, in priority order:

1. **False alarms:** every promoted profile meets the budget on verification
   (one-sided 95% bound). Violations in at most 1% of scenes, each one
   reported.
2. **Quality:** mean regret ≤ 0.1 dB and p95 ≤ 0.5 dB under the full
   evaluator.
3. **Cost:** at least 5× fewer acquisition CPIs than coarse-to-fine search
   with the same evaluator, at the same quality.
4. **Failures:** at most 2% of scenes with regret above 1 dB; the fallback
   rate is reported.
5. **ML:** Track B beats one-CPI analytic selection and meets H_ML (paired
   per scene, p < 0.05).
6. **Candidate count and compute:** secondary.

Every item is reported for the interpolation scenes, each held-out axis, S1,
S2 and the calibrated-stress scenes. If item 5 fails, the result is
"analytic selection is enough", and it is published as such.

## 10. Roadmap

One small branch and PR per stage. The author runs the long data commands,
which are documented in `docs/design_doc/COMMANDS.md` once the first tool
exists.

**Order across tracks:**

1. Track D, stages D1–D5 (§11.7).
2. Profile selection (Tracks A and B), stages 0–7 below.
3. Track C, stages C1–C4 (§12.6), from profile-selection Stage 1a on. Its
   gate GC2 also needs the analytic selector of Stage 2.

**Profile-selection stages:**

| Stage | Content | Exit |
|---|---|---|
| 0 | This plan. Freeze the modes, catalog, false-alarm policy and unit, matching rule, label definition and gate values | Plan reviewed |
| 1a | Scene profile, part 1: K clutter, moving clutter, edges, several fluctuating targets, fractional offsets, each off by default. Truth-based evaluator, label check, problem-relevance diagnostic | G0 |
| 1b | The rest of §4.1 (harmless drift, non-Gaussian spectra); rerun the diagnostic | G0 still holds |
| 2 | Baselines (best constant, VI-CFAR-style switching, coarse-to-fine) and the analytic selector V2.0, with estimate intervals and the replica | G1 |
| 3 | Field-observable evaluator, checked against truth | G2 |
| 4 | Dataset v1 from the scene matrix (§7): manifest, leakage checks, factor-correlation report | Checks pass |
| 5 | ML headroom gate, then V2.1: one residual MLP on the three feature tiers | G3, then H_ML on validation |
| 6 | V2.2 consistency and support fallback; V2.3 ensemble only if needed | Fallback and failure rates on validation |
| 7 | Freeze; holdout with S1, S2 and calibrated stress | Pass bar (§9) |
| Later | Controlled measured data with trustworthy truth | Separate approval |

## 11. Track D: learned DOA estimation (moved)

Track D is the active plan. Revision 3 of
[`ML_RADAR_DETECTION_PROPOSAL.md`](ML_RADAR_DETECTION_PROPOSAL.md)
(2026-12-30) replaced this section: its benchmark, gates and stages now
follow the review brief recorded there.

## 12. Track C: an end-to-end learned detector

**Question.** At a verified false-alarm rate, does a learned detector beat
the best conventional CFAR and the analytic selector on held-out scene
families? And does its false-alarm rate hold on clutter it never saw?

The track reuses the profile-selection scenes, truth, detectability label
and false-alarm policy (§4, §7).

### 12.1 Ceiling

No detector can beat the clairvoyant one that knows the true noise level.
For a Swerling 1 target in homogeneous exponential clutter, CA-CFAR is
already the best scale-invariant test on its cells, so all it can still lose
is its CFAR loss. At Pd 0.9, from the closed forms in `cfar` (OS with rank
k = 3N/4):

| Reference cells | 16 | 24 | 32 | 64 |
|---|---|---|---|---|
| CA at Pfa 10⁻⁶ | 2.01 dB | 1.31 dB | 0.97 dB | 0.48 dB |
| OS at Pfa 10⁻⁶ | 2.93 dB | 1.94 dB | 1.45 dB | 0.73 dB |
| CA at Pfa 10⁻⁴ | 1.31 dB | 0.86 dB | 0.64 dB | 0.32 dB |

A network that sees the same cells cannot recover this loss, and one that
sees more cells only matches a CA-CFAR with a bigger window. Real room exists
only where CFAR's model fails: clutter edges, interfering targets and
heavy-tailed clutter.

### 12.2 The crux: false-alarm control

- A network does not hold its false-alarm rate on its own, the way CFAR
  does. Its threshold must be set from target-free data of the same
  environment, and verifying 10⁻⁶ takes about 3 × 10⁶ cells (§3.3).
- If its input is not normalized, its false-alarm rate moves with the
  clutter power.
- On clutter it never saw, nothing bounds how often its score crosses the
  threshold.

### 12.3 Input

The range-Doppler map, or CFAR windows taken from it. The matched filter and
the Doppler FFT are fixed by the known waveform and PRF, linear and
essentially lossless, so raw samples add no information. Learning them from
data risks the coherent gain they give for free: 10·log10(128) ≈ 21 dB for
notebook 3's 128 pulses, plus the pulse-compression gain. Raw input appears
only in the input comparison (stage C3). Learning before the FFT makes sense
only where the linear model is wrong, for example interference from other
radars, ADC clipping, IQ imbalance, phase noise or range migration, and then
as a correction, not a replacement.

### 12.4 Competitors

All get the same input cells.

- **Upper bound:** the clairvoyant detector. The simulation knows the true
  clutter power in every cell.
- **Conventional:** R0, the best constant profile, OS, GO and SO CFAR,
  VI-CFAR-style switching, and the analytic selector (§5.2).
- **Learned, in order:**
  1. **L1:** a small MLP on the CFAR window, that is the cell under test and
     its reference cells, divided by their median so that clutter-power
     changes don't move it. Run at every cell, it is in effect a small
     convolutional network, so scikit-learn is enough.
  2. **L2, a hybrid:** the network estimates only the clutter level,
     ignoring targets and edges, and a CA-style threshold decides. It holds
     its false-alarm rate by construction.
  3. **L3:** a deeper convolutional network on the whole map, only if L1 or
     L2 shows headroom.
- Every learned threshold is set on target-free validation cells for the
  declared false-alarm rate, never on test data.

### 12.5 Gates

| Gate | Question | Passes if | Otherwise |
|---|---|---|---|
| GC0 | Is there room? | The best conventional CFAR is ≥ 1 dB behind the clairvoyant detector in at least one scene family | Stop: a learned detector can't pay off |
| GC1 | Sanity in homogeneous clutter | L1 is within 0.2 dB of CA-CFAR with the same cells, and within the budget | If it beats CA, look for leakage first: fixed target positions, shared seeds |
| GC2 | Better detection? | ≥ 1 dB lower detectability than both the best conventional CFAR and the analytic selector, at a verified false-alarm rate, on S1 and S2 | Publish the negative result |
| GC3 | Does its false-alarm rate hold? | Within 2× the budget without recalibration on unseen ν, CNR ±10 dB, and unseen edges and spectra | The recalibration cost, in CPIs, is charged against it |

Besides the metrics of §4.3, report the false-alarm inflation (achieved over
nominal) on unseen families, Pd at the budget rather than AUROC (which is
dominated by false-alarm rates a radar never uses), and the parameters and
multiply-accumulates per cell.

**H_LD (pre-registered, fresh holdout):** L1 or L2 passes GC2 and GC3 on the
held-out families.

**Prediction, for the test to confirm or refute:** L1 ties CA-CFAR in
homogeneous scenes and gains at edges and interferers. It fails GC3 unless
its input is normalized. L2 has the best chance to pass. A selector that
switches between OS and GO by region may capture much of the edge gain,
which is why the analytic selector is in the comparison.

### 12.6 Stages

| Stage | Content | Exit |
|---|---|---|
| C1 | Clairvoyant detector and ceiling report, on the profile-selection Stage 1a scenes | GC0 |
| C2 | L1 and L2, with threshold calibration | GC1 and GC2 on validation (GC2 needs the analytic selector of Stage 2) |
| C3 | Input comparison: raw data cube, range-compressed data, range-Doppler map and CFAR windows, with the same network size and training scenes. Report detectability, the training scenes needed to come within 0.5 dB of the best input, compute per CPI, and whether the first layer learns Fourier-like weights | Reported |
| C4 | False-alarm robustness; freeze; holdout | GC3, then H_LD |

## 13. Kept from revision 1

### 13.1 Detection evidence

- Reject illegal profiles, detections from unobservable map regions, and
  profiles over the latency or memory limit.
- Declare the false-alarm budget and its unit before testing, and never
  compare profiles under different budgets.
- Within the budget, maximize detection over the declared target classes,
  SNRs, velocities and clutter conditions. Report the weakest important
  stratum as well as aggregates.
- Report detection delay, localization error, duplicate or merged
  detections and compute as separate outcomes, not as substitutes for
  detectability and false alarms.
- Count detections and false alarms against independent truth, with trial
  counts, event counts and intervals. State the matching rule, including
  edge cells, guard regions and multiple detections.
- Detection count, map smoothness, exceedance rate and estimated clutter
  power are diagnostics. None of them proves Pd or Pfa, and none is used
  silently as a label.

### 13.2 Inputs and leakage

- Model inputs come only from the reference observation and the fixed
  operating mode.
- Simulator truth, exact clutter parameters, seeds and scenario IDs create
  labels and evaluate results. They are never inputs.
- Save the seeds, family IDs, waveform and receiver settings, catalog
  version, false-alarm policy, truth and matching rules, feature version and
  split assignment.

### 13.3 Operational boundary

The first release is an offline simulator study. During normal operation, no
exploratory profile change runs on the only live detection path. A future
field deployment could collect shadow evaluations on parallel processing or
buffered raw data. A profile is promoted only after independent checks and
explicit system-level approval. This proposal authorizes no transmit-power,
PRF, waveform or safety-critical receiver control.

## 14. What this repository has today

- [`rdmap`](../../src/radar_sim/rdmap.py): pulse-Doppler returns with
  integer-sample delays; Gaussian clutter centered on zero Doppler and
  independent between range cells; pulse cancellers; blind speeds; the NLMS
  predictor, which cancels stationary targets too (notebook 3).
- [`cfar`](../../src/radar_sim/cfar.py): 1-D CA, GO, SO and OS; 2-D CA only;
  Swerling 0 and 1 detection probabilities; `required_snr_db`.
- [`array`](../../src/radar_sim/array.py): Bartlett, MVDR and MUSIC spectra,
  forward-backward averaging, spatial smoothing, the stochastic Cramér-Rao
  bound and `music_doa_single` (a global search with refinement).
  [`planar`](../../src/radar_sim/planar.py) adds 2-D MUSIC.
- [`migration`](../../src/radar_sim/migration.py): fractional delays, usable
  for straddle.
- [`adaptive_bf`](../../src/radar_sim/adaptive_bf.py) and
  [`stap`](../../src/radar_sim/stap.py): conventional adaptive methods. They
  stay DSP baselines and are not part of the selector.
- [`tests/test_cfar.py`](../../tests/test_cfar.py): Monte Carlo false-alarm
  checks on exponential noise, which say nothing about real clutter.
- Notebooks [3](../../notebooks/03_pulse_doppler_and_clutter.ipynb),
  [4](../../notebooks/04_cfar_detection.ipynb),
  [5](../../notebooks/05_array_processing_and_doa.ipynb) and
  [6](../../notebooks/06_adaptive_beamforming_and_stap.ipynb): the
  conventional context. Notebook 5 validates MUSIC against the bound.

**Not present:**

- for profile selection and Track C: K-distributed, moving or edged clutter
  in the map simulator; VI-CFAR; 2-D GO, SO and OS; target injection; a
  truth-based profile evaluator;
- for Track D: a maximum-likelihood DOA estimator, root-MUSIC or ESPRIT, an
  array-error model and MDL/AIC source counting;
- for all tracks: dataset tools, any learned model, a hardware interface and
  measured data.

The [`synthetic`](../../src/radar_sim/synthetic.py) image generator paints
blobs into images and is not radar physics. Its results, and those of
[notebook 9](../../notebooks/09_ml_on_synthetic_radar_images.ipynb), are never
presented as detection performance.

## 15. Deferred

- Bayesian or contextual optimization, conformal racing, reinforcement
  learning, transformers.
- Detectors larger than Track C's L3, and raw-sample networks beyond its
  input comparison.
- Learned canceller coefficients.
- Waveform, PRF, CPI, gain or ADC control.
- STAP training-set selection, a later use of the same pattern (notebook 6
  has the model).
- Planar (2-D) and wideband DOA beyond Track D's linear array.
- Multi-scan clutter maps and tracking-level metrics.
- int8 or FPGA work.
- Monitoring a promoted profile's false-alarm rate over time. This is the
  predictive-maintenance problem (warning lead time at a false-alarm
  budget), and it would use that repository's file-based exchange.

## 16. Decisions for the author

1. **Track D planning values (§11.2):** accept the 8-element array, the
   priors and the array-error ranges for stage D1?
2. **Profile-selection catalog and modes:** accept §4.1–4.2 as the planning
   values for Stage 0?
3. **License:** `LICENSE.md` is an Educational Use License, serdes-simulator
   uses MIT, and [`PROVENANCE.md`](../PROVENANCE.md) item 1 flags a mismatch
   in this repository. The predictive-maintenance proposal recommends MIT
   for itself and serdes-simulator.
4. **Cross-links:** add a "Related projects" section to the READMEs of the
   three repositories?

## 17. Recommended public framing

> An experimental study of where machine learning helps classical radar
> processing. A learned DOA estimator is tested against MUSIC, maximum
> likelihood and the Cramér-Rao bound. An analytic model computed from a
> short observation picks a legal clutter-processing and CFAR profile, and a
> small learned residual corrects it only where a pre-registered gate shows
> headroom. A learned detector is tested against CFAR at a verified
> false-alarm rate. Every result is scored against independent truth, with
> conventional fallback, and applies only to the documented simulator
> scenes.

The claims to test are narrow. In profile selection: analytic selection plus
a learned residual reaches a verified profile in fewer CPIs than
conventional search, at the same false-alarm budget. In Tracks C and D: a
learned component beats the best classical method where a gate shows room,
with the same inputs. Wherever it doesn't, the finding is that the classical
method is enough.

# Track D, stage D1: implementation audit

Dec 31, 2026 · simulator only.

**Scope:** the code that stage D1 adds or changes on branch
`track-d-d1-classical` (plan §4):

- the new modules [`array_model.py`](../src/radar_sim/array_model.py),
  [`doa.py`](../src/radar_sim/doa.py) and
  [`calibration.py`](../src/radar_sim/calibration.py);
- the `model` argument of five functions in
  [`array.py`](../src/radar_sim/array.py);
- the probe [`scripts/d1_identifiability.py`](../scripts/d1_identifiability.py).

**Method:**

- I read every new and changed function line by line against its
  reference: the derivation in the plan (§4.2 to §4.7), Stoica and Nehorai
  (1989) for the stochastic bound, the Slepian-Bangs formula for the
  calibration-limited bound, and first-order eigenvector perturbation for
  the noise weight.
- I checked the data that D1 generates against independent expectations
  (plan §4.8). These checks are permanent tests, listed below.
- The author ran the D1 tests, the full suite, the mutation check and the
  probe on another machine (Linux, Python 3.13) on 2026-12-31, and compared
  the calibration-limited bound with a separately written version.

## Verdict

D1 computes what plan §4 states, and its data generators produce the
statistics they state.

- **Results of 2026-12-31:** D1 tests 54 of 54, full suite 161 of 161,
  planted bugs 71 of 71 caught. The separately written bound agrees to
  3e-5. The probe's condition numbers agree with the plan's planning probe
  ([`VALIDATION.md`](VALIDATION.md) §5a).
- **Two defects were found and fixed before the first test run** (A1, A2).
  A1 would have biased the gate's reference.
- **Two points stayed open**, both minor (A3, A4). Neither changes a result.
  A3 was resolved on 2027-01-01 by the fix of audit B5; A4 is still open.

## Verified correct

### Generated data

| Generator | Location | Reference | Result | Test |
|---|---|---|---|---|
| Snapshots through a model | [array.py:396-446](../src/radar_sim/array.py#L396-L446) | A P Aᴴ + σ²I with the model's steering vectors | Sample covariance of 40 000 snapshots within 2 % | `test_snapshots_of_a_model_have_the_model_covariance` |
| Ideal model, or every error off, or scale 0 | array.py, five functions | today's functions | Bit-identical (`np.array_equal`) | `test_an_ideal_model_gives_bit_identical_results` |
| Error draws | [array_model.py:319-359](../src/radar_sim/array_model.py#L319-L359) | plan §4.5 | Ranges at scale 2 within twice the scale-1 limits; variances w²/3 and E\|c\|² = A²/3 within 4 %; switching one type changes no other draw | `test_error_draws_have_the_ranges_and_variances_of_section_4_5`, `test_switching_one_error_type_changes_no_other_draw` |
| Scale-1 prior | [array_model.py:362-404](../src/radar_sim/array_model.py#L362-L404) | covariance of 20 000 drawn arrays, relative to element 0 | Every entry within 5 % of the block scale | `test_scale1_prior_covariance_matches_the_covariance_of_relative_errors` |
| Calibration captures | [calibration.py:75-100](../src/radar_sim/calibration.py#L75-L100) | the calibration rule (plan §2.3) | Angles −40°, 0°, +40°; signal eigenvalue p‖a‖² with p = 100 σ² and noise power 1, each within 3 %; principal eigenvector on the true steering direction | `test_calibration_captures_have_the_stated_angles_and_snr` |

### Formulas

| Area | Location | Check | Result |
|---|---|---|---|
| Steering vector a = G C a₀(θ; x + δ) | [array_model.py:148-164](../src/radar_sim/array_model.py#L148-L164) | an element-by-element formula | Equal to 1e-13; C symmetric and tridiagonal |
| Derivatives ∂a/∂θ and ∂a/∂η | [array_model.py:166-219](../src/radar_sim/array_model.py#L166-L219) | central differences | Equal to 1e-7 for all 35 parameters and seven angles |
| Reference element | [array_model.py:262-289](../src/radar_sim/array_model.py#L262-L289) | a = g₀ e^{j2πδ₀ sin θ} a_ref, by derivation | One scalar per angle, to 1e-12 |
| Two-source stochastic bound with a model | [array.py:449-508](../src/radar_sim/array.py#L449-L508) | the full Slepian-Bangs Fisher matrix | Equal to 1e-8, ideal and with errors (now a permanent test) |
| MUSIC with a model | [array.py:322-348](../src/radar_sim/array.py#L322-L348) | noise-free data; a common gain | True model exact within one fine step; ideal model biased by more than 0.1°; a common gain changes nothing |
| Pair criterion tr(G⁻¹Q) | [doa.py:213-239](../src/radar_sim/doa.py#L213-L239) | the 2 × 2 inverse written out; brute force by Gram-Schmidt | (g_jj q_ii + g_ii q_jj − 2 Re(g_ij q_ji)) / det, as coded; ML at least the brute-force optimum |
| Add-one update | [doa.py:174-210](../src/radar_sim/doa.py#L174-L210) | P_[B a] = P_B + P⊥aaᴴP⊥ / aᴴP⊥a; brute force over triples | As coded; three-source ML at least the brute-force optimum |
| Grid ends and field of view (audit B4, B5) | [doa.py:48-115](../src/radar_sim/doa.py#L48-L115), [doa.py:279-281](../src/radar_sim/doa.py#L279-L281) | known geometry | End peaks found, coinciding ends counted once, windows continue across them, nothing leaves [−90°, 90°] |
| Residual Jacobian | [calibration.py:167-203](../src/radar_sim/calibration.py#L167-L203) | central differences | Equal to 1e-7 |
| Noise weight | [calibration.py:152-164](../src/radar_sim/calibration.py#L152-L164) | Monte Carlo over 2000 captures | E‖v̂ − v‖² within 4 % of 7 s² |
| Prior rows and solver | [calibration.py:222-264](../src/radar_sim/calibration.py#L222-L264) | the linear-Gaussian closed form | Equal to 1e-8 |
| Null directions | [calibration.py:308-341](../src/radar_sim/calibration.py#L308-L341) | the first-order analysis; the SVD | At zero coupling without position errors the stated direction maps below 1e-8 and is listed; with position errors exactly one singular value is below 1e-8 and the listed direction is null |
| Calibration-limited bound | [calibration.py:459-599](../src/radar_sim/calibration.py#L459-L599) | Fisher terms from numerical derivatives; `stochastic_crb` with perfect calibration; a separately written version | Equal to 1e-5; within 0.1 % of the known-array bound at 10¹⁰ calibration snapshots; never below it; 3e-5 against that version |

## Findings

| ID | Severity | Location | Effect | Fix |
|---|---|---|---|---|
| A1 | High, fixed | [calibration.py:528-531](../src/radar_sim/calibration.py#L528-L531), [calibration.py:569-579](../src/radar_sim/calibration.py#L569-L579) | The calibration-limited bound is computed on the reference model (zero errors on element 0) but used the true array's source powers. The reference steering vectors are the true ones divided by g₀ e^{j2πδ₀ sin θ}, so the SNR seen by the bound was off by \|g₀\|², up to ±1 dB at scale 1, and the bound by up to about 26 %. The gate's RMSE test reads this bound | The powers are converted: the trial's source covariance becomes S⁻¹PS⁻ᴴ and each capture's power p_c / \|s_c\|², so every covariance is the true array's. Test: the bound tends to `stochastic_crb` for the true array, with element-0 errors present. Planted bug: the conversion removed |
| A2 | Low, fixed | [doa.py:279-281](../src/radar_sim/doa.py#L279-L281) | When −90° and +90° are one direction, `ml_doa`'s coarse grid still held both, with criterion values equal up to rounding. Which end won was decided by rounding, so the B4 test could have passed by luck. The estimates were the same direction either way | The two ends are one grid point (−90°), as in `grid_peaks`. Test: sources at ±89.7° are refined across the ends. Planted bug: the refinement does not wrap |
| A3 | Info, resolved 2027-01-01 | [array.py:539-541](../src/radar_sim/array.py#L539-L541) | With any model, including an ideal one, `music_doa_single` clips its fine grid to [−90°, 90°] (B5). With an explicit ideal model it can therefore differ from `model=None` near ±90°, but only where `model=None` would return an angle outside the field of view. Plan §4.4 says a model without errors gives today's output exactly; that holds for `model=None`, as the author decided on 2026-12-31 | None now. The later PR for B2 to B6 makes the default behave the same way. Done 2027-01-01: the fine grid is clipped with or without a model, so an ideal model gives exactly the result of `model=None` (`test_b5_single_source_music_stays_in_the_field_of_view`) |
| A4 | Low, open | [array.py:260-276](../src/radar_sim/array.py#L260-L276) | With a model that has errors, `simulate_snapshots`, `music_spectrum` and `stochastic_crb` use the model's spacing and ignore their `spacing_wavelengths` argument without checking it. An ideal model is checked. D2 always passes the model's own spacing | Check the spacing for every model, in the later PR for B2 to B6. Still open: that PR (2027-01-01) fixed B2 to B6 and C1 only |

Notes, not defects:

- `spectrum_doa` returns fewer angles than sources when the spectrum has
  fewer peaks. D2 counts that as "too few peaks", an outlier (plan §5.7).
- The plain fit can stop without converging; the author saw it in about
  1 of 250 trials. `CalibrationFit.success` records it, and D2 records it
  for every trial.
- The noise weight uses the sample noise power, the mean of the seven
  smallest eigenvalues, which is slightly biased low for 100 snapshots. The
  first-order formula with it is within 4 % in the Monte Carlo test.

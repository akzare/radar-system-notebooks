# radar_sim v0.3.0: implementation audit

Dec 30, 2026 · simulator only.

**Scope:** all 14 modules of `src/radar_sim/` at `main` `d33083e`. The comment
pass on this branch changes no code: with docstrings removed, the syntax tree
and every code line of each module equal `main`.

**Method:**

- I read every function line by line while adding the comments, and checked
  the formulas against their references: Stoica and Nehorai (1989) for the
  bound, Chan and Ho (1994) for TDoA, Haykin for LMS and RLS, Ward (1994) for
  STAP, and Reed, Mallett and Brennan for the training loss.
- I checked every data generator numerically against an independent
  reference, using the package's own functions. The probes are scratch
  scripts, are not committed, and take about 40 s in total.
- No long Monte Carlo run was needed for any finding.

Locations below refer to the commented files on this branch.

## Verdict

The package computes what its docstrings and `docs/VALIDATION.md` say, and its
data generators produce the statistics they state (table below).

- **No finding changes a recorded result or a notebook conclusion.**
- **One modeling limitation (B1) must be dealt with before any study limited by
  clutter.** The clutter is circulant in slow time, so it shows no Doppler
  leakage.
- **Three edge cases (B2 to B4) should raise clear errors.** B4 and B5 also
  concern the angle search that Track D's PR 1 builds next to `array.py`.
- **Four docstrings were wrong (B7).** This branch corrects them.
- **Status, 2027-01-01:** B2 to B6 are fixed, each with a test against an
  independent reference and a planted bug (the status line of each
  finding). B1 stays open.

## Verified correct

### Data generators

All of these are numeric probes against an independent reference.

| Generator | Location | Reference | Result |
|---|---|---|---|
| ULA snapshots | [array.py:319-359](../src/radar_sim/array.py#L319-L359) | A P Aᴴ + σ²I | Sample covariance of 200 000 snapshots within 0.18 % (sampling error about 0.45 %); coherent mode within 0.15 % of A √p√pᵀ Aᴴ + σ²I |
| Planar snapshots | [planar.py:197-228](../src/radar_sim/planar.py#L197-L228) | A P Aᴴ + σ²I | within 0.39 % |
| Adaptive reference scenario | [adaptive_bf.py:275-313](../src/radar_sim/adaptive_bf.py#L275-L313) | E[x d*] = a(θ₀) p₀ | within 0.28 %; E\|d\|² = 1.995 (2) |
| STAP training data | [stap.py:137-156](../src/radar_sim/stap.py#L137-L156) | the clutter covariance R | within 0.65 % |
| Pulse-Doppler echoes | [rdmap.py:62-114](../src/radar_sim/rdmap.py#L62-L114) | fd = 2 v fc / c; phase −4πR/λ | Pulse-to-pulse phase step within 2.6e-14 rad; range phase exact; noise power 0.984 (0.980); map peak in the target's range cell and nearest velocity bin |
| Moving-target echoes | [migration.py:80-126](../src/radar_sim/migration.py#L80-L126) | `rdmap.simulate_pulse_doppler`, a second implementation | Equal to 1.5e-14 for a stationary target on a whole-sample delay; the difference grows with the walk (1.1e-3 at 0.002 cells, 1.1e-2 at 0.02 cells) |
| Clutter power | [rdmap.py:205-238](../src/radar_sim/rdmap.py#L205-L238) | the requested power | exact (3.000000); for its spectrum, see B1 |
| Vital signs | [vitals.py:45-84](../src/radar_sim/vitals.py#L45-L84) | the true displacement | Noise-free demodulation within 1.1e-16 m; noise standard deviation 0.199 and 0.200 per part (0.2) |
| IQ imbalance | [iq.py:17-35](../src/radar_sim/iq.py#L17-L35) | α x + β x* | within 4.5e-16 |

### Bound and formulas

| Area | Location | Check | Result |
|---|---|---|---|
| Stochastic bound, two sources | [array.py:362-409](../src/radar_sim/array.py#L362-L409) | Slepian-Bangs Fisher matrix from numerical derivatives of R, with a full Hermitian P and σ² as nuisance parameters | Equal within 1.2e-10. This is independent of the single-source closed form that the tests use. It also tests the method that the plan's calibration-limited bound will use (§4.7 of the Track D plan) |
| Formulas, by reading | every module | the references above | Correct: radar equation and thermal noise; CA, OS, GO and SO factors; Pd formulas; matched filter, Doppler phase and axes; canceller gain; NLMS; MUSIC, MVDR, forward-backward averaging and smoothing; LMS, NLMS, Frost and RLS updates; misadjustment μ tr(R)/2 and mode time constants 1/(μλ); Ward's clutter covariance and the RMB loss; both Chan-Ho steps; Gauss-Newton with Levenberg-Marquardt; the TDoA bound; IQ α, β, the κ estimate and compensation; the vital-sign phase 4πx/λ and the parabolic vertex; the keystone scale fc/(fc + f) and its Doppler restore; the motion-search steps |

## Findings

**B1: Clutter is circulant in slow time.** Severity: medium for studies
limited by clutter, none for Track D.

- **Location:** [rdmap.py:226-237](../src/radar_sim/rdmap.py#L226-L237).
- **Finding:** `gaussian_clutter` colors white noise by multiplying its
  M-point FFT over the pulses by the square root of a Gaussian spectrum. The
  result is circularly stationary:
  - every bin of an M-point Doppler FFT is independent, so clutter never leaks
    outside its spectrum, whatever the window;
  - the last pulse is correlated with the first as if they were neighbours;
  - the spectrum is not wrapped around the PRF.
- **Probe 1:** 64 pulses, a velocity spread of 0.15 m/s at 10 GHz, PRF 1 kHz.
  The linear reference is a 64-pulse window cut from a 1024-pulse realization,
  which approximates a linear stationary process.

  | Quantity | Circulant (as is) | Linear reference |
  |---|---|---|
  | Clutter in bins beyond 10 σ_f, rectangular window (dB of the peak) | −274 | −32 |
  | The same, Hann window (dB of the peak) | −211 | −72 |
  | Correlation of pulse 63 with pulse 0 | 0.994 | 0.019 (model: 0.000) |

  At σ_f = PRF/4, the band-edge to centre ratio of the spectrum is 0.135. The
  aliased Gaussian gives 0.270.
- **Probe 2, notebook 3's own scenario:** 128 pulses, 40 dB clutter-to-noise,
  0.5 m/s, Hann window.
  - The clutter ridge is above the noise in 7 Doppler bins here, against 13
    for the linear process. The notebook's map therefore shows the ridge about
    half as wide as it should be.
  - At the targets' velocities the linear clutter is −10.7 dB (10.5 m/s),
    −38.8 dB (−30 m/s) and −52.9 dB (+50 m/s) relative to the noise.
  - So the notebook's conclusions stand.
- **Effect:** results in the Doppler domain with clutter are optimistic about
  window leakage. Pulse cancellers work in slow time and see the wrap only
  through the lag correlation r[k−M], which is negligible in notebook 3.
- **Fix:**
  - Document it. Done on this branch, in `docs/MODEL_AND_LIMITS.md`.
  - Add an option that draws a longer sequence and keeps a window, with the
    spectrum wrapped over several PRFs. It defaults to off, and off reproduces
    today's output bit for bit.
  - Test the leakage against the linear reference.
  - Do this before any study limited by clutter, for example Track C.

**B2: The GO/SO factor search fails for very small windows.**
Severity: low.

- **Location:** [cfar.py:114](../src/radar_sim/cfar.py#L114).
- **Finding:** the root search is bracketed to 1e-3 ≤ α ≤ 1e3. At
  Pfa = 1e-6 the needed α exceeds 1e3 in these cases:

  | Variant | Fails at n_half | Needed α at n_half = 1 (closed form) |
  |---|---|---|
  | SO | 1 and 2 | 2/(2+α) = Pfa gives about 2e6 |
  | GO | 1 | 2/((1+α)(2+α)) = Pfa gives 1413 |

  In those cases SciPy's bare "f(a) and f(b) must have different signs"
  reaches the user.
- **Effect:** none on the repository. Every use has 12 cells per side, at
  Pfa from 1e-4 to 1e-2 (notebook 4, tests). At 1e-6, n_half = 3 or more
  works.
- **Fix:** widen the bracket until the sign changes, or raise a clear
  `ValueError` that names the window and Pfa. Test against the n_half = 1
  closed forms.
- **Status:** fixed 2027-01-01. The search starts in the old bracket, so
  every factor the repository uses is bit-identical. When the factor lies
  above 1e3, the search continues upward to 1e15, with the integral taken
  over t = α m, where the integrand is smooth. A factor outside 1e-3 to
  1e15, n_half < 1 or a Pfa outside (0, 1) raises a clear `ValueError`.
  The fix's probe found one more case: SO with one cell per side already
  needs more than 1e3 below Pfa ≈ 2e-3. Test
  `test_go_so_factors_match_the_closed_form_also_for_very_small_windows`,
  against Gandhi and Kassam's closed form; planted bug: the large-factor
  integral without its 1/α.

**B3: `find_peaks_2d` repeats (0, 0) when the map is exhausted.**
Severity: low.

- **Location:** [rdmap.py:193-198](../src/radar_sim/rdmap.py#L193-L198).
- **Finding:** once every cell is blanked, `argmax` of an all-minus-infinity
  map returns index 0. A 3 × 3 map with `exclude=(2, 2)` and `n_peaks=3`
  returns `[(2, 2), (0, 0), (0, 0)]`.
- **Effect:** spurious peaks at the map corner with no warning. Callers in the
  repository ask for fewer peaks than the map holds.
- **Fix:** stop, or raise, when the remaining maximum is minus infinity, and
  document the behavior.
- **Status:** fixed 2027-01-01: the search stops, so fewer peaks are
  returned. Test `test_find_peaks_2d_stops_when_the_blanking_has_covered_the_map`
  (the 3 × 3 case above gives `[(2, 2)]`); planted bug: the stop removed.

**B4: Peaks on the ends of the angle grid are not found.** Severity: low;
relevant to Track D.

- **Location:** [array.py:311-316](../src/radar_sim/array.py#L311-L316).
- **Finding:** `pick_peaks` uses `scipy.signal.find_peaks`, which needs a
  neighbour on each side. For a source at +90° with half-wavelength spacing,
  both true peaks sit on the grid ends (±90° give the same steering vector).
  Bartlett and MUSIC then both return a sidelobe at −39.8°.
- **Effect:** a gross error for sources at endfire. There are none in the
  repository's scenarios.
- **Fix:** count the endpoints as candidates. For spacing λ/2, treat the grid
  as periodic in sin θ. Track D's full −90° to +90° search must handle this
  case; its estimator is new code in PR 1.
- **Status:** fixed 2027-01-01. `pick_peaks` counts an end when it is above
  its one neighbour. The new keyword `wrap` joins the two ends when they
  are one direction, as −90° and +90° are at half-wavelength spacing on an
  ideal array: they are one point, reported at −90°. Interior maxima are
  those of `find_peaks`, as before. Without `wrap` such a grid shows an
  endfire source at both ends, so the README example, notebook 5 and the
  tests pass `wrap=True`; their results are unchanged. Test
  `test_b4_pick_peaks_counts_the_grid_ends`; planted bug: the ends not
  counted.

**B5: The fine MUSIC search can leave the field of view.** Severity: low;
relevant to Track D.

- **Location:** [array.py:435](../src/radar_sim/array.py#L435).
- **Finding:** the fine grid spans the coarse peak ± 0.5° without clipping. A
  source at −89.8° is reported at −90.2°. It has the same sine, so it is the
  same steering vector, but it is 0.4° away in degrees. Sources at 89.9° and
  89.7° came out exact.
- **Effect:** an angle error of up to twice the distance to ±90°, only within
  0.5° of endfire.
- **Fix:** clip the fine grid to [−90°, 90°]. Track D's error statistic should
  compare angles where they are equivalent.
- **Status:** fixed 2027-01-01: the fine grid stays inside [−90°, 90°]
  with or without a model, so results change only within 0.5° of endfire
  (a noise-free source at −89.8° is now reported at −89.8°). An ideal
  model now gives exactly the result of `model=None` (D1 audit A3). Test
  `test_b5_single_source_music_stays_in_the_field_of_view`; planted bug:
  the grid clipped only with a model.

**B6: Two small robustness gaps.** Severity: low.

- **`peak_sidelobe_db`**
  ([waveforms.py:178-181](../src/radar_sim/waveforms.py#L178-L181)): when the
  main-lobe mask covers every sample, NumPy's "zero-size array to reduction
  operation maximum" reaches the user. Fix: raise a clear `ValueError`.
  Fixed 2027-01-01. Test
  `test_peak_sidelobe_db_needs_a_sample_outside_the_main_lobe`; planted
  bug: the check removed.
- **The synthetic images**
  ([synthetic.py:64](../src/radar_sim/synthetic.py#L64),
  [synthetic.py:84](../src/radar_sim/synthetic.py#L84),
  [synthetic.py:192](../src/radar_sim/synthetic.py#L192)): the streak and
  speckle smoothing use `np.roll`, so they wrap around the image edges, as
  does the random shift in `generate_dataset`. This is not physics in any
  case (see `docs/MODEL_AND_LIMITS.md`), so the docstrings now say so; no fix
  is needed.

**B7: Four docstrings did not match the code.** Severity: documentation.
Fixed on this branch.

| Function | The docstring said | The code does |
|---|---|---|
| `synthetic.simple_features` | total energy, peak value, fraction above half the peak | sum of raw pixels, variance of the min-max-normalized image, fraction of normalized pixels above 0.5 |
| `planar.array_gain_db` | "evaluated for the weights as given" | uses \|w\|, the phase-aligned taper |
| `adaptive_bf.rls_beamformer` | "plus a decaying regularizer delta^-1 ... initialization" (incomplete) | the cost includes forgetting^n δ‖w‖² from P = I/δ |
| `vitals.estimate_rate_hz` | Welch with "one segment length of the record" | segments of min(1024, n) samples, no interpolation |

## Not checked

- The notebooks' prose against their outputs. The notebooks were executed by
  the test suite (118 tests passed), but their text was not re-read in this
  audit.
- Numerical behavior far outside the tested parameter ranges, except where a
  finding says so.

## Follow-up

The fixes for B1 to B6 change code, so they belong in a separate pull request,
each with a test and a planted bug in `scripts/mutation_check.py`. B2 to B6
were fixed this way on 2027-01-01, together with C1 of the D2 audit; B1
stays open. Three of
the probes behind the tables above are good candidates for permanent tests:

- the two-source Slepian-Bangs check of `stochastic_crb`;
- the linear-reference leakage check of the clutter;
- the agreement of the two echo simulators.

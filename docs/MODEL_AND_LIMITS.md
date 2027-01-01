# Model and limits

## What each module assumes

| Module | Model | Not modeled |
|---|---|---|
| `radar_eq` | free-space, single point target, thermal noise k T B F | atmospheric loss, multipath, scan loss, RCS fluctuation (except in `cfar`'s Pd formulas) |
| `waveforms` | ideal complex-baseband LFM, sampled at fs >= B | hardware non-idealities, amplifier nonlinearity, Doppler-induced range-Doppler coupling of the chirp |
| `rdmap` | integer-sample delays; Doppler phase from the carrier; no range migration during the CPI (checked by `range_migration_cells`); Gaussian clutter independent between range cells, colored by an FFT over the CPI, so it is circular in slow time: no Doppler leakage outside its spectrum, the last pulse correlated with the first, and a spectrum not wrapped around the PRF ([audit](RADAR_SIM_AUDIT.md) B1) | range-cell migration compensation, antenna pattern, platform motion, real (heavy-tailed) clutter, Doppler leakage of clutter |
| `cfar` | exponential (complex Gaussian noise power) statistics; one-dimensional windows or a 2-D box | heavy-tailed clutter (Weibull, K-distributed), target extent across cells, CFAR loss from non-Gaussian noise |
| `array` | narrowband far-field plane waves, ULA, white noise; perfect calibration unless an `ArrayModel` is given | near-field, wideband signals, unknown number of sources |
| `array_model` (Track D) | a(θ) = G C a₀(θ; x + δ): complex gain per element, position error along the array axis only, reciprocal coupling between neighbors only (C symmetric and tridiagonal), all independent of angle and frequency; uniform error draws (plan section 4.5); the scale-1 prior is the Gaussian with the draws' covariance | element patterns, errors across the axis, coupling beyond neighbors or non-reciprocal, angle-dependent errors, drift over time |
| `doa` (Track D) | known number of sources (1 to 3 for maximum likelihood); deterministic maximum likelihood tr(P_A R̂); a coarse global grid, then local refinement; −90° and +90° are one direction only when the model's steering vectors there are equal | model-order selection, sources outside the field of view, stochastic maximum likelihood |
| `calibration` (Track D) | three single-source captures at known angles (−40°, 0°, +40°, 20 dB, 100 snapshots); 35 parameters relative to element 0; the noise weight is a first-order (large-sample) result; the calibration-limited bound is a hybrid bound with a Gaussian prior evaluated at the true errors, so it is a reference level, not a strict lower bound; both fits use SciPy's trust-region reflective solver (`trf`, at most 2,000 evaluations), and where the plain fit is singular its result along the null direction is whatever that solver reaches | calibration sources off their nominal angle, multipath during calibration, errors that change between calibration and use |
| `doa_diagnostic` (Track D, D2) | the frozen scene of plan §5.10: 8 elements at half-wavelength spacing, known source count, uncorrelated equal-power complex Gaussian sources, white noise of power 1, a center uniform within ±w with two sources symmetric about it; new array errors and calibration captures in every trial, fitted once per condition and shared by its cells; a calibration fit that did not converge is used as it is; calibrated MUSIC without forward-backward averaging | coherent or unequal-power sources, an unknown source count, calibration that drifts between capture and use |
| `doa_metrics`, `doa_analysis` (Track D, D2) | outliers above 6.4° (half the broadside beamwidth); Wilson intervals; a paired percentile bootstrap over trials; the gate read cell by cell on six cells without a multiplicity correction (plan §6) | other outlier limits, interval methods or multiplicity corrections |
| `planar` | isotropic elements on a calibrated rectangular lattice, narrowband far-field plane waves, separable tapers | element patterns, mutual coupling, ground planes, non-rectangular or sparse lattices |
| `adaptive_bf` | stationary narrowband data, known reference waveform (LMS, RLS) or known steering vector (Frost); complex Gaussian waveforms in the comparisons | steering errors and calibration errors (constrained beamformers then cancel the signal), non-stationary scenarios, numerical safeguards for very long RLS runs |
| `migration` | point targets with constant radial velocity and acceleration, one dominant target per range window, fractional delays by ideal frequency-domain shifts, white noise | chirp range-Doppler coupling, antenna pattern change over the CPI, cross-range migration, several targets with different motion in one window, the keystone's local-interpolation errors for non-demodulated or very high Doppler signals |
| `stap` | Ward's side-looking model: ridge clutter, no internal clutter motion, no range ambiguity | heterogeneous training data, array errors, bistatic geometry |
| `tdoa` | 2-D/3-D line-of-sight, synchronized receivers with known positions, Gaussian timing noise | multipath, non-line-of-sight bias, clock drift, moving emitters |
| `iq` | gain error on I and a phase leak of I into Q, frequency-independent | frequency-dependent imbalance, DC offset, nonlinearity |
| `vitals` | one range bin, one target, white noise | body motion, clutter, range-bin selection, phase noise; this is **not** a medical method |
| `synthetic` | blobs and streaks painted in the image domain | any radar physics: do not read classification accuracy on it as radar performance |

## Where results can mislead

1. **Detection numbers are statistical.** Check the number of trials behind a Pfa or Pd (notebook 4 prints expected counts and their spread).
2. **CFAR variants trade failure modes.** There is no best variant; each fails in a different environment (notebook 4).
3. **Subspace methods have thresholds.** MUSIC tracks the bound until a threshold SNR and then fails abruptly; coherent arrivals need smoothing (notebook 5).
4. **Adaptive methods cost training data.** SMI loses a known amount with K snapshots; heterogeneous clutter breaks the assumption that training data matches the cell under test (notebook 6).
5. **LMS speed depends on the eigenvalue spread.** A strong interferer makes the signal and noise modes learn orders of magnitude slower (notebook 11).
6. **Closed forms need redundancy.** Chan's TDoA solution is degenerate or noise-sensitive with the minimum number of receivers (notebook 7).
7. **Synthetic data proves little.** Accuracy on blob-painted images says almost nothing about real radar returns (notebook 9).
8. **Simulated clutter does not leak in Doppler.** Because it is circular over the CPI, Doppler windows look better than they are against it. In notebook 3 the clutter ridge above the noise is 7 Doppler bins wide, against 13 for a linear process ([audit](RADAR_SIM_AUDIT.md) B1).

9. **Calibration can be blind to some errors.** With no coupling, the three captures cannot separate position errors from coupling: the plain fit is singular along one direction and may drift along it (plan section 4.6). Its conditioning report lists that direction; the regularized fit is held by its prior.
10. **The calibration-limited bound is approximate.** The true errors are uniform, the prior Gaussian; read the bound as a reference level.
11. **The D2 cells share their scenes.** Common random numbers give trial t the same draws in every cell of a study, so neighbouring SNRs and scales are not independent samples: the threshold curves are smoother than independent cells would make them. Each cell's own interval is valid; a difference between two cells has a smaller spread than independent cells would give.
12. **Byte-identical repeats hold within one environment.** Another operating system, Python, NumPy, SciPy or BLAS can change the last digits; the checkpoint therefore refuses to resume a run in another environment.
13. **Repeatable only with a repeatable solver.** Within one environment, SciPy's `lm` solver did not repeat the nearly singular plain fit bit for bit (`docs/VALIDATION.md` §5b); `trf` did in every test. A run still checks it: every fit task fits its first trial twice ("Fits repeatable"), which samples 1 trial in 50, so a rare difference in another trial would not be seen by that check.
14. **The local refinements are simple.** The spectrum search refines each coarse peak once, by the largest value in a ±0.5° window. When the window reaches the slope of a stronger neighbouring peak, it returns the window's edge. This happened in 1 of 260 Bartlett estimates of the D2 quick run. The maximum-likelihood search refines one angle at a time and can stop on a ridge of its criterion. This happened only with the nearly singular plain fit, in outlier trials. Neither was seen for the gate's method 5b or the oracle ([D2 audit](TRACK_D_D2_AUDIT.md) C1, C2).

## Not modeled (roadmap)

Cross-range (azimuth) migration, SAR-style focusing, wideband/true-time-delay beamforming, bistatic and MIMO geometry, tracking, radar-communication coexistence, and the radar-chip and FPGA comparisons of the original notebooks (hardware claims were not verified).

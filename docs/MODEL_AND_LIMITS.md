# Model and limits

## What each module assumes

| Module | Model | Not modeled |
|---|---|---|
| `radar_eq` | free-space, single point target, thermal noise k T B F | atmospheric loss, multipath, scan loss, RCS fluctuation (except in `cfar`'s Pd formulas) |
| `waveforms` | ideal complex-baseband LFM, sampled at fs >= B | hardware non-idealities, amplifier nonlinearity, Doppler-induced range-Doppler coupling of the chirp |
| `rdmap` | integer-sample delays; Doppler phase from the carrier; no range migration during the CPI (checked by `range_migration_cells`); Gaussian clutter independent between range cells, colored by an FFT over the CPI, so it is circular in slow time: no Doppler leakage outside its spectrum, the last pulse correlated with the first, and a spectrum not wrapped around the PRF ([audit](RADAR_SIM_AUDIT.md) B1) | range-cell migration compensation, antenna pattern, platform motion, real (heavy-tailed) clutter, Doppler leakage of clutter |
| `cfar` | exponential (complex Gaussian noise power) statistics; one-dimensional windows or a 2-D box | heavy-tailed clutter (Weibull, K-distributed), target extent across cells, CFAR loss from non-Gaussian noise |
| `array` | narrowband far-field plane waves, ULA, white noise, perfect calibration | element errors, mutual coupling, near-field, wideband signals, unknown number of sources |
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

## Not modeled (roadmap)

Cross-range (azimuth) migration, SAR-style focusing, wideband/true-time-delay beamforming, bistatic and MIMO geometry, tracking, radar-communication coexistence, and the radar-chip and FPGA comparisons of the original notebooks (hardware claims were not verified).

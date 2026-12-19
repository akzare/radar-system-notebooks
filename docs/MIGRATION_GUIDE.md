# Migration guide: from the original notebooks to the tested package

Status values: **DONE** (ported, tested), **DONE (fixed)** (the original was wrong; the new code is a corrected implementation), **KEPT** (left in `legacy/`), **NOT PORTED**.

## `radar.ipynb`

| Cell | Original content | Now | Status |
|---|---|---|---|
| 2 | radar equation, Doppler, resolution, noise vs bandwidth | `radar_eq` (notebook 1) | DONE (fixed: noise was B^10) |
| 5, 7 | pulse compression, range-Doppler map | `waveforms`, `rdmap` (notebooks 2, 3) | DONE (fixed: matched filter, Doppler) |
| 9, 10 | clutter suppression (MTI), range-Doppler with clutter | `rdmap.pulse_canceller`, `gaussian_clutter` (notebook 3) | DONE |
| 17 | array factor (ULA and planar) | `array` (notebook 5), `planar` (notebook 10) | DONE. The ULA function is fixed (it steered to the mirror angle). The cell defines `planar_array_factor` twice: the first copy is mirrored and was shadowed, the second works; the port reproduces the second (golden-file test) and extends it with weights, tapers and 2-D MUSIC |
| 19, 21, 22 | DOA: Bartlett, MVDR, MUSIC | `array` (notebook 5) | DONE |
| 25 | synthetic dataset and CNN | `synthetic` (notebook 9) | generator DONE; the TensorFlow CNN is KEPT in `legacy/` |
| 27 | CNN + LSTM on frame sequences | none | KEPT |
| 29, 30 | GAN and conditional GAN | none | KEPT (the GAN trains on uniform noise; see `VALIDATION.md`) |
| 31 | from-scratch neural network on range-Doppler features | baselines in notebook 9 | KEPT (reports training accuracy only) |
| 41 | `RadarProcessor`, `calculate_radar_metrics` | `radar_eq` (maximum range), `cfar` (detection) | DONE (fixed: the original range formula and "CFAR") |
| 43 | contactless breathing measurement | `vitals` (notebook 8) | DONE |
| markdown | applications, frequency bands, UWB, radar-chip and FPGA comparisons, dataset survey | `docs/legacy_notes.md` | archived verbatim; hardware and chip claims unverified |

## `radar_algo.ipynb`

| Cell | Original content | Now | Status |
|---|---|---|---|
| 3 | IQ imbalance, EVM, compensation | `iq` (notebook 8) | DONE (imbalance model, image-rejection ratio, blind compensation, EVM); the AM-demodulation example is NOT PORTED |
| 5 | array manifold and steering vectors | `array` (notebook 5) | DONE |
| 7 | clutter cancellation with an adaptive predictor | `rdmap.nlms_predictor_cancel` (notebook 3) | DONE (with the caveat that it also cancels targets) |
| 9 | "STAP" | `stap` (notebook 6) | DONE (fixed: the original was a non-adaptive space-time beam) |
| 12 | LFM chirp and range-Doppler map | `waveforms`, `rdmap` (notebooks 2, 3) | DONE (fixed) |
| 14 | range-Doppler detection and CFAR | `cfar` (notebook 4) | DONE (fixed) |
| 17 | TDoA ("Chan's algorithm"), GDOP | `tdoa` (notebook 7) | DONE (fixed: the original was not Chan's algorithm) |
| 19 | adaptive beamforming (MVDR, LMS) | `array.mvdr_weights` (notebook 6), `adaptive_bf` (notebook 11) | DONE. MVDR as before. The LMS beamformer is ported as `lms_beamformer` and its original scenario shows it never converged (target response −25 dB, error above the signal power); `rls_beamformer` and `frost_beamformer` are the fixes |
| 22 | algorithm comparison and processing chain | notebooks 3, 4 | superseded (the chain used an aliased chirp, truncated echoes and a fixed-offset "CFAR") |
| markdown (cells 10, 11, 13, 21, 23) | range migration and motion compensation (four strategies, theory only, no code), algorithm selection guide | `migration` (notebook 12) | DONE, implemented from the theory and corrected: the original contains no code for this; its strategy 1 (phase only) does not address range-cell migration, its "keystone" is velocity compensation, and its acceleration filter has inconsistent units. Text archived in `docs/legacy_notes.md` |

## Not ported (candidates for later)

AM demodulation example, RL models, the TensorFlow networks (kept in `legacy/`), and the comparison tables of radar chips and FPGAs (text only, unverified).

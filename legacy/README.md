# Legacy notebooks (kept unmodified)

| File | What it is |
|---|---|
| `radar.ipynb` | A broad guide: radar applications and frequency bands, radar equation, pulse compression, Doppler, clutter, DOA estimation, deep-learning models on synthetic data, radar chips and FPGA comparisons, a processing pipeline, contactless breathing measurement |
| `radar_algo.ipynb` | Algorithm modelling: IQ imbalance, array manifold, clutter cancellation, "STAP", range-Doppler maps, CFAR, TDoA localization, adaptive beamforming, algorithm comparison |

These are the exploratory originals, preserved exactly so nothing is lost while the code is migrated into the tested package in `../src/radar_sim`.

* **Do not reuse their code or results.** Several routines are wrong (matched filter, Doppler phase, CFAR threshold, range formula, array factor sign, TDoA solution); `../docs/VALIDATION.md` lists each with the evidence.
* Where each cell went: `../docs/MIGRATION_GUIDE.md`. All of their explanatory text: `../docs/legacy_notes.md`.
* Provenance and licensing of the originals are unresolved: `../docs/PROVENANCE.md`.
* The saved outputs include embedded images and a saved `KeyboardInterrupt` in `radar.ipynb`. To strip outputs from a copy: `jupyter nbconvert --clear-output --inplace <file>`.
* `../notebooks/07_tdoa_localization.ipynb` loads two functions from `radar_algo.ipynb` at run time to compare them with the tested estimators, so keep that file in place.

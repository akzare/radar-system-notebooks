# Provenance, licensing and acknowledgements

This file separates checked facts from open items.

## Open items that need the author's decision

1. **The license statement is inconsistent.** The previous README said the project "is released under the MIT License", but `LICENSE.md` is an *Educational Use License*. Those cannot both apply. This refactor did **not** change `LICENSE.md`, and the new README points to it without naming a license. The author needs to decide which license is intended (and whether it should be non-commercial), and then make `LICENSE.md` and the README agree. The package code and tests added in this refactor fall under whatever license the author chooses.
2. **How the original notebooks were produced** is not recorded. Their text and code contain material that may come from textbooks, course notes, other repositories or AI tools. Until that is documented, treat the original notebooks (kept in `legacy/`) as unreviewed for redistribution, and do not copy code or text from them into other projects.
3. **The two PDFs** (`From_Waves_to_Perception.pdf`, `Radar_Algorithms_From_Foundation_To_Adaptation.pdf`, about 29 MB together) are image-only slide decks with no extractable text and no recorded origin. They are not part of the refactored tree. If they are kept, where they came from should be recorded (for example, whether a tool generated them from the author's notebooks), and they could move to `docs/slides/` or become release assets instead of being tracked in git.
4. **The two YouTube videos** linked from the previous README are preserved in the new README. They describe the *original* notebooks, which contained the errors listed in `docs/VALIDATION.md`, so they may need to be re-recorded or annotated.

## What the package was written from

| Topic | Standard reference (where the result is published) | Status |
|---|---|---|
| Radar equation, resolution, ambiguity, Doppler, FMCW | standard textbook relations (Skolnik; Richards) | implemented from the formulas and checked against closed forms and hand calculations |
| Matched filtering, LFM, windows | standard theory (Richards; Levanon and Mozeson) | implemented from the definitions |
| CFAR (CA, GO, SO, OS) and detection probability | standard results for exponential statistics (Richards; Rohling 1983; Marcum / Swerling models) | implemented from the derivations; the GO/SO factors are solved numerically and checked by Monte Carlo |
| Range migration, keystone transform, Radon-Fourier search, autofocus | keystone transform (Perry, Dipietro and Fante, 1999); Radon-Fourier transform (Xu, Xia, Peng and others, 2011); standard parametric autofocus | the original has theory text only; the module is implemented from these standard techniques and checked by simulation against the exact motion law |
| Adaptive beamforming (LMS / NLMS, Frost, RLS), planar arrays | Widrow and Stearns; Frost (1972); Haykin; Van Trees (2002); standard direction-cosine array theory | implemented from the algorithms; the theory (LMS mean-weight decay, misadjustment, RLS as weighted least squares, Frost's constraint) is checked by simulation |
| Array processing, MVDR, MUSIC | Bartlett; Capon (1969); Schmidt (1986); spatial smoothing and forward-backward averaging (Shan, Wax, Kailath; Pillai and Kwon) | implemented from the algorithms |
| Cramér-Rao bound for DOA | Stoica and Nehorai (1989) | implemented from the matrix formula; checked against the closed form for one source |
| STAP | Ward (1994); Brennan and Reed (1973); Reed, Mallett and Brennan (1974) | implemented from the model; Brennan's rule and the RMB rule are checked by simulation |
| TDoA | Chan and Ho (1994) and standard least-squares / maximum-likelihood formulations | implemented from the algorithm descriptions; degeneracy and starting-point behaviour found by testing |
| IQ imbalance estimation | second-order (circularity) statistics | implemented from the derivation in `radar_sim/iq.py` |
| Vital-sign sensing | standard phase-based displacement demodulation | implemented from the relations; not a medical method |
| Synthetic images | the generator of the original `radar.ipynb`, re-implemented with an explicit random generator | ported from the behaviour of the original; documented as non-physical |

The references are the places where each result is published, named so you can check them; they were not consulted line by line while writing the code, which was verified against closed forms, simulation and the independent checks in `docs/VALIDATION.md` instead.

Two small golden files in `tests/data/` (`legacy_planar_golden.npz`) hold **outputs** (numbers only, no code) produced by executing the original notebook's working `planar_array_factor` on seeded grids, so the port can be checked against it.

No external data sets are used. Everything is synthetic and seeded.

## How this refactor was produced

The refactor was developed with the assistance of an AI model (Claude) under the author's direction. The author reviews the code; the tests, the independent-reference checks and the mutation checks described in `docs/VALIDATION.md` are what establish correctness, not the way the code was written.

## Acknowledgement

The original notebooks and their subject matter are the repository author's. No third-party code was copied into `src/radar_sim`.

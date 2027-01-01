"""A simple classical estimator, scored on the recorded benchmark trials beside calibrated maximum likelihood.

    python examples/my_estimator.py            # all 1,000 trials of the six recorded conditions, about a minute
    python examples/my_estimator.py --quick    # the first 100 trials of each, under 10 seconds

The estimator fits each element's gain, phase and position error from the three calibration captures, in
closed form, and then runs MUSIC with the fitted array. It ignores coupling and uses no prior, so its
errors fall between those of MUSIC without calibration and of calibrated maximum likelihood.

To score your own estimator, replace ``estimate`` with a function of the same three arguments: the trial's
sample covariance, its calibration captures and the number of sources. It returns at most that many angles
in degrees. Nothing else reaches it: not the true array, not the true angles. See ``radar_sim.doa_score``.
"""

from __future__ import annotations

import argparse

import numpy as np

from radar_sim import array as ar
from radar_sim import array_model as am
from radar_sim import doa
from radar_sim import doa_score

# The array's nominal design, which every method may use: element spacing in wavelengths.
SPACING_WAVELENGTHS = 0.5
# Trials per condition of a --quick run.
QUICK_TRIALS = 100


def fit_gain_phase_position(calibration, n_elements: int) -> am.ArrayModel:
    """Each element's gain, phase and position error, relative to element 0, from the calibration captures.

    Capture c has one source at the known angle theta_c, so the principal eigenvector of its covariance is
    the array's steering vector there, up to one unknown complex factor. Divided by the nominal steering
    vector and then by its own element 0, it leaves q_ck = (g_k / g_0) exp(j 2 pi (delta_k - delta_0)
    sin theta_c), with g_k the complex gain and delta_k the position error of element k. The magnitude gives
    the gain; the phase is a straight line in 2 pi sin theta_c, with the phase error as its intercept and
    the position error as its slope. Errors relative to element 0 change every steering vector by one
    factor per angle, which changes no direction estimate.

    Parameters
    ----------
    calibration : CalibrationData
        The trial's calibration captures (angles in degrees and their sample covariances).
    n_elements : int
        Number of array elements.
    """
    angles = np.asarray(calibration.angles_deg, dtype=float)
    nominal = am.ArrayModel(n_elements, SPACING_WAVELENGTHS)
    # Steering vectors of the nominal array at the capture angles, one column per capture.
    a_nominal = nominal.steering(angles)
    ratios = []
    for c in range(angles.size):
        # Eigenvectors in ascending order of eigenvalue: the last one belongs to the capture's source.
        _, vectors = np.linalg.eigh(calibration.covariances[c])
        ratio = vectors[:, -1] / a_nominal[:, c]
        # Relative to element 0, which removes the eigenvector's unknown complex factor.
        ratios.append(ratio / ratio[0])
    q = np.array(ratios)
    # Gain in neper: the magnitude does not depend on the angle, so average its log over the captures.
    log_gain = np.mean(np.log(np.abs(q)), axis=0)
    # Phase (radian) and position (wavelengths): a least-squares line per element through the 3 captures.
    design = np.column_stack([np.ones(angles.size), 2.0 * np.pi * np.sin(np.radians(angles))])
    coefficients, *_ = np.linalg.lstsq(design, np.angle(q), rcond=None)
    return am.ArrayModel(n_elements, SPACING_WAVELENGTHS, log_gain=tuple(log_gain), phase=tuple(coefficients[0]), position=tuple(coefficients[1]))


def estimate(covariance, calibration, n_sources: int) -> np.ndarray:
    """Directions (degrees) of n_sources sources: MUSIC with the array fitted from the calibration captures.

    Parameters
    ----------
    covariance : array (n, n)
        The trial's sample covariance.
    calibration : CalibrationData
        The trial's calibration captures.
    n_sources : int
        Number of sources.
    """
    fitted = fit_gain_phase_position(calibration, covariance.shape[0])
    # MUSIC spectrum with the fitted array, then its n_sources highest peaks, refined.
    return doa.spectrum_doa(lambda angles: ar.music_spectrum(covariance, SPACING_WAVELENGTHS, angles, n_sources, model=fitted), n_sources, fitted)


def main(argv=None) -> int:
    """Score ``estimate`` on the six recorded conditions and print the table; 0 when done."""
    parser = argparse.ArgumentParser(description="Score a simple calibrated MUSIC estimator on the recorded benchmark trials.")
    parser.add_argument("--trials", type=int, default=None, help="trials per condition (default: all 1,000)")
    parser.add_argument("--quick", action="store_true", help=f"score the first {QUICK_TRIALS} trials of each condition")
    args = parser.parse_args(argv)
    trials = QUICK_TRIALS if args.quick else args.trials
    scores = doa_score.score_estimator(estimate, trials=trials, progress=print)
    print()
    print(doa_score.format_scores(scores))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

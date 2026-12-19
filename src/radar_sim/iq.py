"""IQ imbalance: model, image-rejection ratio, blind estimation and compensation.

Model (the one used in the original notebooks): I' = g I, Q' = Q cos(phi) + I sin(phi), i.e. a gain
error g on the I branch and a phase error phi that leaks I into Q. In complex form
y = alpha x + beta conj(x) with

    alpha = (g + cos phi + j sin phi) / 2,   beta = (g - cos phi + j sin phi) / 2,

so a tone at +f produces an image at -f with power ratio |beta|^2 / |alpha|^2 (the image-rejection ratio is its inverse).
"""

from __future__ import annotations

import numpy as np


def apply_iq_imbalance(x, gain: float = 1.0, phase_deg: float = 0.0) -> np.ndarray:
    """Distort a complex baseband signal with a gain error on I and a phase error coupling I into Q."""
    x = np.asarray(x, dtype=complex)
    phi = np.radians(phase_deg)
    i, q = x.real, x.imag
    return gain * i + 1j * (q * np.cos(phi) + i * np.sin(phi))


def imbalance_coefficients(gain: float, phase_deg: float):
    """(alpha, beta) of y = alpha x + beta conj(x) for the model above."""
    phi = np.radians(phase_deg)
    return (gain + np.cos(phi) + 1j * np.sin(phi)) / 2.0, (gain - np.cos(phi) + 1j * np.sin(phi)) / 2.0


def image_rejection_ratio_db(gain: float, phase_deg: float) -> float:
    """20 log10 (|alpha| / |beta|): how far the wanted tone stands above its mirror image."""
    alpha, beta = imbalance_coefficients(gain, phase_deg)
    return float(20 * np.log10(abs(alpha) / max(abs(beta), 1e-300)))


def circularity(y) -> complex:
    """E[y^2] / E[|y|^2]: zero for a circular (balanced) signal, nonzero when I and Q are imbalanced."""
    y = np.asarray(y, dtype=complex)
    return complex(np.mean(y * y) / np.mean(np.abs(y) ** 2))


def estimate_kappa(y) -> complex:
    """Blind estimate of kappa = beta / conj(alpha) from the circularity coefficient, assuming the wanted signal is circular.

    With rho = 2 alpha beta / (|alpha|^2 + |beta|^2): |kappa| = (1 - sqrt(1 - |rho|^2)) / |rho| and arg(kappa) = arg(rho).
    """
    rho = circularity(y)
    r = min(abs(rho), 1.0)
    if r < 1e-15:
        return 0.0 + 0.0j
    return complex((1.0 - np.sqrt(1.0 - r**2)) / r * np.exp(1j * np.angle(rho)))


def compensate_iq(y, kappa: complex) -> np.ndarray:
    """(y - kappa conj(y)) / (1 - |kappa|^2): removes the image term; the result is alpha x (an unknown complex gain on the wanted signal)."""
    if abs(kappa) >= 1.0:
        raise ValueError("|kappa| must be below 1; an estimate of 1 means the signal is not circular (the blind method does not apply)")
    y = np.asarray(y, dtype=complex)
    return (y - kappa * np.conj(y)) / (1.0 - abs(kappa) ** 2)


def measured_irr_db(y, tone_bin: int) -> float:
    """Image-rejection ratio measured from the FFT of y for a single tone in the given bin (the image is at -bin)."""
    spec = np.fft.fft(np.asarray(y, dtype=complex))
    return float(20 * np.log10(abs(spec[tone_bin]) / max(abs(spec[-tone_bin]), 1e-300)))


def evm_percent(reference, y) -> float:
    """RMS error vector magnitude (percent of the reference rms) after the best complex scaling of y."""
    ref = np.asarray(reference, dtype=complex)
    y = np.asarray(y, dtype=complex)
    scale = np.vdot(y, ref) / np.vdot(y, y)
    return float(100 * np.sqrt(np.mean(np.abs(ref - scale * y) ** 2) / np.mean(np.abs(ref) ** 2)))

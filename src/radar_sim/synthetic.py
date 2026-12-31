"""Synthetic range-Doppler-style images of four classes (pedestrian, car, drone, clutter).

A port of the dataset generator of the original notebooks, with an explicit random generator instead of
global state. IMPORTANT: these images are *not* produced by radar physics. They are Gaussian blobs, streaks and
speckle painted directly in the image domain, with class differences in blob size and count. High accuracy
on this data therefore says little about a classifier's value for real radar returns (see notebook 9).
"""

from __future__ import annotations

import numpy as np

# Class names in label order (label 0 is "pedestrian").
CLASS_NAMES = ("pedestrian", "car", "drone", "clutter")


def gaussian_blob(h: int, w: int, center, sigma: float = 2.0, amplitude: float = 1.0) -> np.ndarray:
    """Isotropic 2-D Gaussian of the given width (pixels) and peak amplitude, on an h x w image.

    Parameters
    ----------
    h, w : int
        Image height and width (pixels).
    center : (float, float)
        Peak position (row, column) in pixels.
    sigma : float
        Standard deviation (pixels).
    amplitude : float
        Peak value.
    """
    cy, cx = center
    # Row and column coordinates, broadcast to the full image.
    y = np.arange(h)[:, None]
    x = np.arange(w)[None, :]
    # exp(-r^2 / (2 sigma^2)) around the centre.
    return amplitude * np.exp(-(((y - cy) ** 2 + (x - cx) ** 2) / (2.0 * sigma**2)))


def doppler_streak(h: int, w: int, row: int, slope: float = 0.0, thickness: int = 2, amplitude: float = 1.0) -> np.ndarray:
    """Horizontal or slanted streak across the columns, smoothed over three rows.

    The smoothing is circular (np.roll), so a streak at the top or bottom edge leaks into the opposite edge.

    Parameters
    ----------
    h, w : int
        Image height and width (pixels).
    row : int
        Streak row at column 0.
    slope : float
        Rows per column.
    thickness : int
        Streak thickness (pixels) before smoothing; even values give thickness + 1 rows.
    amplitude : float
        Streak value before smoothing.
    """
    img = np.zeros((h, w))
    for t in range(w):
        # Row of the streak in column t.
        r = int(round(row + slope * t))
        # Fill a band of rows around it, clipped to the image.
        img[max(r - thickness // 2, 0) : min(r + thickness // 2 + 1, h), t] = amplitude
    # Three-row moving average.
    return (img + np.roll(img, 1, axis=0) + np.roll(img, -1, axis=0)) / 3.0


def speckle_texture(h: int, w: int, scale: float, rng) -> np.ndarray:
    """Uniform random texture smoothed by a five-point (plus-shaped) average, with values in [0, scale).

    The smoothing is circular (np.roll), so the texture wraps around the image edges.

    Parameters
    ----------
    h, w : int
        Image height and width (pixels).
    scale : float
        Maximum value.
    rng : numpy.random.Generator
        Random generator.
    """
    # Independent uniform values in [0, 1).
    base = rng.random((h, w))
    # Average each pixel with its four neighbours.
    base = (base + np.roll(base, 1, axis=0) + np.roll(base, -1, axis=0) + np.roll(base, 1, axis=1) + np.roll(base, -1, axis=1)) / 5.0
    return scale * base


def make_pedestrian(h, w, rng):
    """One "pedestrian" image: a small blob, a faint thin streak through it and light speckle.

    Parameters
    ----------
    h, w : int
        Image size (pixels).
    rng : numpy.random.Generator
        Random generator.
    """
    # Blob centre in the middle half of the image.
    center = (rng.integers(h // 4, 3 * h // 4), rng.integers(w // 4, 3 * w // 4))
    blob = gaussian_blob(h, w, center, sigma=rng.uniform(1.5, 3.0), amplitude=rng.uniform(0.8, 1.2))
    # Thin, nearly horizontal streak through the blob row.
    streak = doppler_streak(h, w, center[0], slope=rng.uniform(-0.02, 0.02), thickness=1, amplitude=0.4)
    return blob + 0.3 * streak + speckle_texture(h, w, 0.1, rng)


def make_car(h, w, rng):
    """One "car" image: a larger, brighter blob, a thicker streak and more speckle.

    Parameters
    ----------
    h, w : int
        Image size (pixels).
    rng : numpy.random.Generator
        Random generator.
    """
    # Blob centre in the middle half of the image.
    center = (rng.integers(h // 4, 3 * h // 4), rng.integers(w // 4, 3 * w // 4))
    blob = gaussian_blob(h, w, center, sigma=rng.uniform(3.0, 6.0), amplitude=rng.uniform(1.2, 1.8))
    # Thicker, steeper and brighter streak than for a pedestrian.
    streak = doppler_streak(h, w, center[0], slope=rng.uniform(-0.05, 0.05), thickness=3, amplitude=0.8)
    return blob + 0.8 * streak + speckle_texture(h, w, 0.15, rng)


def make_drone(h, w, rng):
    """One "drone" image: two to five small blobs, a faint streak and strong speckle.

    Parameters
    ----------
    h, w : int
        Image size (pixels).
    rng : numpy.random.Generator
        Random generator.
    """
    img = speckle_texture(h, w, 0.25, rng)
    # Two to five small blobs in the middle two thirds of the image.
    for _ in range(int(rng.integers(2, 6))):
        center = (rng.integers(h // 6, 5 * h // 6), rng.integers(w // 6, 5 * w // 6))
        img = img + gaussian_blob(h, w, center, sigma=rng.uniform(1.0, 2.5), amplitude=rng.uniform(0.6, 1.2))
    # One faint streak at a random row in the middle third.
    return img + 0.3 * doppler_streak(h, w, int(rng.integers(h // 3, 2 * h // 3)), slope=rng.uniform(-0.03, 0.03), thickness=1, amplitude=0.5)


def make_clutter(h, w, rng):
    """One "clutter" image: strong speckle plus one to three faint full-width rows.

    Parameters
    ----------
    h, w : int
        Image size (pixels).
    rng : numpy.random.Generator
        Random generator.
    """
    img = speckle_texture(h, w, 0.3, rng)
    # One to three random rows get a small constant offset.
    for r in rng.integers(0, h, size=int(rng.integers(1, 4))):
        img[r : r + 1, :] += rng.uniform(0.05, 0.12)
    return img


# Image makers in label order (matches CLASS_NAMES).
_MAKERS = (make_pedestrian, make_car, make_drone, make_clutter)


def generate_dataset(n_per_class: int, rng=None, h: int = 64, w: int = 64, snr_db_range=(5.0, 25.0), max_shift: int = 4):
    """Images (n, h, w) and integer labels. Each image gets additive Gaussian noise at a random SNR and a circular shift.

    The images are ordered by class (all of class 0 first); shuffle before splitting.

    Parameters
    ----------
    n_per_class : int
        Images per class.
    rng : numpy.random.Generator, optional
        Random generator; a fixed seed (42) when omitted.
    h, w : int
        Image size (pixels).
    snr_db_range : (float, float)
        Range of the uniform SNR draw (dB), signal power = mean squared pixel value.
    max_shift : int
        Largest circular shift (pixels) along each axis.
    """
    rng = rng if rng is not None else np.random.default_rng(42)
    images, labels = [], []
    for cls, maker in enumerate(_MAKERS):
        for _ in range(n_per_class):
            img = maker(h, w, rng)
            # Noise power from a random SNR relative to the image's mean power.
            snr_lin = 10 ** (rng.uniform(*snr_db_range) / 10.0)
            noise = rng.normal(0.0, np.sqrt(np.mean(img**2) / snr_lin), size=(h, w))
            img = img + noise
            # Random circular shift along rows, then along columns.
            img = np.roll(np.roll(img, int(rng.integers(-max_shift, max_shift + 1)), axis=0), int(rng.integers(-max_shift, max_shift + 1)), axis=1)
            images.append(img)
            labels.append(cls)
    return np.stack(images), np.array(labels, dtype=np.int32)


def normalize_minmax(x) -> np.ndarray:
    """Per-image min-max normalization to [0, 1].

    Parameters
    ----------
    x : array
        One image (h, w) or a stack (..., h, w).
    """
    x = np.asarray(x, dtype=float)
    # Minimum and maximum of each image.
    lo = x.min(axis=(-2, -1), keepdims=True)
    hi = x.max(axis=(-2, -1), keepdims=True)
    # Shift and scale; the floor keeps a constant image finite.
    return (x - lo) / np.maximum(hi - lo, 1e-12)


def simple_features(images) -> np.ndarray:
    """Three hand-made features per image, shape (n, 3).

    1. the sum of the raw pixel values ("total energy" in notebook 9; a plain sum, not a sum of squares);
    2. the variance of the min-max-normalized image;
    3. the fraction of normalized pixels above 0.5 (above the midpoint between the image's minimum and maximum).

    Parameters
    ----------
    images : array
        Image stack (n, h, w).
    """
    # Normalized copy for features 2 and 3, raw copy for feature 1.
    x = normalize_minmax(images)
    raw = np.asarray(images, dtype=float)
    return np.stack([raw.sum(axis=(-2, -1)), x.var(axis=(-2, -1)), (x > 0.5).mean(axis=(-2, -1))], axis=1)

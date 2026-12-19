"""Synthetic range-Doppler-style images of four classes (pedestrian, car, drone, clutter).

A port of the dataset generator of the original notebooks, with an explicit random generator instead of
global state. IMPORTANT: these images are *not* produced by radar physics. They are Gaussian blobs, streaks and
speckle painted directly in the image domain, with class differences in blob size and count. High accuracy
on this data therefore says little about a classifier's value for real radar returns (see notebook 9).
"""

from __future__ import annotations

import numpy as np

CLASS_NAMES = ("pedestrian", "car", "drone", "clutter")


def gaussian_blob(h: int, w: int, center, sigma: float = 2.0, amplitude: float = 1.0) -> np.ndarray:
    cy, cx = center
    y = np.arange(h)[:, None]
    x = np.arange(w)[None, :]
    return amplitude * np.exp(-(((y - cy) ** 2 + (x - cx) ** 2) / (2.0 * sigma**2)))


def doppler_streak(h: int, w: int, row: int, slope: float = 0.0, thickness: int = 2, amplitude: float = 1.0) -> np.ndarray:
    """Horizontal or slanted streak across the columns, smoothed over three rows."""
    img = np.zeros((h, w))
    for t in range(w):
        r = int(round(row + slope * t))
        img[max(r - thickness // 2, 0) : min(r + thickness // 2 + 1, h), t] = amplitude
    return (img + np.roll(img, 1, axis=0) + np.roll(img, -1, axis=0)) / 3.0


def speckle_texture(h: int, w: int, scale: float, rng) -> np.ndarray:
    base = rng.random((h, w))
    base = (base + np.roll(base, 1, axis=0) + np.roll(base, -1, axis=0) + np.roll(base, 1, axis=1) + np.roll(base, -1, axis=1)) / 5.0
    return scale * base


def make_pedestrian(h, w, rng):
    center = (rng.integers(h // 4, 3 * h // 4), rng.integers(w // 4, 3 * w // 4))
    blob = gaussian_blob(h, w, center, sigma=rng.uniform(1.5, 3.0), amplitude=rng.uniform(0.8, 1.2))
    streak = doppler_streak(h, w, center[0], slope=rng.uniform(-0.02, 0.02), thickness=1, amplitude=0.4)
    return blob + 0.3 * streak + speckle_texture(h, w, 0.1, rng)


def make_car(h, w, rng):
    center = (rng.integers(h // 4, 3 * h // 4), rng.integers(w // 4, 3 * w // 4))
    blob = gaussian_blob(h, w, center, sigma=rng.uniform(3.0, 6.0), amplitude=rng.uniform(1.2, 1.8))
    streak = doppler_streak(h, w, center[0], slope=rng.uniform(-0.05, 0.05), thickness=3, amplitude=0.8)
    return blob + 0.8 * streak + speckle_texture(h, w, 0.15, rng)


def make_drone(h, w, rng):
    img = speckle_texture(h, w, 0.25, rng)
    for _ in range(int(rng.integers(2, 6))):
        center = (rng.integers(h // 6, 5 * h // 6), rng.integers(w // 6, 5 * w // 6))
        img = img + gaussian_blob(h, w, center, sigma=rng.uniform(1.0, 2.5), amplitude=rng.uniform(0.6, 1.2))
    return img + 0.3 * doppler_streak(h, w, int(rng.integers(h // 3, 2 * h // 3)), slope=rng.uniform(-0.03, 0.03), thickness=1, amplitude=0.5)


def make_clutter(h, w, rng):
    img = speckle_texture(h, w, 0.3, rng)
    for r in rng.integers(0, h, size=int(rng.integers(1, 4))):
        img[r : r + 1, :] += rng.uniform(0.05, 0.12)
    return img


_MAKERS = (make_pedestrian, make_car, make_drone, make_clutter)


def generate_dataset(n_per_class: int, rng=None, h: int = 64, w: int = 64, snr_db_range=(5.0, 25.0), max_shift: int = 4):
    """Images (n, h, w) and integer labels. Each image gets additive Gaussian noise at a random SNR and a circular shift."""
    rng = rng if rng is not None else np.random.default_rng(42)
    images, labels = [], []
    for cls, maker in enumerate(_MAKERS):
        for _ in range(n_per_class):
            img = maker(h, w, rng)
            snr_lin = 10 ** (rng.uniform(*snr_db_range) / 10.0)
            noise = rng.normal(0.0, np.sqrt(np.mean(img**2) / snr_lin), size=(h, w))
            img = img + noise
            img = np.roll(np.roll(img, int(rng.integers(-max_shift, max_shift + 1)), axis=0), int(rng.integers(-max_shift, max_shift + 1)), axis=1)
            images.append(img)
            labels.append(cls)
    return np.stack(images), np.array(labels, dtype=np.int32)


def normalize_minmax(x) -> np.ndarray:
    """Per-image min-max normalization to [0, 1]."""
    x = np.asarray(x, dtype=float)
    lo = x.min(axis=(-2, -1), keepdims=True)
    hi = x.max(axis=(-2, -1), keepdims=True)
    return (x - lo) / np.maximum(hi - lo, 1e-12)


def simple_features(images) -> np.ndarray:
    """Three hand-made features per image: total energy, peak value, and the fraction of pixels above half the peak."""
    x = normalize_minmax(images)
    raw = np.asarray(images, dtype=float)
    return np.stack([raw.sum(axis=(-2, -1)), x.var(axis=(-2, -1)), (x > 0.5).mean(axis=(-2, -1))], axis=1)

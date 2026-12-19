import numpy as np

from radar_sim import synthetic as sy


def test_dataset_shape_labels_and_determinism():
    a, ya = sy.generate_dataset(20, np.random.default_rng(1))
    b, yb = sy.generate_dataset(20, np.random.default_rng(1))
    c, _ = sy.generate_dataset(20, np.random.default_rng(2))
    assert a.shape == (80, 64, 64) and np.bincount(ya).tolist() == [20, 20, 20, 20]
    assert np.array_equal(a, b) and np.array_equal(ya, yb) and not np.allclose(a, c)


def test_normalization_maps_every_image_to_the_unit_interval():
    x, _ = sy.generate_dataset(10, np.random.default_rng(3))
    n = sy.normalize_minmax(x)
    assert np.allclose(n.min(axis=(1, 2)), 0.0) and np.allclose(n.max(axis=(1, 2)), 1.0)
    assert np.allclose(sy.normalize_minmax(np.ones((1, 4, 4))), 0.0)  # constant image: no division blow-up


def test_blob_and_streak_primitives():
    b = sy.gaussian_blob(21, 21, (10, 10), sigma=2.0, amplitude=3.0)
    assert abs(b[10, 10] - 3.0) < 1e-12 and np.unravel_index(b.argmax(), b.shape) == (10, 10)
    assert abs(b[10, 12] - 3.0 * np.exp(-0.5)) < 1e-12  # one sigma away
    s = sy.doppler_streak(20, 30, 10, slope=0.0, thickness=1, amplitude=1.0)
    assert s[10].min() > 0.3 and s[0].max() == 0.0


def test_class_statistics_follow_the_generator_design():
    rng = np.random.default_rng(4)
    x, y = sy.generate_dataset(100, rng, snr_db_range=(20.0, 25.0))
    feat = sy.simple_features(x)
    area = {c: feat[y == c, 2].mean() for c in range(4)}
    assert area[1] > area[0]  # cars are wider than pedestrians
    assert feat[y == 3, 0].mean() < feat[y == 1, 0].mean()  # clutter carries the least energy


def test_classes_are_trivially_separable_which_limits_what_accuracy_proves():
    rng = np.random.default_rng(5)
    x, y = sy.generate_dataset(150, rng)
    f = sy.simple_features(x)
    f = (f - f.mean(axis=0)) / f.std(axis=0)
    idx = rng.permutation(len(y))
    train, test = idx[: len(y) // 2], idx[len(y) // 2 :]
    centroids = np.stack([f[train][y[train] == c].mean(axis=0) for c in range(4)])
    pred = np.argmin(((f[test][:, None, :] - centroids[None]) ** 2).sum(-1), axis=1)
    assert np.mean(pred == y[test]) > 0.85  # a nearest-centroid rule on three hand-made features

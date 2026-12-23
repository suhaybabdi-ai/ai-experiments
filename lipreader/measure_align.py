"""Which alignment holds the mouth steadiest when the face points are noisy?

Made-up head movement with known answers; no images and no real face.
Error: how far three mouth points land from where a noise-free fit would put them, in crop pixels.
Jitter: frame-to-frame change of that error (what the model would see as false movement).
"""
import numpy as np

from crop import reference_points, transforms

METHODS = ("upstream", "least_squares", "steady")


def head(count, rng, speed):
    """True face points over time: sway, tilt and lean, on a 640x480 frame."""
    base = reference_points()
    base = base - base.mean(axis=0)
    t = np.arange(count) / 25
    p = rng.uniform(0, 6.28, 5)
    angle = 0.15 * np.sin(speed * 1.3 * t + p[0])
    scale = 1.4 * (1 + 0.08 * np.sin(speed * 0.9 * t + p[1]))
    shift = np.stack([320 + 40 * np.sin(speed * 1.7 * t + p[2]),
                      240 + 20 * np.sin(speed * 2.3 * t + p[3])], axis=1)
    turn = np.stack([np.stack([np.cos(angle), -np.sin(angle)], 1),
                     np.stack([np.sin(angle), np.cos(angle)], 1)], 1)
    place = lambda q: np.einsum("tij,kj->tki", turn, q) * scale[:, None, None] + shift[:, None, :]
    mouth = base[3] + np.array([[-18.0, 0], [18, 0], [0, 10]])
    return place(base), place(mouth)


def through(matrices, points):
    return np.einsum("tij,tkj->tki", matrices[:, :, :2], points) + matrices[:, None, :, 2]


def score(noise, speed, outliers=0.0, seeds=20):
    totals = {m: [0.0, 0.0] for m in METHODS}
    for seed in range(seeds):
        rng = np.random.default_rng(seed)
        true, mouth = head(125, rng, speed)
        eye = np.linalg.norm(true[0, 1] - true[0, 0])
        seen = true + rng.normal(0, noise * eye, true.shape)
        bad = rng.random(true.shape[:2]) < outliers
        seen[bad] += rng.normal(0, 0.25 * eye, (bad.sum(), 2))
        ideal = through(transforms(true, "least_squares"), mouth)
        for method in METHODS:
            error = through(transforms(seen, method), mouth) - ideal
            totals[method][0] += np.sqrt((error ** 2).sum(axis=2).mean()) / seeds
            totals[method][1] += np.linalg.norm(np.diff(error, axis=0), axis=2).mean() / seeds
    return totals


if __name__ == "__main__":
    print("error / jitter in crop pixels (lower is better)")
    print(f"{'noise':>6} {'speed':>5} {'bad':>5}  " + "".join(f"{m:>18}" for m in METHODS))
    for noise in (0.01, 0.03, 0.06):
        for speed in (1, 4):
            for outliers in (0.0, 0.05):
                got = score(noise, speed, outliers)
                print(f"{noise:>6} {speed:>5} {outliers:>5}  "
                      + "".join(f"{got[m][0]:>10.2f} /{got[m][1]:>6.2f}" for m in METHODS))

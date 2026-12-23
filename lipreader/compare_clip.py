"""Compare the alignment methods on a real clip: how much head tilt is left in the crop?

py -B compare_clip.py VIDEO     (build venv)

There is no known truth on a real clip. "Tilt" is the angle of the detected eye line after
alignment, against the mean face. It includes detector noise, so read it beside "head",
the tilt before alignment. "Mouth step" is how far the detected mouth moves in the crop
from one frame to the next.
"""
import sys

import numpy as np

import crop


def angle(points):
    line = points[:, 1] - points[:, 0]
    return np.degrees(np.arctan2(line[:, 1], line[:, 0]))


def main():
    frames, _ = crop.load_frames(sys.argv[1])
    raw = crop.fill(crop.track(crop.detect(frames))[0], len(frames))
    level = angle(crop.reference_points()[None])[0]
    head = angle(raw) - level
    print(f"head tilt before alignment: typical {np.median(np.abs(head)):.1f}, worst {np.abs(head).max():.1f} degrees")
    print(f"{'method':>14} {'tilt typical':>13} {'worst':>6} {'mouth step':>11}")
    for method in ("upstream", "least_squares", "steady"):
        m = crop.transforms(raw, method)
        placed = np.einsum("tij,tkj->tki", m[:, :, :2], raw) + m[:, None, :, 2]
        left = np.abs(angle(placed) - level)
        step = np.linalg.norm(np.diff(placed[:, 3], axis=0), axis=1).mean()
        print(f"{method:>14} {np.median(left):>13.1f} {left.max():>6.1f} {step:>11.2f}")


if __name__ == "__main__":
    main()

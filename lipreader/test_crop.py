"""Mouth-crop tests with made-up faces and videos. No real face, no face detector.
Run with the venv: python -B -m unittest test_crop -v"""
import tempfile
import unittest
from pathlib import Path

import av
import numpy as np

import crop

NEEDS = crop.MEAN_FACE.exists()


def face(cx=320, cy=240, scale=1.4):
    base = crop.reference_points()
    points = (base - base.mean(axis=0)) * scale + (cx, cy)
    width = 110 * scale
    return dict(box=[cx - width / 2, cy - width / 2, width, width], points=points.tolist())


def scene(count, make):
    frames = np.zeros((count, 480, 640, 3), np.uint8)
    detections = [make(i) for i in range(count)]
    for frame, faces in zip(frames, detections):
        for f in faces:
            x, y = np.round(f["points"][3]).astype(int)
            frame[max(y - 4, 0):y + 5, max(x - 4, 0):x + 5] = (255, 0, 0)
    return frames, detections


def dot(image):
    ys, xs = np.nonzero(image[:, :, 0] > 100)
    return xs.mean(), ys.mean()


def video(path, rate, count, size=(64, 48)):
    with av.open(str(path), "w") as out:
        stream = out.add_stream("mpeg4", rate=rate)
        stream.width, stream.height, stream.pix_fmt = *size, "yuv420p"
        for i in range(count):
            image = np.full((size[1], size[0], 3), i * 255 // count, np.uint8)
            out.mux(stream.encode(av.VideoFrame.from_ndarray(image, format="rgb24")))
        out.mux(stream.encode(None))


@unittest.skipUnless(NEEDS, "upstream mean face not on this PC")
class Cropping(unittest.TestCase):
    def test_mouth_lands_in_the_middle(self):
        for method in ("upstream", "least_squares", "steady"):
            frames, faces = scene(30, lambda i: [face(250 + i, 200 + i)])
            crops, report = crop.crop_mouths(frames, faces, method=method)
            self.assertEqual(crops.shape, (30, 96, 96, 3))
            for image in crops:
                np.testing.assert_allclose(dot(image), (48, 48), atol=2.5)
            self.assertEqual(report["warnings"], [])

    def test_gaps_are_filled_and_reported(self):
        frames, faces = scene(50, lambda i: [] if 10 <= i < 40 else [face()])
        crops, report = crop.crop_mouths(frames, faces)
        self.assertEqual(len(crops), 50)
        self.assertEqual(report["found"], 0.4)
        self.assertEqual(len(report["warnings"]), 2)

    def test_no_face(self):
        frames, faces = scene(5, lambda i: [])
        self.assertRaises(ValueError, crop.crop_mouths, frames, faces)

    def test_one_frame(self):
        for method in ("upstream", "steady"):
            frames, faces = scene(1, lambda i: [face()])
            self.assertEqual(crop.crop_mouths(frames, faces, method=method)[0].shape, (1, 96, 96, 3))

    def test_two_faces_order_does_not_matter(self):
        big, small = face(200, 240, 1.4), face(480, 240, 0.9)
        frames, faces = scene(20, lambda i: [big, small] if i % 2 else [small, big])
        crops, report = crop.crop_mouths(frames, faces)
        other, _ = crop.crop_mouths(frames, faces, face=1)
        self.assertEqual(report["faces"], 2)
        self.assertIn("2 faces", report["warnings"][0])
        self.assertFalse(np.array_equal(crops, other))
        self.assertRaises(ValueError, crop.crop_mouths, frames, faces, 2)

    def test_one_false_detection_is_not_a_person(self):
        frames, faces = scene(20, lambda i: [face()] + ([face(60, 60, 0.3)] if i == 7 else []))
        self.assertEqual(crop.crop_mouths(frames, faces)[1]["faces"], 1)

    def test_face_at_the_edge(self):
        frames, faces = scene(5, lambda i: [face(5, 5)])
        self.assertEqual(crop.crop_mouths(frames, faces)[0].shape, (5, 96, 96, 3))

    def test_slip_is_removed_by_steady(self):
        def slipped(i):
            f = face()
            if i == 15:
                f["points"] = (np.array(f["points"]) + 40).tolist()
            return [f]
        frames, faces = scene(30, slipped)
        frames[15] = frames[14]
        crops, _ = crop.crop_mouths(frames, faces, method="steady")
        np.testing.assert_allclose(dot(crops[15]), (48, 48), atol=2.5)


@unittest.skipUnless(NEEDS, "upstream mean face not on this PC")
class Warnings(unittest.TestCase):
    def shots(self, mix):
        """20 frames of one background turning into another; mix(i) is the new one's share."""
        frames, faces = scene(40, lambda i: [face()])
        for i, frame in enumerate(frames):
            frame[:] = np.round(np.array((200, 40, 40)) * (1 - mix(i)) + np.array((40, 40, 200)) * mix(i))
        return crop.crop_mouths(frames, faces)[1]["warnings"]

    def test_cut_and_fade_are_reported(self):
        for mix in (lambda i: float(i >= 20), lambda i: min(max((i - 15) / 10, 0), 1)):
            self.assertIn("different shot", " ".join(self.shots(mix)))

    def test_one_shot_is_not_reported(self):
        self.assertEqual(self.shots(lambda i: 0.0), [])

    def test_turned_head(self):
        def narrow(i):
            f = face()
            points = np.array(f["points"])
            points[:, 0] = 320 + (points[:, 0] - 320) * 0.65
            f["points"] = points.tolist()
            return [f]
        frames, faces = scene(10, narrow)
        self.assertIn("face is turned to the side", crop.crop_mouths(frames, faces)[1]["warnings"])


class Loading(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)

    def test_any_rate_becomes_25(self):
        for rate in (15, 25, 30, 60):
            path = self.folder / f"r{rate}.mp4"
            video(path, rate, rate * 2)
            frames, info = crop.load_frames(path)
            self.assertIn(len(frames), (49, 50, 51), rate)
            self.assertAlmostEqual(info["source_fps"], rate, delta=0.1)

    def test_bad_files(self):
        for name, data in (("empty.mp4", b""), ("junk.mp4", b"not a video" * 100)):
            (self.folder / name).write_bytes(data)
            self.assertRaises(ValueError, crop.load_frames, self.folder / name)
        self.assertRaises(ValueError, crop.load_frames, self.folder / "missing.mp4")

    def test_too_long(self):
        video(self.folder / "long.mp4", 25, 80)
        self.assertRaises(ValueError, crop.load_frames, self.folder / "long.mp4", 2)


if __name__ == "__main__":
    unittest.main()

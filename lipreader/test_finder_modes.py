"""The second look in crop.detect, with a stand-in finder: frame i is filled with the value i."""
import contextlib
import unittest
from unittest import mock

import numpy as np

import crop

SIDE = (100, 160)  # frame height, width


def face(x, y, w, score):
    return dict(box=[x, y, w, w], points=[[x + .3 * w, y + .4 * w], [x + .7 * w, y + .4 * w], [x + .5 * w, y + .6 * w], [x + .5 * w, y + .8 * w]], score=score)


class Stand:
    """first[i]: faces the first look finds in frame i. closer(i, left, top, shape) -> faces in frame pixels."""

    def __init__(self, first, closer=lambda *a: []):
        self.first, self.closer, self.tiles = first, closer, 0

    def find(self, finder, image, left=0.0, top=0.0):
        i = int(image[0, 0, 0])
        if image.shape[:2] == SIDE:
            return [dict(f) for f in self.first.get(i, [])]
        if image.shape[0] == int(round(min(SIDE) * 0.55)):
            self.tiles += 1
        return self.closer(i, left, top, image.shape)

    def run(self, count, mode):
        frames = np.stack([np.full(SIDE + (3,), i, np.uint8) for i in range(count)])
        with mock.patch.object(crop, "_finder", lambda: contextlib.nullcontext()), mock.patch.object(crop, "_find", self.find):
            return crop.detect(frames, second_look=mode)


class SecondLook(unittest.TestCase):
    def test_sure_frames_are_left_exactly_as_found(self):
        two = [face(40, 20, 60, .95), face(45, 25, 45, .9)]  # overlapping sure boxes must not be merged away
        stand = Stand({0: two, 1: two})
        for mode in (None, "zoom", "seek"):
            self.assertEqual(stand.run(2, mode), [two, two])

    def test_follow_keeps_only_a_face_in_the_same_place(self):
        moved = Stand({0: [face(40, 20, 40, .95)]}, lambda i, l, t, s: [face(40 + 30, 20, 40, .9)])
        self.assertEqual(moved.run(2, "zoom")[1], [])
        stayed = Stand({0: [face(40, 20, 40, .95)]}, lambda i, l, t, s: [face(44, 21, 42, .9)])
        self.assertEqual(stayed.run(2, "zoom")[1][0]["box"][:2], [44, 21])
        grown = Stand({0: [face(40, 20, 40, .95)]}, lambda i, l, t, s: [face(40, 20, 60, .9)])
        self.assertEqual(grown.run(2, "zoom")[1], [])

    def test_unsure_face_is_replaced_or_dropped(self):
        arm = Stand({0: [face(80, 50, 40, .54)]}, lambda i, l, t, s: [face(70, 10, 30, .96)])
        self.assertEqual(arm.run(1, "zoom")[0][0]["score"], .96)
        nothing = Stand({0: [face(80, 50, 40, .54)]})
        self.assertEqual(nothing.run(1, "zoom"), [[]])
        self.assertEqual(nothing.run(1, None)[0][0]["score"], .54)

    def test_tiles_only_in_long_stretches(self):
        sure = face(40, 20, 40, .95)
        short = Stand({i: [sure] for i in list(range(10)) + list(range(30, 40))})  # gap of 20 frames
        short.run(40, "seek")
        self.assertEqual(short.tiles, 0)
        long = Stand({i: [sure] for i in list(range(10)) + list(range(50, 60))})  # gap of 40 frames
        long.run(60, "seek")
        self.assertGreater(long.tiles, 0)

    def test_one_confirmed_seed_ends_the_search_of_a_stretch(self):
        def closer(i, left, top, shape):
            if shape[0] == int(round(min(SIDE) * 0.55)):
                return [face(left + 20, top + 10, 30, .7)]  # every tile sees a candidate
            return [face(left + 20, top + 10, 30, .9)]  # a closer look confirms, and following works
        stand = Stand({}, closer)
        out = stand.run(60, "seek")
        tiles_per_frame = len(crop._tiles(np.zeros(SIDE + (3,), np.uint8)))
        self.assertEqual(stand.tiles, tiles_per_frame)  # one seed frame searched, then followed
        self.assertTrue(all(out))

    def test_a_short_clip_with_no_face_is_still_searched(self):
        stand = Stand({})
        self.assertEqual(stand.run(5, "seek"), [[]] * 5)
        self.assertGreater(stand.tiles, 0)

    def test_unknown_mode(self):
        self.assertRaises(ValueError, Stand({}).run, 1, "guess")


if __name__ == "__main__":
    unittest.main()

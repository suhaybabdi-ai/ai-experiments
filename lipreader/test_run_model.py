"""The faster search and the pilots' reader, on tiny made-up numbers. No weights needed."""
import sys
import unittest

import numpy as np
import torch

import pilot_reader
import run_model

sys.path.insert(0, str(run_model.CODE))
from espnet.nets.pytorch_backend.transformer.attention import MultiHeadedAttention


class ShareVideoTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(1)
        self.slow = MultiHeadedAttention(4, 32, 0.0).eval()
        self.fast = MultiHeadedAttention(4, 32, 0.0).eval()
        self.fast.load_state_dict(self.slow.state_dict())
        run_model.share_video(self.fast)

    def same(self, query, video):
        with torch.inference_mode():
            self.assertLess((self.slow(query, video, video, None) - self.fast(query, video, video, None)).abs().max(), 1e-5)

    def test_same_answer_and_new_clip_is_noticed(self):
        for seed in range(6):  # each clip has its own video features; old ones must never be reused
            video = torch.randn(50, 32)
            for step in range(3):
                self.same(torch.randn(7, 1, 32), video.expand(7, *video.shape))
        self.same(torch.randn(3, 2, 32), video.expand(3, *video.shape))

    def test_unusual_calls_use_the_original(self):
        self.same(torch.randn(1, 5, 32), torch.randn(1, 9, 32))
        self.same(torch.randn(4, 1, 32), torch.randn(4, 9, 32))  # truly different videos in one batch
        video, mask = torch.randn(1, 9, 32).expand(4, 9, 32), torch.ones(4, 1, 9)
        mask[:, :, 5:] = 0
        query = torch.randn(4, 1, 32)
        with torch.inference_mode():
            self.assertLess((self.slow(query, video, video, mask) - self.fast(query, video, video, mask)).abs().max(), 1e-5)


class PilotReaderTest(unittest.TestCase):
    def test_piece_times(self):
        logp = np.full((8, 4), -9.0)
        for frame, piece in enumerate([0, 2, 2, 0, 2, 3, 0, 0]):
            logp[frame, piece] = -0.01
        self.assertEqual(pilot_reader.piece_times(logp, [2, 2, 3]), [(1, 2), (4, 4), (5, 5)])
        self.assertIsNone(pilot_reader.piece_times(logp[:3], [2, 2, 2, 2]))

    def test_view(self):
        crops = np.random.default_rng(1).integers(0, 255, (20, 96, 96, 3), np.uint8)
        self.assertIs(pilot_reader.view(crops), crops)
        self.assertEqual(len(pilot_reader.view(crops, speed=.75)), 27)
        self.assertTrue(np.array_equal(pilot_reader.view(crops, mirror=True)[:, :, ::-1], crops))
        for zoom in ("tight", "wide"):
            self.assertEqual(pilot_reader.view(crops, zoom).shape, crops.shape)
        self.assertRaises(ValueError, pilot_reader.window, (None, None, None), crops, 0, .1)


if __name__ == "__main__":
    unittest.main()

"""Small CPU tests for AREWA AI's frame-folder dataset."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from training.dataset import FrameFolderDataset


class FrameFolderDatasetTests(unittest.TestCase):
    def test_loads_ordered_clip_and_prompt(self):
        with tempfile.TemporaryDirectory() as tmp:
            clip = Path(tmp) / "person-walking"
            clip.mkdir()
            for index in range(3):
                Image.fromarray(np.full((12, 12, 3), index * 40, dtype=np.uint8)).save(
                    clip / f"{index:04d}.png"
                )
            dataset = FrameFolderDataset(tmp, num_frames=2, image_size=8)
            video, prompt = dataset[0]
            self.assertEqual(prompt, "person walking")
            self.assertEqual(tuple(video.shape), (3, 2, 8, 8))
            self.assertTrue(float(video.min()) >= -1.0)
            self.assertTrue(float(video.max()) <= 1.0)

    def test_rejects_too_short_dataset(self):
        with tempfile.TemporaryDirectory() as tmp:
            clip = Path(tmp) / "short"
            clip.mkdir()
            Image.fromarray(np.zeros((8, 8, 3), dtype=np.uint8)).save(clip / "0.png")
            with self.assertRaises(RuntimeError):
                FrameFolderDataset(tmp, num_frames=2, image_size=8)


if __name__ == "__main__":
    unittest.main()

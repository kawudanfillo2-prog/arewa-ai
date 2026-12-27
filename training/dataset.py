"""Load short clips stored as folders of ordered image frames."""

from pathlib import Path
import random

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset


class FrameFolderDataset(Dataset):
    def __init__(self, root, num_frames=8, image_size=64):
        self.root = Path(root)
        self.num_frames = num_frames
        self.image_size = image_size
        self.clips = sorted(p for p in self.root.iterdir() if p.is_dir())
        self.clips = [p for p in self.clips if len(self._frames(p)) >= num_frames]
        if not self.clips:
            raise RuntimeError(f"No clip folders with at least {num_frames} frames found in {root}")

    @staticmethod
    def _frames(folder):
        valid = {".jpg", ".jpeg", ".png", ".webp"}
        return sorted(p for p in folder.iterdir() if p.suffix.lower() in valid)

    def __len__(self):
        return len(self.clips)

    def __getitem__(self, index):
        folder = self.clips[index]
        frames = self._frames(folder)
        start = random.randint(0, len(frames) - self.num_frames)
        selected = frames[start:start + self.num_frames]
        tensors = []
        for path in selected:
            with Image.open(path) as image:
                image = image.convert("RGB").resize((self.image_size, self.image_size), Image.Resampling.BICUBIC)
                array = np.asarray(image, dtype=np.float32) / 127.5 - 1.0
            tensors.append(torch.from_numpy(array).permute(2, 0, 1))
        video = torch.stack(tensors, dim=1)  # [C, T, H, W]
        prompt = folder.name.replace("_", " ").replace("-", " ")
        return video, prompt

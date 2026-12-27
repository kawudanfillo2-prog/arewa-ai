"""Load clips from frame folders, optionally using a JSONL caption manifest."""
import json
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset


class FrameFolderDataset(Dataset):
    def __init__(self, root, num_frames=8, image_size=64, manifest=None):
        self.root = Path(root)
        self.num_frames = num_frames
        self.image_size = image_size
        valid = {".jpg", ".jpeg", ".png", ".webp"}
        if manifest:
            manifest_path = Path(manifest)
            self.clips = []
            for line_number, line in enumerate(manifest_path.read_text(encoding="utf-8").splitlines(), 1):
                if not line.strip():
                    continue
                item = json.loads(line)
                folder = Path(item["frames"])
                if not folder.is_absolute():
                    folder = self.root / folder
                frames = sorted(p for p in folder.iterdir() if p.suffix.lower() in valid)
                if len(frames) >= num_frames:
                    self.clips.append((folder, str(item["caption"]), frames))
                else:
                    raise ValueError(f"{manifest_path}:{line_number}: not enough frames in {folder}")
        else:
            self.clips = []
            for folder in sorted(p for p in self.root.iterdir() if p.is_dir()):
                frames = sorted(p for p in folder.iterdir() if p.suffix.lower() in valid)
                if len(frames) >= num_frames:
                    caption = folder.name.replace("_", " ").replace("-", " ")
                    self.clips.append((folder, caption, frames))
        if not self.clips:
            raise RuntimeError(f"No clip folders with at least {num_frames} frames found in {root}")

    def __len__(self):
        return len(self.clips)

    def __getitem__(self, index):
        folder, caption, frames = self.clips[index]
        start = random.randint(0, len(frames) - self.num_frames)
        selected = frames[start:start + self.num_frames]
        tensors = []
        for path in selected:
            with Image.open(path) as image:
                image = image.convert("RGB").resize(
                    (self.image_size, self.image_size), Image.Resampling.BICUBIC
                )
                array = np.asarray(image, dtype=np.float32) / 127.5 - 1.0
            tensors.append(torch.from_numpy(array).permute(2, 0, 1))
        return torch.stack(tensors, dim=1), caption

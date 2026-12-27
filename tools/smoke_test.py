"""Run a tiny end-to-end AREWA AI pipeline check on CPU or GPU.

Synthetic moving shapes and random initialization validate the engineering
pipeline only; they do not constitute meaningful video-model training.
"""
import csv
import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path

import torch

from tools.make_toy_dataset import make_dataset


def main():
    repo_root = Path(__file__).resolve().parents[1]
    with tempfile.TemporaryDirectory(prefix="arewa-smoke-") as temporary:
        work = Path(temporary)
        data_dir = work / "toy_videos"
        make_dataset(data_dir, clips=2, frames=4, size=16)

        config = {
            "seed": 7,
            "image_size": 16,
            "num_frames": 4,
            "batch_size": 1,
            "epochs": 1,
            "learning_rate": 0.0002,
            "num_diffusion_steps": 8,
            "base_channels": 8,
            "text_vocab_size": 257,
            "text_embed_dim": 32,
            "text_layers": 1,
            "text_heads": 4,
            "max_text_length": 64,
            "num_workers": 0,
            "gradient_accumulation_steps": 1,
            "save_every": 1,
            "output_dir": str(work / "runs" / "smoke"),
        }
        config_path = work / "smoke_config.json"
        config_path.write_text(json.dumps(config), encoding="utf-8")

        command = [
            sys.executable, "-m", "training.train",
            "--config", str(config_path),
            "--data", str(data_dir),
            "--max-steps", "2",
        ]
        print("Running:", " ".join(command))
        subprocess.run(command, cwd=repo_root, check=True)

        output_dir = Path(config["output_dir"])
        checkpoint_path = output_dir / "latest.pt"
        metrics_path = output_dir / "metrics.csv"
        if not checkpoint_path.is_file():
            raise RuntimeError("Smoke test failed: latest.pt was not created")
        if not metrics_path.is_file():
            raise RuntimeError("Smoke test failed: metrics.csv was not created")

        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        if int(checkpoint.get("step", -1)) != 2:
            raise RuntimeError("Smoke test failed: checkpoint does not record two steps")
        if not checkpoint.get("model"):
            raise RuntimeError("Smoke test failed: checkpoint has no model weights")
        if not all(torch.isfinite(value).all() for value in checkpoint["model"].values()
                   if torch.is_floating_point(value)):
            raise RuntimeError("Smoke test failed: checkpoint contains non-finite weights")

        with metrics_path.open(newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        if len(rows) != 2:
            raise RuntimeError(f"Smoke test failed: expected 2 metric rows, found {len(rows)}")
        for row in rows:
            if not math.isfinite(float(row["loss"])):
                raise RuntimeError("Smoke test failed: loss is not finite")

        print("PASS: two optimizer steps completed.")
        print("PASS: checkpoint contains finite model weights and step=2.")
        print("PASS: metrics.csv contains two finite loss records.")
        print("Note: synthetic data validates pipeline plumbing, not realistic video quality.")


if __name__ == "__main__":
    main()

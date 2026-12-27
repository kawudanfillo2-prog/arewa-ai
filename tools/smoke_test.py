"""Run a tiny end-to-end AREWA AI pipeline check on CPU or GPU.

This uses synthetic moving shapes and random model initialization. It is only
an engineering smoke test, not meaningful video-model training.
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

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
        checkpoint = output_dir / "latest.pt"
        metrics = output_dir / "metrics.csv"
        if not checkpoint.is_file():
            raise RuntimeError("Smoke test failed: latest.pt checkpoint was not created")
        if not metrics.is_file():
            raise RuntimeError("Smoke test failed: metrics.csv was not created")
        print("PASS: two optimizer steps completed; checkpoint and metrics were saved.")
        print("Note: synthetic data validates plumbing only, not realistic video quality.")


if __name__ == "__main__":
    main()

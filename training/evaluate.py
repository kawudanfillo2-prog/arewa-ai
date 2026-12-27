"""Evaluate a trained AREWA AI checkpoint on held-out clips."""
import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from arewa_core.diffusion import DiffusionSchedule, diffusion_loss
from arewa_core.model import ArewaVideoDenoiser, encode_prompt
from training.dataset import FrameFolderDataset


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/base.json")
    parser.add_argument("--data", default="data/videos")
    parser.add_argument("--manifest", default=None, help="Optional held-out val.jsonl manifest")
    parser.add_argument("--checkpoint", default="runs/arewa_ai/latest.pt")
    parser.add_argument("--batch-size", type=int, default=1)
    args = parser.parse_args()
    config = json.loads(Path(args.config).read_text(encoding="utf-8"))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint_path = Path(args.checkpoint)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    dataset = FrameFolderDataset(args.data, config["num_frames"], config["image_size"], args.manifest)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=0)
    model = ArewaVideoDenoiser(
        base_channels=config["base_channels"], text_vocab_size=config["text_vocab_size"],
        text_embed_dim=config["text_embed_dim"], max_text_length=config["max_text_length"],
        text_layers=config.get("text_layers", 2), text_heads=config.get("text_heads", 4),
    ).to(device)
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    schedule = DiffusionSchedule(config["num_diffusion_steps"], device=device)
    losses = []
    with torch.no_grad():
        for videos, prompts in loader:
            videos = videos.to(device)
            tokens = encode_prompt(prompts, config["max_text_length"],
                                   config["text_vocab_size"], device=device)
            losses.append(diffusion_loss(model, videos, tokens, schedule).item())
    mean_loss = sum(losses) / max(1, len(losses))
    print(f"AREWA AI validation: clips={len(dataset)} mean_noise_mse={mean_loss:.6f}")
    print("Compare this metric across checkpoints; lower is not by itself proof of good videos.")


if __name__ == "__main__":
    main()

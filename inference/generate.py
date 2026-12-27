"""Generate a short GIF from a trained AREWA AI checkpoint."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from arewa_core.diffusion import DiffusionSchedule
from arewa_core.model import ArewaVideoDenoiser, encode_prompt


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/base.json")
    parser.add_argument("--checkpoint", default="runs/arewa_ai/latest.pt")
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--output", default="generated/arewa_ai.gif")
    args = parser.parse_args()
    config = json.loads(Path(args.config).read_text(encoding="utf-8"))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ArewaVideoDenoiser(
        base_channels=config["base_channels"],
        text_vocab_size=config["text_vocab_size"],
        text_embed_dim=config["text_embed_dim"],
        max_text_length=config["max_text_length"],
        text_layers=config.get("text_layers", 2),
        text_heads=config.get("text_heads", 4),
    ).to(device)
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    tokens = encode_prompt([args.prompt], config["max_text_length"],
                           config["text_vocab_size"], device=device)
    schedule = DiffusionSchedule(config["num_diffusion_steps"], device=device)
    shape = (1, 3, config["num_frames"], config["image_size"], config["image_size"])
    with torch.no_grad():
        generated = schedule.sample(model, tokens, shape, device)[0].cpu()
    frames = []
    for frame in generated:
        array = ((frame.permute(1, 2, 0).numpy() + 1.0) * 127.5).clip(0, 255).astype(np.uint8)
        frames.append(Image.fromarray(array))
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(output, save_all=True, append_images=frames[1:], duration=125, loop=0)
    print(f"Saved {len(frames)} generated frames to {output}")


if __name__ == "__main__":
    main()

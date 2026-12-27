"""Train AREWA AI from random initialization; supports caption JSONL manifests."""
import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from arewa_core.diffusion import DiffusionSchedule, diffusion_loss
from arewa_core.model import ArewaVideoDenoiser, encode_prompt
from training.dataset import FrameFolderDataset


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/base.json")
    parser.add_argument("--data", default="data/videos")
    parser.add_argument("--manifest", default=None, help="Optional train.jsonl from tools.build_manifest")
    args = parser.parse_args()
    config = json.loads(Path(args.config).read_text(encoding="utf-8"))
    random.seed(config["seed"])
    np.random.seed(config["seed"])
    torch.manual_seed(config["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"AREWA AI training device: {device} (random initialization; no pretrained weights)")
    dataset = FrameFolderDataset(args.data, config["num_frames"], config["image_size"], args.manifest)
    loader = DataLoader(dataset, batch_size=config["batch_size"], shuffle=True,
                        num_workers=config.get("num_workers", 0))
    model = ArewaVideoDenoiser(
        base_channels=config["base_channels"], text_vocab_size=config["text_vocab_size"],
        text_embed_dim=config["text_embed_dim"], max_text_length=config["max_text_length"],
        text_layers=config.get("text_layers", 2), text_heads=config.get("text_heads", 4),
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"])
    schedule = DiffusionSchedule(config["num_diffusion_steps"], device=device)
    output_dir = Path(config["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    step = 0
    for epoch in range(config["epochs"]):
        model.train()
        for videos, prompts in loader:
            videos = videos.to(device)
            tokens = encode_prompt(prompts, config["max_text_length"],
                                   config["text_vocab_size"], device=device)
            loss = diffusion_loss(model, videos, tokens, schedule)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            step += 1
            print(f"epoch={epoch + 1} step={step} loss={loss.item():.6f}")
            if step % config.get("save_every", 100) == 0:
                torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                            "step": step, "config": config}, output_dir / f"checkpoint_{step}.pt")
        torch.save({"model": model.state_dict(), "step": step, "config": config},
                   output_dir / "latest.pt")
    print(f"Training finished. Checkpoints saved in {output_dir}")


if __name__ == "__main__":
    main()

"""Train AREWA AI from random initialization, with resumable checkpoints."""
import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from arewa_core.diffusion import DiffusionSchedule, diffusion_loss
from arewa_core.model import ArewaVideoDenoiser, encode_prompt
from training.checkpointing import load_checkpoint, save_checkpoint
from training.metrics import TrainingMetrics
from training.dataset import FrameFolderDataset


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/base.json")
    parser.add_argument("--data", default="data/videos")
    parser.add_argument("--manifest", default=None)
    parser.add_argument("--resume", default=None, help="Resume from a saved checkpoint")
    parser.add_argument("--max-steps", type=int, default=None, help="Optional step limit for smoke tests")
    args = parser.parse_args()
    config = json.loads(Path(args.config).read_text(encoding="utf-8"))
    random.seed(config["seed"])
    np.random.seed(config["seed"])
    torch.manual_seed(config["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"AREWA AI training device: {device} (random initialization unless --resume is used)")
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
    if args.resume:
        step = load_checkpoint(args.resume, model, optimizer, device)
        print(f"Resumed checkpoint at step {step}")
    accumulation = max(1, int(config.get("gradient_accumulation_steps", 1)))
    metrics = TrainingMetrics(output_dir / "metrics.csv")
    optimizer.zero_grad(set_to_none=True)
    for epoch in range(config["epochs"]):
        model.train()
        for batch_index, (videos, prompts) in enumerate(loader):
            videos = videos.to(device)
            tokens = encode_prompt(prompts, config["max_text_length"],
                                   config["text_vocab_size"], device=device)
            loss = diffusion_loss(model, videos, tokens, schedule)
            group_start = (batch_index // accumulation) * accumulation
            group_size = min(accumulation, len(loader) - group_start)
            (loss / group_size).backward()
            should_step = ((batch_index + 1) % accumulation == 0 or
                           batch_index + 1 == len(loader))
            if should_step:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                step += 1
                current_loss = float(loss.detach().cpu().item())
                current_lr = float(optimizer.param_groups[0]["lr"])
                metrics.log(epoch=epoch + 1, step=step, loss=current_loss, learning_rate=current_lr)
                print(f"epoch={epoch + 1} step={step} loss={current_loss:.6f}")
                if step % config.get("save_every", 100) == 0:
                    save_checkpoint(output_dir / f"checkpoint_{step}.pt",
                                    model, optimizer, step, config)
                if args.max_steps is not None and step >= args.max_steps:
                    save_checkpoint(output_dir / "latest.pt", model, optimizer, step, config)
                    print(f"Stopped at requested max_steps={args.max_steps}")
                    return
        save_checkpoint(output_dir / "latest.pt", model, optimizer, step, config)
    print(f"Training finished. Checkpoints saved in {output_dir}")


if __name__ == "__main__":
    main()

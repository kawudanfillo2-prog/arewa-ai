"""Checkpoint helpers for AREWA AI training."""
from pathlib import Path

import torch


def save_checkpoint(path, model, optimizer, step, config):
    """Save model, optimizer, step, and config for later resumption."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "step": int(step),
        "config": config,
    }, path)


def load_checkpoint(path, model, optimizer, device):
    """Restore model and optimizer; return the completed optimizer step."""
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    if "model" not in checkpoint or "optimizer" not in checkpoint or "step" not in checkpoint:
        raise ValueError("Checkpoint must contain model, optimizer, and step")
    model.load_state_dict(checkpoint["model"])
    optimizer.load_state_dict(checkpoint["optimizer"])
    return int(checkpoint["step"])

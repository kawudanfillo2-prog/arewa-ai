"""Checkpoint helpers with reproducible RNG-state restoration."""
from pathlib import Path
import random

import numpy as np
import torch


def _rng_state():
    state = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def _restore_rng_state(state):
    if not state:
        return
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"].cpu())
    if "cuda" in state and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda"])


def save_checkpoint(path, model, optimizer, step, config):
    """Save train state and RNG streams so resumed runs remain reproducible."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "step": int(step),
        "config": config,
        "rng_state": _rng_state(),
    }, path)


def load_checkpoint(path, model, optimizer, device):
    """Restore model, optimizer and available RNG streams; return optimizer step."""
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    if "model" not in checkpoint or "optimizer" not in checkpoint or "step" not in checkpoint:
        raise ValueError("Checkpoint must contain model, optimizer, and step")
    model.load_state_dict(checkpoint["model"])
    optimizer.load_state_dict(checkpoint["optimizer"])
    # Older checkpoints remain loadable; they simply cannot restore RNG streams.
    _restore_rng_state(checkpoint.get("rng_state"))
    return int(checkpoint["step"])

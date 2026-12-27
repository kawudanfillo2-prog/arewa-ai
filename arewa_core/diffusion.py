"""Basic DDPM utilities for training the AREWA AI denoiser."""

import torch
import torch.nn.functional as F


class DiffusionSchedule:
    def __init__(self, steps=100, beta_start=1e-4, beta_end=0.02, device=None):
        if steps < 2:
            raise ValueError("steps must be at least 2")
        self.steps = steps
        betas = torch.linspace(beta_start, beta_end, steps, dtype=torch.float32, device=device)
        alphas = 1.0 - betas
        self.alpha_bars = torch.cumprod(alphas, dim=0)

    def add_noise(self, clean, noise, timesteps):
        alpha_bar = self.alpha_bars[timesteps].view(-1, 1, 1, 1, 1)
        return alpha_bar.sqrt() * clean + (1.0 - alpha_bar).sqrt() * noise


def diffusion_loss(model, clean_video, prompt_tokens, schedule):
    batch = clean_video.shape[0]
    device = clean_video.device
    timesteps = torch.randint(0, schedule.steps, (batch,), device=device)
    noise = torch.randn_like(clean_video)
    noisy = schedule.add_noise(clean_video, noise, timesteps)
    predicted_noise = model(noisy, timesteps, prompt_tokens)
    return F.mse_loss(predicted_noise, noise)

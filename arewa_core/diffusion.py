"""Basic DDPM utilities for training and sampling the AREWA AI denoiser."""

import torch
import torch.nn.functional as F


class DiffusionSchedule:
    def __init__(self, steps=100, beta_start=1e-4, beta_end=0.02, device=None):
        if steps < 2:
            raise ValueError("steps must be at least 2")
        self.steps = steps
        self.betas = torch.linspace(beta_start, beta_end, steps, dtype=torch.float32, device=device)
        self.alphas = 1.0 - self.betas
        self.alpha_bars = torch.cumprod(self.alphas, dim=0)

    def add_noise(self, clean, noise, timesteps):
        alpha_bar = self.alpha_bars[timesteps].view(-1, 1, 1, 1, 1)
        return alpha_bar.sqrt() * clean + (1.0 - alpha_bar).sqrt() * noise

    @torch.no_grad()
    def sample(self, model, prompt_tokens, shape, device):
        """Generate a batch by reversing the DDPM process; output is in [-1, 1] approximately."""
        model.eval()
        video = torch.randn(shape, device=device)
        batch = shape[0]
        for index in reversed(range(self.steps)):
            timesteps = torch.full((batch,), index, device=device, dtype=torch.long)
            predicted_noise = model(video, timesteps, prompt_tokens)
            alpha = self.alphas[index]
            alpha_bar = self.alpha_bars[index]
            beta = self.betas[index]
            video = (video - (beta / torch.sqrt(1.0 - alpha_bar)) * predicted_noise) / torch.sqrt(alpha)
            if index > 0:
                previous_bar = self.alpha_bars[index - 1]
                variance = beta * (1.0 - previous_bar) / (1.0 - alpha_bar)
                video = video + variance.sqrt() * torch.randn_like(video)
        return video.clamp(-1.0, 1.0)


def diffusion_loss(model, clean_video, prompt_tokens, schedule):
    batch = clean_video.shape[0]
    device = clean_video.device
    timesteps = torch.randint(0, schedule.steps, (batch,), device=device)
    noise = torch.randn_like(clean_video)
    noisy = schedule.add_noise(clean_video, noise, timesteps)
    predicted_noise = model(noisy, timesteps, prompt_tokens)
    return F.mse_loss(predicted_noise, noise)

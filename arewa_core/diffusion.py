"""DDPM utilities for training and sampling the AREWA AI denoiser."""
import torch
import torch.nn.functional as F


class DiffusionSchedule:
    def __init__(self, steps=100, beta_start=1e-4, beta_end=0.02, device=None):
        if not isinstance(steps, int) or steps < 2:
            raise ValueError("steps must be an integer of at least 2")
        if not (0.0 < beta_start <= beta_end < 1.0):
            raise ValueError("beta values must satisfy 0 < beta_start <= beta_end < 1")
        self.steps = steps
        self.betas = torch.linspace(beta_start, beta_end, steps, dtype=torch.float32, device=device)
        self.alphas = 1.0 - self.betas
        self.alpha_bars = torch.cumprod(self.alphas, dim=0)

    def add_noise(self, clean, noise, timesteps):
        if clean.ndim != 5 or noise.shape != clean.shape:
            raise ValueError("clean and noise must have matching [B, C, T, H, W] shapes")
        if timesteps.ndim != 1 or timesteps.shape[0] != clean.shape[0]:
            raise ValueError("timesteps must have shape [batch]")
        if timesteps.device != self.alpha_bars.device:
            raise ValueError("timesteps and diffusion schedule must be on the same device")
        if torch.any(timesteps < 0) or torch.any(timesteps >= self.steps):
            raise ValueError("timesteps are outside the diffusion schedule")
        alpha_bar = self.alpha_bars[timesteps].view(-1, 1, 1, 1, 1)
        return alpha_bar.sqrt() * clean + (1.0 - alpha_bar).sqrt() * noise

    @torch.no_grad()
    def sample(self, model, prompt_tokens, shape, device):
        """Reverse DDPM sampling; restores the model's original train/eval mode."""
        if len(shape) != 5 or shape[1] != 3 or shape[0] < 1:
            raise ValueError("shape must be [batch, 3, frames, height, width]")
        if prompt_tokens.ndim != 2 or prompt_tokens.shape[0] != shape[0]:
            raise ValueError("prompt_tokens must have shape [batch, sequence]")
        was_training = model.training
        model.eval()
        try:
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
        finally:
            model.train(was_training)


def diffusion_loss(model, clean_video, prompt_tokens, schedule):
    if clean_video.ndim != 5 or clean_video.shape[1] != 3:
        raise ValueError("clean_video must have shape [B, 3, T, H, W]")
    if prompt_tokens.ndim != 2 or prompt_tokens.shape[0] != clean_video.shape[0]:
        raise ValueError("prompt_tokens batch must match clean_video batch")
    batch = clean_video.shape[0]
    device = clean_video.device
    timesteps = torch.randint(0, schedule.steps, (batch,), device=device)
    noise = torch.randn_like(clean_video)
    noisy = schedule.add_noise(clean_video, noise, timesteps)
    predicted_noise = model(noisy, timesteps, prompt_tokens)
    if predicted_noise.shape != noise.shape:
        raise ValueError("model output shape must match the video noise shape")
    return F.mse_loss(predicted_noise, noise)

"""Small 3D-convolutional video denoiser; all weights initialize randomly."""

import torch
from torch import nn


def encode_prompt(texts, max_length=64, vocab_size=256, device=None):
    """Encode UTF-8 bytes as token IDs; this is a baseline, not a language tokenizer."""
    rows = []
    for text in texts:
        values = list(str(text).encode("utf-8")[:max_length])
        values = values + [0] * (max_length - len(values))
        rows.append(values)
    return torch.tensor(rows, dtype=torch.long, device=device).clamp_(0, vocab_size - 1)


class ResidualBlock3D(nn.Module):
    def __init__(self, channels, condition_dim):
        super().__init__()
        self.norm1 = nn.GroupNorm(8, channels)
        self.conv1 = nn.Conv3d(channels, channels, 3, padding=1)
        self.norm2 = nn.GroupNorm(8, channels)
        self.conv2 = nn.Conv3d(channels, channels, 3, padding=1)
        self.condition = nn.Linear(condition_dim, channels * 2)
        self.activation = nn.SiLU()

    def forward(self, x, condition):
        scale, shift = self.condition(condition).chunk(2, dim=1)
        h = self.norm1(x)
        h = h * (1 + scale[:, :, None, None, None]) + shift[:, :, None, None, None]
        h = self.conv1(self.activation(h))
        h = self.conv2(self.activation(self.norm2(h)))
        return x + h


class ArewaVideoDenoiser(nn.Module):
    """Predicts noise in [batch, channels, frames, height, width] video tensors."""

    def __init__(self, base_channels=32, text_vocab_size=256, text_embed_dim=128):
        super().__init__()
        if base_channels % 8 != 0:
            raise ValueError("base_channels must be divisible by 8 for GroupNorm")
        self.text_embedding = nn.Embedding(text_vocab_size, text_embed_dim, padding_idx=0)
        self.time_embedding = nn.Sequential(
            nn.Linear(1, text_embed_dim), nn.SiLU(), nn.Linear(text_embed_dim, text_embed_dim)
        )
        self.condition_projection = nn.Sequential(
            nn.Linear(text_embed_dim * 2, text_embed_dim), nn.SiLU()
        )
        self.input = nn.Conv3d(3, base_channels, 3, padding=1)
        self.block1 = ResidualBlock3D(base_channels, text_embed_dim)
        self.block2 = ResidualBlock3D(base_channels, text_embed_dim)
        self.output_norm = nn.GroupNorm(8, base_channels)
        self.output = nn.Conv3d(base_channels, 3, 3, padding=1)

    def forward(self, noisy_video, timesteps, prompt_tokens):
        if noisy_video.ndim != 5 or noisy_video.shape[1] != 3:
            raise ValueError("noisy_video must have shape [B, 3, T, H, W]")
        text = self.text_embedding(prompt_tokens)
        mask = (prompt_tokens != 0).unsqueeze(-1)
        text = (text * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1)
        time = self.time_embedding(timesteps.float().view(-1, 1))
        condition = self.condition_projection(torch.cat([text, time], dim=1))
        x = self.input(noisy_video)
        x = self.block1(x, condition)
        x = self.block2(x, condition)
        return self.output(torch.nn.functional.silu(self.output_norm(x)))

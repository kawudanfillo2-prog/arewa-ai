"""From-scratch video denoiser with a trainable byte-level Transformer text encoder."""
import torch
from torch import nn


def encode_prompt(texts, max_length=64, vocab_size=257, device=None):
    """Encode UTF-8 bytes as IDs; 0 is padding and bytes map to IDs 1..256.

    vocab_size must therefore be at least 257. This deterministic tokenizer has
    no learned/pretrained vocabulary; its Transformer encoder is trained jointly.
    """
    if vocab_size < 257:
        raise ValueError("vocab_size must be at least 257 (padding + 256 byte values)")
    if not isinstance(max_length, int) or max_length < 1:
        raise ValueError("max_length must be a positive integer")
    rows = []
    for text in texts:
        values = [byte + 1 for byte in str(text).encode("utf-8")[:max_length]]
        # Empty prompts are represented by an all-padding row. The encoder
        # handles these rows explicitly so attention never receives an
        # all-masked sequence.
        rows.append(values + [0] * (max_length - len(values)))
    return torch.tensor(rows, dtype=torch.long, device=device)


class ByteTextEncoder(nn.Module):
    """Small randomly initialized Transformer encoder over UTF-8 byte tokens."""
    def __init__(self, vocab_size=257, embed_dim=128, max_length=128,
                 layers=2, heads=4, dropout=0.1):
        super().__init__()
        if embed_dim % heads:
            raise ValueError("embed_dim must be divisible by heads")
        self.max_length = max_length
        self.token_embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.position_embedding = nn.Parameter(torch.empty(1, max_length, embed_dim))
        nn.init.normal_(self.position_embedding, mean=0.0, std=0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=embed_dim, nhead=heads, dim_feedforward=embed_dim * 4,
            dropout=dropout, activation="gelu", batch_first=True, norm_first=True
        )
        self.transformer = nn.TransformerEncoder(layer, num_layers=layers)
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, token_ids):
        if token_ids.ndim != 2:
            raise ValueError("token_ids must have shape [batch, sequence]")
        if token_ids.shape[1] > self.max_length:
            raise ValueError(f"prompt length exceeds configured maximum {self.max_length}")
        padding_mask = token_ids.eq(0)
        # Transformer attention can produce NaNs when every token in a row is
        # masked. Temporarily expose position 0 for empty rows, then exclude it
        # from pooling so the resulting prompt embedding is exactly zero.
        attention_mask = padding_mask.clone()
        empty_rows = padding_mask.all(dim=1)
        if empty_rows.any():
            attention_mask[empty_rows, 0] = False
        x = self.token_embedding(token_ids) + self.position_embedding[:, :token_ids.shape[1]]
        x = self.transformer(x, src_key_padding_mask=attention_mask)
        x = self.norm(x)
        valid = (~padding_mask).unsqueeze(-1)
        return (x * valid).sum(dim=1) / valid.sum(dim=1).clamp_min(1)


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


class TemporalAttention3D(nn.Module):
    """Attend across frames independently at each spatial location."""
    def __init__(self, channels, heads=4):
        super().__init__()
        if channels % heads:
            raise ValueError("channels must be divisible by temporal attention heads")
        self.norm = nn.LayerNorm(channels)
        self.attention = nn.MultiheadAttention(channels, heads, batch_first=True)

    def forward(self, x):
        batch, channels, frames, height, width = x.shape
        sequence = x.permute(0, 3, 4, 2, 1).reshape(batch * height * width, frames, channels)
        normalized = self.norm(sequence)
        attended, _ = self.attention(normalized, normalized, normalized, need_weights=False)
        sequence = sequence + attended
        return sequence.reshape(batch, height, width, frames, channels).permute(0, 4, 3, 1, 2).contiguous()


class ArewaVideoDenoiser(nn.Module):
    """Predict noise in [B, 3, T, H, W] video tensors."""
    def __init__(self, base_channels=32, text_vocab_size=257, text_embed_dim=128,
                 temporal_heads=4, max_text_length=128, text_layers=2, text_heads=4):
        super().__init__()
        if base_channels % 8 != 0:
            raise ValueError("base_channels must be divisible by 8 for GroupNorm")
        self.text_encoder = ByteTextEncoder(
            text_vocab_size, text_embed_dim, max_text_length, text_layers, text_heads
        )
        self.time_embedding = nn.Sequential(
            nn.Linear(1, text_embed_dim), nn.SiLU(), nn.Linear(text_embed_dim, text_embed_dim)
        )
        self.condition_projection = nn.Sequential(
            nn.Linear(text_embed_dim * 2, text_embed_dim), nn.SiLU()
        )
        self.input = nn.Conv3d(3, base_channels, 3, padding=1)
        self.block1 = ResidualBlock3D(base_channels, text_embed_dim)
        self.temporal_attention = TemporalAttention3D(base_channels, temporal_heads)
        self.block2 = ResidualBlock3D(base_channels, text_embed_dim)
        self.output_norm = nn.GroupNorm(8, base_channels)
        self.output = nn.Conv3d(base_channels, 3, 3, padding=1)

    def forward(self, noisy_video, timesteps, prompt_tokens):
        if noisy_video.ndim != 5 or noisy_video.shape[1] != 3:
            raise ValueError("noisy_video must have shape [B, 3, T, H, W]")
        text = self.text_encoder(prompt_tokens)
        time = self.time_embedding(timesteps.float().view(-1, 1))
        condition = self.condition_projection(torch.cat([text, time], dim=1))
        x = self.input(noisy_video)
        x = self.block1(x, condition)
        x = self.temporal_attention(x)
        x = self.block2(x, condition)
        return self.output(torch.nn.functional.silu(self.output_norm(x)))

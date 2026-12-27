import pytest
import torch

from arewa_core.diffusion import DiffusionSchedule, diffusion_loss
from arewa_core.model import ArewaVideoDenoiser, TemporalAttention3D, encode_prompt


def test_denoiser_output_shape():
    model = ArewaVideoDenoiser(base_channels=16, text_vocab_size=257, text_embed_dim=32,
                               max_text_length=16, text_layers=1, text_heads=4)
    video = torch.randn(2, 3, 4, 16, 16)
    tokens = encode_prompt(["test clip", "another clip"], max_length=16)
    steps = torch.tensor([1, 3])
    assert model(video, steps, tokens).shape == video.shape


def test_diffusion_loss_is_finite():
    model = ArewaVideoDenoiser(base_channels=16, text_vocab_size=257, text_embed_dim=32,
                               max_text_length=16, text_layers=1, text_heads=4)
    video = torch.randn(2, 3, 4, 16, 16)
    tokens = encode_prompt(["test", "video"], max_length=16)
    schedule = DiffusionSchedule(steps=10)
    loss = diffusion_loss(model, video, tokens, schedule)
    assert torch.isfinite(loss)


def test_temporal_attention_preserves_shape_and_gradients():
    module = TemporalAttention3D(channels=16, heads=4)
    video = torch.randn(2, 16, 3, 5, 5, requires_grad=True)
    result = module(video)
    assert result.shape == video.shape
    result.mean().backward()
    assert video.grad is not None
    assert torch.isfinite(video.grad).all()


def test_temporal_attention_rejects_incompatible_heads():
    with pytest.raises(ValueError):
        TemporalAttention3D(channels=16, heads=3)


def test_encode_prompt_maps_empty_prompt_to_padding():
    tokens = encode_prompt([""], max_length=8)
    assert tokens.shape == (1, 8)
    assert tokens.eq(0).all()


def test_encode_prompt_rejects_invalid_max_length():
    with pytest.raises(ValueError, match="positive integer"):
        encode_prompt(["hello"], max_length=0)

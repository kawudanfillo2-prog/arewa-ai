import torch

from arewa_core.diffusion import DiffusionSchedule, diffusion_loss
from arewa_core.model import ArewaVideoDenoiser, encode_prompt


def test_denoiser_output_shape():
    model = ArewaVideoDenoiser(base_channels=16, text_vocab_size=256, text_embed_dim=32)
    video = torch.randn(2, 3, 4, 16, 16)
    tokens = encode_prompt(["test clip", "another clip"], max_length=12)
    steps = torch.tensor([1, 3])
    assert model(video, steps, tokens).shape == video.shape


def test_diffusion_loss_is_finite():
    model = ArewaVideoDenoiser(base_channels=16, text_vocab_size=256, text_embed_dim=32)
    video = torch.randn(2, 3, 4, 16, 16)
    tokens = encode_prompt(["test", "video"], max_length=12)
    schedule = DiffusionSchedule(steps=10)
    loss = diffusion_loss(model, video, tokens, schedule)
    assert torch.isfinite(loss)

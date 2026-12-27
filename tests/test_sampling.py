import torch

from arewa_core.diffusion import DiffusionSchedule
from arewa_core.model import ArewaVideoDenoiser, encode_prompt


def test_reverse_sampling_shape_and_range():
    model = ArewaVideoDenoiser(base_channels=16, text_vocab_size=257, text_embed_dim=32)
    tokens = encode_prompt(["test"], max_length=12, vocab_size=257)
    schedule = DiffusionSchedule(steps=4)
    sample = schedule.sample(model, tokens, (1, 3, 2, 8, 8), torch.device("cpu"))
    assert sample.shape == (1, 3, 2, 8, 8)
    assert torch.isfinite(sample).all()
    assert sample.min() >= -1.0 and sample.max() <= 1.0

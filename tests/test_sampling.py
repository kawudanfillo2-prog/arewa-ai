import pytest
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
    assert model.training is True


def test_sampling_preserves_eval_mode():
    model = ArewaVideoDenoiser(base_channels=16, text_vocab_size=257, text_embed_dim=32)
    model.eval()
    tokens = encode_prompt(["test"], max_length=12, vocab_size=257)
    DiffusionSchedule(steps=2).sample(model, tokens, (1, 3, 2, 8, 8), torch.device("cpu"))
    assert model.training is False


def test_schedule_rejects_invalid_beta_range():
    with pytest.raises(ValueError, match="beta values"):
        DiffusionSchedule(steps=4, beta_start=0.02, beta_end=1.0)


def test_schedule_rejects_invalid_steps():
    with pytest.raises(ValueError, match="integer of at least 2"):
        DiffusionSchedule(steps=1)

import torch
from arewa_core.model import ArewaVideoDenoiser, ByteTextEncoder, encode_prompt


def test_byte_tokenizer_handles_unicode_and_padding():
    ids = encode_prompt(["Hausa 🌍", ""], max_length=24, vocab_size=257)
    assert ids.shape == (2, 24)
    assert ids.min().item() >= 0
    assert ids.max().item() <= 256
    assert ids[1].eq(0).all()


def test_byte_tokenizer_rejects_too_small_vocabulary():
    try:
        encode_prompt(["hello"], vocab_size=256)
    except ValueError:
        return
    raise AssertionError("expected vocabulary size validation")


def test_text_encoder_output_and_gradients():
    encoder = ByteTextEncoder(vocab_size=257, embed_dim=32, max_length=16, layers=1, heads=4)
    tokens = encode_prompt(["a person walks", "snow"], max_length=16, vocab_size=257)
    result = encoder(tokens)
    assert result.shape == (2, 32)
    result.square().mean().backward()
    assert encoder.token_embedding.weight.grad is not None


def test_empty_prompt_has_finite_encoding():
    encoder = ByteTextEncoder(vocab_size=257, embed_dim=32, max_length=8, layers=1, heads=4)
    tokens = encode_prompt([""], max_length=8, vocab_size=257)
    assert torch.isfinite(encoder(tokens)).all()


def test_video_model_uses_trainable_text_encoder():
    model = ArewaVideoDenoiser(base_channels=16, text_vocab_size=257, text_embed_dim=32,
                              max_text_length=16, text_layers=1, text_heads=4)
    video = torch.randn(2, 3, 2, 8, 8)
    tokens = encode_prompt(["a man walking", "a car moving"], 16, 257)
    out = model(video, torch.tensor([1, 2]), tokens)
    assert out.shape == video.shape

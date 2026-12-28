from tools.foundation_preflight import check_config


def valid_config():
    return {
        "stage": "foundation",
        "image_size": 64,
        "num_frames": 8,
        "batch_size": 1,
        "epochs": 2,
        "learning_rate": 1e-4,
        "num_diffusion_steps": 100,
        "base_channels": 32,
        "text_vocab_size": 257,
        "text_embed_dim": 128,
        "text_layers": 2,
        "text_heads": 4,
        "max_text_length": 128,
        "gradient_accumulation_steps": 4,
    }


def test_valid_foundation_config_has_no_problems():
    assert check_config(valid_config()) == []


def test_non_object_config_returns_actionable_error():
    assert check_config([]) == ["config must be a JSON object"]


def test_string_numeric_values_are_reported_without_crashing():
    config = valid_config()
    config["image_size"] = "64"
    config["text_vocab_size"] = "257"

    problems = check_config(config)

    assert "image_size must be a positive number" in problems
    assert "text_vocab_size must be an integer >= 257 for UTF-8 byte tokenization" in problems


def test_fractional_frame_count_is_rejected():
    config = valid_config()
    config["num_frames"] = 8.5

    assert "num_frames must be an integer" in check_config(config)


def test_boolean_numeric_values_are_rejected():
    config = valid_config()
    config["base_channels"] = True

    assert "base_channels must be a positive number" in check_config(config)

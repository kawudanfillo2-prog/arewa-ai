import random

import numpy as np
import torch

from training.checkpointing import load_checkpoint, save_checkpoint


def test_checkpoint_round_trip(tmp_path):
    torch.manual_seed(7)
    model = torch.nn.Linear(3, 2)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    inputs = torch.randn(4, 3)
    model(inputs).sum().backward()
    optimizer.step()
    expected = {key: value.detach().clone() for key, value in model.state_dict().items()}

    path = tmp_path / "checkpoint.pt"
    save_checkpoint(path, model, optimizer, 12, {"seed": 7})

    expected_python = random.random()
    expected_numpy = np.random.random()
    expected_torch = torch.rand(3)

    random.seed(999)
    np.random.seed(999)
    torch.manual_seed(999)
    restored_model = torch.nn.Linear(3, 2)
    restored_optimizer = torch.optim.AdamW(restored_model.parameters(), lr=1e-3)
    step = load_checkpoint(path, restored_model, restored_optimizer, torch.device("cpu"))

    assert step == 12
    for key, value in restored_model.state_dict().items():
        assert torch.equal(value, expected[key])
    assert random.random() == expected_python
    assert np.random.random() == expected_numpy
    assert torch.equal(torch.rand(3), expected_torch)


def test_checkpoint_rejects_incomplete_file(tmp_path):
    path = tmp_path / "bad.pt"
    torch.save({"model": {}}, path)
    model = torch.nn.Linear(2, 2)
    optimizer = torch.optim.AdamW(model.parameters())
    try:
        load_checkpoint(path, model, optimizer, torch.device("cpu"))
    except ValueError as exc:
        assert "must contain" in str(exc)
    else:
        raise AssertionError("Expected incomplete checkpoint to be rejected")

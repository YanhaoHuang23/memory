import copy

import pytest
import torch

from memory import EmT_OnlineTokenMemory, OnlineTokenMemoryFAN


@pytest.fixture(autouse=True)
def deterministic_cpu():
    torch.set_num_threads(1)
    torch.manual_seed(42)


def bank():
    return OnlineTokenMemoryFAN(dim=8, mem_size=4, write_tau=-1.0)


def test_persistent_bank_capacity_and_backward():
    memory = bank()
    for _ in range(3):
        x = torch.randn(2, 5, 8, requires_grad=True)
        output = memory(x, mem_update=True)
        output.square().mean().backward()
        assert torch.isfinite(x.grad).all()
        assert memory.mem_len.item() == 4
    assert memory._write_clock.item() >= 4


def test_eval_requires_explicit_write_freeze_and_all_buffers_stay_fixed():
    memory = bank().eval()
    x = torch.randn(2, 3, 8)
    with torch.no_grad():
        memory(x, mem_update=True)
    assert memory.mem_len.item() > 0
    before = {name: value.clone() for name, value in memory.named_buffers()}
    with torch.no_grad():
        memory(x, mem_update=False)
    assert all(torch.equal(before[name], value) for name, value in memory.named_buffers())


def test_reset_removes_previous_fold_and_matches_fresh_bank():
    memory = bank()
    clean_state = copy.deepcopy(memory.state_dict())
    memory(torch.randn(2, 5, 8), mem_update=True)
    memory.reset()
    for name, value in memory.state_dict().items():
        torch.testing.assert_close(value, clean_state[name])
    assert not memory._ema_initialized.item()


def make_model():
    return EmT_OnlineTokenMemory(
        num_chan=4, num_feature=3, num_class=2, hidden_graph=8,
        layers_graph=(1, 1), layers_transformer=1, num_head=2,
        dim_head=4, dropout=0.0, mem_size=4, mem_write_tau=-1.0,
    )


def test_disk_checkpoint_restores_predictions_and_memory(tmp_path):
    model = make_model()
    x = torch.randn(2, 3, 4, 3)
    model(x, mem_update=True).sum().backward()
    model.eval()
    with torch.no_grad():
        expected = model(x, mem_update=False)
    path = tmp_path / 'checkpoint.pt'
    torch.save(model.state_dict(), path)
    restored = make_model().eval()
    restored.load_state_dict(torch.load(path, map_location='cpu', weights_only=True))
    assert restored.memory.mem_len.item() == model.memory.mem_len.item() > 0
    with torch.no_grad():
        torch.testing.assert_close(restored(x, mem_update=False), expected)

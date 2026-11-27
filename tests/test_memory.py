import copy

import pytest
import torch

from memory import OnlineTokenMemoryFAN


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



def test_disk_checkpoint_restores_output_and_memory(tmp_path):
    memory = bank()
    tokens = torch.randn(2, 3, 8)
    memory(tokens, mem_update=True)
    with torch.no_grad():
        expected = memory(tokens, mem_update=False)
    path = tmp_path / "memory.pt"
    torch.save(memory.state_dict(), path)
    restored = bank()
    restored.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    assert restored.mem_len.item() == memory.mem_len.item() > 0
    with torch.no_grad():
        torch.testing.assert_close(restored(tokens, mem_update=False), expected)


def test_memory_integrates_with_encoder_and_head():
    encoder = torch.nn.Linear(6, 8)
    memory = bank()
    head = torch.nn.Linear(8, 2)
    logits = head(memory(encoder(torch.randn(2, 3, 6)), mem_update=True)).mean(dim=1)
    loss = torch.nn.functional.cross_entropy(logits, torch.tensor([0, 1]))
    loss.backward()
    for layer in (encoder, head, memory.fuse):
        gradients = [p.grad for p in layer.parameters() if p.grad is not None]
        assert gradients and all(torch.isfinite(g).all() for g in gradients)


def test_balanced_metadata_and_transition_state_freeze():
    memory = OnlineTokenMemoryFAN(
        dim=8, mem_size=8, write_tau=-1.0, n_classes=2,
        class_balanced=True, subject_balanced=True, site_balanced=True,
        transition_write=True,
    )
    x = torch.randn(2, 4, 8)
    metadata = dict(write_labels=torch.tensor([0, 1]), subject_ids=torch.tensor([3, 4]),
                    site_ids=torch.tensor([1, 2]), write_confidence=torch.tensor([0.8, 0.9]))
    memory(x, mem_update=True, **metadata)
    assert memory._ema_initialized.item()
    assert (memory.mem_y[:memory.mem_len] >= 0).all()
    before = {name: value.clone() for name, value in memory.named_buffers()}
    memory(x, mem_update=False, **metadata)
    assert all(torch.equal(before[name], value) for name, value in memory.named_buffers())
    memory.reset()
    assert not memory._ema_initialized.item() and memory.mem_len.item() == 0

"""Minimal synthetic-token example. Run: python example.py"""
import torch
from memory import OnlineTokenMemoryFAN


def main():
    torch.manual_seed(7)
    torch.set_num_threads(1)
    memory = OnlineTokenMemoryFAN(dim=16, mem_size=8, mem_topk=4)
    memory.reset()
    tokens = torch.randn(2, 5, 16, requires_grad=True)
    output = memory(tokens, mem_update=True)
    output.square().mean().backward()
    assert tokens.grad is not None and torch.isfinite(tokens.grad).all()

    memory.eval()
    before = {name: value.clone() for name, value in memory.named_buffers()}
    with torch.no_grad():
        prediction = memory(tokens.detach(), mem_update=False)
    assert all(torch.equal(before[name], value) for name, value in memory.named_buffers())
    print(f"Output shape: {tuple(prediction.shape)}")
    print(f"Memory: {memory.memory_summary()}")
    print("OK: backward and frozen reads")


if __name__ == "__main__":
    main()

"""Run a CPU train/read-only/checkpoint round trip on synthetic EEG features."""
import copy
import torch
from memory import EmT_OnlineTokenMemory


def build_model():
    return EmT_OnlineTokenMemory(
        num_chan=4, num_feature=3, num_class=2, hidden_graph=8,
        layers_graph=(1, 1), layers_transformer=1, num_head=2,
        dim_head=4, dropout=0.0, mem_size=8, mem_write_tau=-1.0,
    )


def main():
    torch.set_num_threads(1)
    torch.manual_seed(7)
    model = build_model().cpu()
    model.reset_memory()
    x = torch.randn(2, 3, 4, 3)
    model.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss = torch.nn.functional.cross_entropy(model(x, mem_update=True), torch.tensor([0, 1]))
    loss.backward()
    optimizer.step()
    assert model.memory.mem_len.item() > 0
    model.eval()
    before = {name: value.clone() for name, value in model.named_buffers()}
    with torch.no_grad():
        prediction = model(x, mem_update=False)
    assert all(torch.equal(before[name], value) for name, value in model.named_buffers())
    restored = build_model().eval()
    restored.load_state_dict(copy.deepcopy(model.state_dict()))
    with torch.no_grad():
        torch.testing.assert_close(prediction, restored(x, mem_update=False))
    print(f"OK: CPU backward, frozen reads, checkpoint round trip; output={tuple(prediction.shape)}")


if __name__ == "__main__":
    main()

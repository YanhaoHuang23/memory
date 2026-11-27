# Memory

可嵌入 PyTorch 模型的持久化在线 Token Memory。训练时写入，验证和推理时只读。
本仓库只保留记忆模块，不包含 EmT 骨干、数据集训练、预处理或实验分析脚本。

核心功能：周期性 FAN key、相似度检索、门控残差融合，以及基于新颖性与重要性的记忆写入。

## 安装

需要 Python 3.10+。运行时只依赖 PyTorch。

```bash
python -m pip install -e .
python example.py
```

## 使用

输入和输出形状均为 `(batch, sequence, dim)`，可以接在任意输出这种 token 表征的编码器之后。

```python
import torch
from memory import OnlineTokenMemoryFAN

memory = OnlineTokenMemoryFAN(dim=64, mem_size=128, mem_topk=8)
memory.reset()  # 每个独立训练任务或 fold 开始时调用

tokens = torch.randn(4, 20, 64)
output = memory(tokens, mem_update=True)  # 训练：读取并写入
output.square().mean().backward()

memory.eval()
with torch.no_grad():
    output = memory(tokens, mem_update=False)  # 验证/推理：只读
```

`eval()` 或 `torch.no_grad()` 不会自动禁止写入，必须显式传入 `mem_update=False`。
记忆跨 batch 保留；仅在独立任务或 fold 边界重置。
模块与输入应位于相同设备，例如 `memory.to(device)`。

## 参数

| 参数 | 默认值 | 作用 |
| --- | --- | --- |
| `dim` | 必填 | Token 维度，使用至少 3 的整数 |
| `mem_size` | 128 | 记忆容量 |
| `mem_topk` | `None` | 检索数量，`None` 使用全部有效槽位 |
| `lam` | 0.6 | 写入分数中新颖性的权重 |
| `write_tau` | 0.25 | 写入阈值；实现保留每次调用首个时间步的特殊写入规则 |
| `read_sim_tau` | 0.30 | 读取相似度阈值 |
| `importance_mode` | `"delta"` | Token 差分重要性，或使用 `"energy"` |
| `importance_norm` | `"batch"` | 重要性归一化，另支持 `"raw"`、`"log"` |

还保留原实现中的可选类别/受试者/站点均衡写入与 transition write，默认关闭。
`write_labels`、`subject_ids`、`site_ids` 和 `write_confidence` 是每个 batch 样本对应的可选元数据。
查看 `memory/core.py` 的构造函数和 `forward()` 获取完整参数。

## 保存与加载

```python
torch.save(memory.state_dict(), "memory.pt")
restored = OnlineTokenMemoryFAN(dim=64, mem_size=128, mem_topk=8)
restored.load_state_dict(torch.load("memory.pt", map_location="cpu", weights_only=True))
```

构造参数需要自行记录并保持一致；`state_dict()` 保存可训练参数及持久化记忆槽位。
可选 transition write 使用的 EMA 上下文不包含在 `state_dict()` 中，因此不能据此保证精确续训。
旧完整 EmT 模型 checkpoint 的 `memory.*` 子键需去掉前缀后再加载到独立模块。

## 文件

```text
memory/
  core.py          # 唯一核心实现
  __init__.py      # 公共导出
example.py         # 合成 token 的最小示例
tests/            # 记忆状态和反向传播检查
pyproject.toml     # 安装及依赖配置
```

## 验证

```bash
python -m pip install -e ".[dev]"
python -m pytest -q
```

测试覆盖记忆容量、跨调用保留、冻结读取、重置、checkpoint 和接入其他 PyTorch 层后的反向传播。
当前版本将原实现的三个核心类独立提取，未修改记忆算法。未在此版本中重新运行数据集实验，
也不提供性能提升或基准结果主张。

## 许可

保留原工作目录随附的 [CBCR 非商业许可](LICENSE) 和 [来源说明](THIRD_PARTY_NOTICES.md)。
移除实验与 EmT 骨干文件并不在本次整理中自动变更许可。

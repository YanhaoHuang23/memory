# NeuroMem：EEG 在线 Token Memory

本仓库将 EmT 图 Transformer 与持久化 token memory 结合：使用周期性 FAN key 检索，
通过门控残差融合历史 token，并依据新颖性与重要性更新记忆。

训练阶段写入，验证和测试阶段只读；每个独立 fold 开始时重置记忆。

## 安装和验证

在仓库根目录执行，建议 Python 3.10 或更新版本：

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev,analysis]"
python -m examples.smoke_test
python -m pytest -q
```

请根据设备安装适合的 PyTorch。演示使用合成数据，可在 CPU 上运行。
完整训练需要自行申请和准备数据集。

## 内容

- 当前 Memory 模型、EmT 基线、用于历史复现的独立旧版模型。
- DREAMER、DEAP、SEED 系列训练，以及 SEED-VIG 分类和回归。
- DREAMER、DEAP 预处理，跨会话和少样本实验入口。
- 安装配置、测试、GitHub Actions、数据与复现文档。

数据、权重、训练日志、论文草稿、演示材料和重复脚本已从发布内容移出。
相同内容的三个 SEED 训练脚本合并为 `seed_family_trainer.py`。
原始文件保存在仓库外的本地备份中，不包含在发布包里。

## 使用注意

`model.eval()` 不会自动冻结记忆。验证和测试必须传入 `mem_update=False`，
或调用 `model.set_mem_update(False)`。使用完整的 `state_dict()` 保存模型及持久化记忆。
每折重置，不要每批重置。可选 transition-write 的 EMA 上下文不随 checkpoint 保存。

该版本没有重新运行完整数据集训练，也不宣称 Memory 已被证明优于基线。
请查看 [数据格式](docs/DATASETS.md)、[实验入口](docs/EXPERIMENTS.md)、
[复现边界](docs/REPRODUCIBILITY.md) 和 [验证记录](docs/VALIDATION.md)。

## 许可与 GitHub 上传

已有 EmT 代码采用 [CBCR License 1.0](LICENSE)，限制商业使用。
本发布保留原始许可，属于可公开源码的研究仓库，不能直接宣称为 MIT/Apache 等宽松开源仓库。
如需允许商业使用，必须先解决相关代码的授权。

查看 [来源说明](THIRD_PARTY_NOTICES.md) 与 [上传指南](docs/PUBLISHING.md)。

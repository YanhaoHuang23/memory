# 来源与许可

本仓库的 `memory/core.py` 从原工作目录的 `EmT_online_memory.py` 中提取
`FANKeyEncoder`、`GatedResidualFuse` 和 `OnlineTokenMemoryFAN` 三个类。
保留原类名、构造参数、记忆读写行为及 state_dict 键。

完整 EmT 骨干、旧版模型和数据集实验代码已从当前发布文件移除。
原工作目录随附的 CBCR License 1.0 在此次提取中继续保留；本次整理不宣称
新增 MIT/Apache 授权，也不对独立记忆模块的原创权属作额外认定。

原 EmT 来源：Yi Ding et al., “EmT: A Novel Transformer for Generalized
Cross-subject EEG Emotion Recognition”, IEEE TNNLS,
DOI: 10.1109/TNNLS.2025.3552603。
随附许可的版权声明：Copyright 2022 Centre for Brain Computing Research (CBCR)。

PyTorch 单独安装并遵守其自身许可。

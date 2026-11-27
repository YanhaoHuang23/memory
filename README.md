# NeuroMem: EEG Online Token Memory

Persistent token memory for EmT graph-transformer EEG models. Tokens are read
through periodic FAN keys, fused through a residual gate, and written online
using novelty and importance scores. The bank persists across batches inside a
training fold and is frozen during validation and testing.

This repository contains research code, dataset preparation tools, baseline
runners, and legacy reproduction protocols. It does not include datasets,
pretrained weights, private research materials, or historical experiment outputs.

**License:** the EmT-derived code is distributed under the included
[CBCR License 1.0](LICENSE), which permits non-commercial use and redistribution.
This is a source-available research release with a non-commercial restriction;
it is not an OSI-style permissive open-source release. See [attribution](THIRD_PARTY_NOTICES.md).

[中文说明](README.zh-CN.md) · [Data formats](docs/DATASETS.md) ·
[Experiments](docs/EXPERIMENTS.md) · [Validation](docs/VALIDATION.md)

## Installation

Use Python 3.10 or newer. Install a PyTorch build suitable for your machine,
then install from the repository root:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[dev,analysis]"
python -m examples.smoke_test
python -m pytest -q
```

CPU is sufficient for the synthetic example and tests. Full dataset experiments
may require a GPU and substantially more time. The initial release was checked
with Python 3.10.19, PyTorch 2.2.2, NumPy 1.23.5, SciPy 1.14.1,
scikit-learn 1.6.0, and einops 0.8.0; these are validation versions, not a full compatibility matrix.

## Minimal use

```python
import torch
from memory import EmT_OnlineTokenMemory

model = EmT_OnlineTokenMemory(num_chan=14, num_feature=4, num_class=2, mem_size=32)
model.reset_memory()  # once at the start of every independent fold
x = torch.randn(2, 20, 14, 4)  # batch, sequence, EEG channels, band features
model.train()
logits = model(x, mem_update=True)
logits.sum().backward()

model.eval()
with torch.no_grad():
    predictions = model(x, mem_update=False)
```

`model.eval()` and `torch.no_grad()` do **not** switch off memory writes.
Always pass `mem_update=False` during validation and testing, or call
`model.set_mem_update(False)`. Save and restore the entire `state_dict()` to
retain the learned parameters and persistent bank. Reset memory between folds,
not between batches. Optional transition-write EMA context is non-persistent;
resuming its training dynamics exactly requires additional handling.

## Repository layout

| Location | Purpose |
| --- | --- |
| `memory/` | Public model and standalone memory API |
| `EmT_online_memory.py` | Current memory model implementation |
| `EmT.py` | EmT comparison backbone |
| `EmT_online_memory_old.py` | Distinct legacy implementation needed for reproduction |
| `*_loso.py`, `seed_family_trainer.py` | Dataset training entry points |
| `seedvig_experiment.py` | Vigilance regression and fatigue classification |
| `preprocessing/` | DREAMER and DEAP feature preparation |
| `docs/` | Data contracts, protocols, provenance, validation, and publishing |
| `examples/`, `tests/` | Synthetic demo and correctness checks |

Research runners remain at the repository root so their imports remain explicit
and existing script invocations stay simple. Run commands from this directory.

## Running experiments

Obtain each dataset separately under its own access terms, then follow
[DATASETS.md](docs/DATASETS.md). For example:

```bash
python -m preprocessing.prepare_dreamer_features \
  --mat_path data/DREAMER/DREAMER.mat \
  --out_dir data/DREAMER/DREAMER_pre/valence --label_mode valence

mkdir -p runs
python dreamer_online_loso.py \
  --data_dir data/DREAMER/DREAMER_pre/valence \
  --memory_impl current --no_train_shuffle --save_name runs/dreamer_memory.json

python seedvig_experiment.py --mode single --method memory \
  --task regression --protocol forward_temporal \
  --base_dir data/SEED-VIG --cuda_device 0 \
  --save_name runs/seedvig_memory.json
```

See [EXPERIMENTS.md](docs/EXPERIMENTS.md) for other datasets, baselines, and legacy
protocols. No performance improvement is claimed by this cleanup release.
Historical runs used differing protocols; retaining the code does not establish
fair comparisons or reproduce historical results. Full training has not been
rerun for this release. See [REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md).

## Attribution and contributions

EmT: Yi Ding et al., *EmT: A Novel Transformer for Generalized Cross-subject EEG
Emotion Recognition*, IEEE TNNLS, DOI: 10.1109/TNNLS.2025.3552603.
The original attribution and license are preserved in this repository. No new
paper DOI, author list, or publication status is asserted for NeuroMem.

Read [CONTRIBUTING.md](CONTRIBUTING.md) before submitting changes. To upload this
release to your own GitHub repository, follow [PUBLISHING.md](docs/PUBLISHING.md).

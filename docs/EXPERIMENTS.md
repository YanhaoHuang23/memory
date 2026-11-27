# Experiment entry points

Run from the repository root; use `--help` to inspect every supported argument.
Create `runs/` before providing output paths. Defaults use repository-relative
`data/` paths and do not depend on the original author's machine.

| Task | Memory | Baseline |
| --- | --- | --- |
| DREAMER valence | `dreamer_online_loso.py` | `binary_emt_loso.py` |
| DREAMER arousal | `dreamer_online_arousal_loso.py` | `binary_emt_loso.py` |
| DREAMER dominance | `dreamer_online_dominance_loso.py` | `binary_emt_loso.py` |
| DEAP valence/arousal | `deap_online_loso.py` / `deap_online_loso_arousal.py` | `binary_emt_loso.py` |
| SEED family search | `seed_family_trainer.py` | `emt_seed_family_trainer.py` |
| SEED legacy fixed configuration | `run_seed_fixed_legacy_metrics.py` | `seed_original_emt_legacy_protocol.py` |
| SEED cross-session | `run_seed_cross_session_fixed32.py --mode memory` | same runner, `--mode original` |
| SEED few-shot | `run_seed_fewshot_personalization.py` | paired in the runner |
| DREAMER current few-shot | `dreamer_fewshot_current.py` | paired in the runner |
| SEED-VIG | `seedvig_experiment.py --method memory` | same runner, `--method emt` |
| SEED-VIG standard baselines | — | `seedvig_standard_baselines.py` |

The `old` implementation is materially different from `current`, so it is
retained. The fixed legacy runner uses `old`; DREAMER memory runners default
to `current`. Do not merge their results as one model configuration.

## Binary baseline example

```bash
mkdir -p runs
python binary_emt_loso.py --dataset DREAMER --dimension valence \
  --data_dir data/DREAMER/DREAMER_pre/valence --seq_len 20 --stride 10 \
  --epochs 50 --cuda_device 0 --save_name runs/dreamer_emt.json
```

Match data order, seeds, epochs, split, class weighting, and selection metric
to the memory runner before comparing the two results. The SEED search runner
has a large search space; it is not a quick-start command or a smoke test.

## Cross-session without the multi-GPU controller

```bash
python run_seed_cross_session_fixed32.py --mode memory --dataset SEED \
  --base_dir data/SEED/DE --memory_impl current --cuda_device 0 \
  --save_name runs/seed_cross_session_memory.json
```

Some research controller modes still have multi-GPU scheduling assumptions.
Prefer the explicit single/memory/original modes on one GPU. Inspect `--help`
and dry-run commands before scheduling a large run.

## Analysis

`paired_single_seed_statistics.py` and `summarize_seed_cross_session_results.py`
process locally generated results. `plot_seedvig_figures.py` and DREAMER
retrieval/masking scripts additionally require the `analysis` dependency extra.
`analyze_seedvig_csft_loso.py` analyzes cross-subject forward-temporal results.
These tools do not ship historical inputs; provide paths to your own outputs.

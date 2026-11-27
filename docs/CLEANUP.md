# Cleanup scope

The supplied directory contained approximately 2.2 GB of mixed research files.
The release retains the current token-memory model, the distinct old memory
implementation still imported by reproduction runners, the EmT backbone,
self-contained EEG runners, and two argparse-based preprocessing tools.

Removed from the publishable tree: datasets, checkpoints, run histories,
logs, bytecode caches, duplicate backups, paper drafts, bibliography working
files, presentation assets, submission strategy materials, upstream dataset
copies, one-off figure builders, and runners requiring absent external model
repositories. These were preserved in a private local archive before removal.

Three byte-identical files (`EmT_online_memory_seed.py`,
`EmT_online_memory_seed_modified.py`, `online_memory_seed.py`) are represented by
one canonical `seed_family_trainer.py`; retained imports were updated.
`online_memory.py` is an alternate older variant used by excluded clinical
scripts and is archived. The canonical current implementation remains
`EmT_online_memory.py`. `EmT_online_memory_old.py` is distinct and remains.

Personal absolute data paths were replaced with `data/` paths, Python subprocess
runners use the active interpreter, and unnecessary import-time `TORCH_HOME`
overrides were removed. Research model and training math were not retuned.
The original CBCR license and upstream README were retained. Public API,
packaging, documentation, a synthetic example, tests, and CI were added.

Protected environment control entries are not release files. The release ZIP
and standalone Git checkout exclude those entries, backup archives, and local
environments. No remote was created and no files were uploaded automatically.

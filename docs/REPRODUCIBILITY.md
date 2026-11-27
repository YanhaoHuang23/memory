# Reproducibility and interpretation

This release restructures the supplied working directory. It does not certify
historical metrics, rerun complete studies, or establish clinical validity.
Historical outputs and draft claims are not distributed as benchmark evidence.

Before interpreting any comparison, match the source/validation/test splits,
training sample order, random seeds, optimization schedule, normalization,
class weighting, early stopping, and selection criterion. Report all selected
endpoints and use a declared correction when testing multiple endpoints.

Memory writes must use training data only. Validation and test calls explicitly
use `mem_update=False`, and the memory is reset at every independent fold.
Restore the full selected checkpoint, including memory buffers. `eval()` alone
does not disable writes. Optional transition-write EMA buffers are non-persistent
and are not sufficient for exact resumed training through `state_dict()` alone.

Legacy SEED protocols include subject-wise normalization before splitting and
different training-order defaults. They are retained for tracing old protocols,
not presented as a leakage-free reference. The SEED label-consistency sequence
helper does not itself track trial boundaries. Dataset preprocessing must do so.

Record package versions, hardware, exact CLI commands, all seeds, eligible and
excluded folds, and metric definitions with new results. Existing synthetic
checks cover software invariants; they do not validate dataset correctness or
reproduce an EEG benchmark. No clinical deployment is supplied by this release.

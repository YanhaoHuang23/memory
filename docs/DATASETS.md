# Dataset preparation and file contracts

Data is not bundled or downloaded automatically. The paths below are local
examples; all supported runners accept a data-path argument. Keep `data/`
outside Git history. Only load trusted local MAT/NPZ/pickle files.

## DREAMER and DEAP

Use `python -m preprocessing.prepare_dreamer_features --help` or
`python -m preprocessing.prepare_deap_features --help`.

DREAMER takes the original `DREAMER.mat`. Choose `--label_mode valence`,
`arousal`, or `dominance` and a corresponding output directory. The default
rating threshold is 3.0. DEAP takes the official preprocessed subject files
in `--input_dir` and writes into `--out_dir`; choose `--label_mode` explicitly.
Its default windows are 4 seconds with a 2-second step; DREAMER defaults to
1 second with a 0.5-second step. Both default to four frequency bands.

Each prepared subject file is `subject_XX.npz` with at least:

| Key | Shape / meaning |
| --- | --- |
| `x` | float feature array `(windows, channels, bands)` |
| `y` | integer binary labels `(windows,)` |
| `trial_ids` | trial identifier `(windows,)` |

Typical channel counts: DREAMER 14, DEAP 32. Labels must be aligned with feature
windows. Sequence construction stays inside trial boundaries and retains
constant-label windows. The current binary runners estimate normalization from
the training split. See the code for each runner's validation-subject selection.

## SEED family

Expected directory: `data/SEED/DE/<session>/<subject>.mat` (analogously for
SEED-IV/V/VII). Default sessions are 1–3, and 1–4 for SEED-VII.
These are **prepared per-subject feature files**, not arbitrary raw official
recordings. A complete raw-to-prepared SEED conversion is not supplied here;
legacy scripts with private paths and ambiguous formats were archived.

MAT files contain one feature key from `DE`, `de_LDS`, `de` and one label key
from `labelAll`, `label`. Features must have shape `(N, C, F)` or `(C, N, F)`;
the loader aligns the sample axis using the label length. Typical `C=62`.
Labels are flattened, and negative labels are shifted by their minimum.
Final class IDs must be contiguous and zero-based for the selected task.

Do not feed official multi-trial dictionaries directly to this loader. Prepare
one aligned feature tensor and label vector per subject/session first. Trial
boundaries must be respected when preparing concatenated features: the legacy
SEED sequence helper checks label consistency, not trial IDs.

## SEED-VIG

```text
data/SEED-VIG/
  EEG_Feature_5Bands/<subject>_<recording>.mat
  perclos_labels/<subject>_<recording>.mat
```

Feature key defaults to `de_LDS`, shape `(channels, samples, bands)`;
label key is `perclos`. Feature and label filenames must match. Subject ID is
the filename prefix before the first underscore. The existing loader truncates
to the shorter feature/label length, so validate alignment before training.

The runner supports official5fold, subject LOSO, forward temporal, and
cross-subject forward temporal protocols. Forward temporal windows must lie
entirely within their assigned raw-sample interval. Classification thresholds
and regression targets are controlled by CLI options.

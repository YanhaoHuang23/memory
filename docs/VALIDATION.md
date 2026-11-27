# Release validation

Local validation date: 2026-11-27 (Asia/Shanghai).

Primary environment: Python 3.10.19, PyTorch 2.2.2+cu121, NumPy 1.23.5,
SciPy 1.14.1, scikit-learn 1.6.0, einops 0.8.0. Tests ran on CPU.
Pytest 7.1.2 and its pure-Python dependencies were staged in a temporary folder
because the selected Python environment did not have pytest installed.
No project dependency was copied into the release from that folder.

| Check | Result |
| --- | --- |
| Eight pytest checks | Passed |
| Synthetic CPU training and backward pass | Passed |
| Frozen read leaves all bank buffers unchanged | Passed |
| Memory capacity, persistence, and fold reset | Passed |
| Disk checkpoint restores memory and predictions | Passed |
| DREAMER trial-safe window construction | Passed |
| SEED-VIG windows stay inside temporal intervals | Passed |
| Normalization uses training data only | Passed for the checked helper |
| SEED MAT sample-axis loading | Passed for both supported layouts |
| 25 runner/preprocessing `--help` entry points | Passed under Python 3.10 |
| Wheel and source archive generation | Passed |
| Wheel installation and synthetic demo outside the checkout | Passed |
| Release scan for common credential formats and private absolute paths | No findings |
| Local documentation links | Passed (preserved upstream README excluded) |

The synthetic example and eight tests also passed under the pre-existing
Python 3.9 / PyTorch 2.8 environment. The package declares Python >=3.10;
this extra observation does not broaden the supported Python range.

A PyTorch `weight_norm` deprecation warning is inherited from the backbone.
This cleanup preserves that parameterization for checkpoint compatibility.
GitHub Actions has been configured; it has not run remotely yet.

These checks do not constitute full EEG dataset training or benchmark
reproduction. No new accuracy values, statistical claims, or clinical
validation are supplied. Historical result artifacts are excluded.

# Contributing

Describe the problem, the final behavior, and validation in your pull request.
Use Python 3.10+ and run `python -m pytest -q` and `python -m examples.smoke_test`.
For a training change, provide the exact command, seed, split, normalization,
model-selection criterion, and memory update policy. Keep baseline and memory
training settings matched when attributing an effect to memory.

Do not commit data, subject-level predictions, weights, credentials, or private
manuscripts. Preserve third-party attribution and the existing CBCR license.
Small synthetic fixtures are preferred for tests. Changes to legacy protocols
must be identified explicitly so old results remain interpretable.

# Third-party attribution

## EmT / CBCR

`EmT.py`, the graph/transformer backbone portions of `EmT_online_memory.py` and
`EmT_online_memory_old.py`, and training code derived from the bundled EmT
implementation retain the upstream CBCR License 1.0. The exact license supplied
with the original `EmT-main/LICENSE-CBCR` is reproduced as `LICENSE`.

Copyright 2022 Centre for Brain Computing Research (CBCR).

Upstream paper: Yi Ding, Chengxuan Tong, Shuailei Zhang, Muyun Jiang, Yong Li,
Kevin Lim Jun Liang, and Cuntai Guan, “EmT: A Novel Transformer for Generalized
Cross-subject EEG Emotion Recognition”, IEEE TNNLS,
DOI: 10.1109/TNNLS.2025.3552603.

The bundled upstream README is preserved as `docs/EMT_UPSTREAM_README.md`.
Its image links refer to upstream illustrations that are not included here.
The supplied upstream snapshot did not contain a verified Git remote or commit
identifier; this release does not invent one. Local model modifications are
not represented as an unmodified official EmT release.

## Dataset and dependency terms

Datasets and pretrained weights are not distributed. Users obtain data from
the relevant owners and follow their access and redistribution terms.
Python dependencies are installed separately and retain their own licenses.
No blanket MIT/Apache relicense is applied by this cleanup.

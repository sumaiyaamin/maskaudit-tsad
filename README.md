# MaskAudit-TSAD
Factorial audit of how **filled values**, the **mask flag** and the **scoring support** each change anomaly scores, thresholds and accuracy
in normal-only multivariate time-series anomaly detectors, including when the gap pattern shifts between training and testing.

Datasets: SMD (main), PSM (replication). See `data/DOWNLOAD.md`, `PROTOCOL.md`, `configs/experiments/`.

## Quick start
```bash
pip install -r requirements.txt && pip install -e .
make test     # 22 unit tests: gap rates, MAR/MNAR behaviour, causal fill, 2x2x2 identity, leakage-safe split, metrics
make smoke    # synthetic end-to-end pipeline check (not a result)
make data     # download SMD + PSM, then: python scripts/inspect_data.py
```

## Layout
`src/maskaudit/` gaps, fill, factorial, scoring, thresholds, metrics, stats, models, data - `configs/` one YAML per choice -
`scripts/` download/inspect/smoke - `notebooks/` thin Colab wrappers - `tests/` - `lit/` review files - `paper/` Springer template.

## Status
Done: CPU pipeline and tests. Next: real-data inspection, PCA/IForest/mask-only baselines on SMD, torch LSTM-AE/USAD, then SCCA-AD.

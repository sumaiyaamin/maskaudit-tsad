# MaskAudit-TSAD
Factorial audit of how **filled values**, the **mask flag** and the **scoring support** each change anomaly scores, thresholds and accuracy
in normal-only multivariate time-series anomaly detectors, including when the gap pattern shifts between training and testing.

Datasets: SMD (main), PSM (replication). See `data/DOWNLOAD.md`, `PROTOCOL.md`, `configs/experiments/`.

## Quick start
```bash
pip install -r requirements.txt && pip install -e .
make test     # 26 unit tests: gap rates, MAR/MNAR behaviour, causal fill, 2x2x2 identity, leakage-safe split, metrics
make smoke    # synthetic end-to-end pipeline check (not a result)
make data     # download SMD + PSM, then: python scripts/inspect_data.py
```

## Layout
`src/maskaudit/` gaps, fill, factorial, scoring, thresholds, metrics, stats, models, data - `configs/` one YAML per choice -
`scripts/` download/inspect/smoke - `notebooks/` thin Colab wrappers - `tests/` - `lit/` review files - `paper/` Springer template.

## Status
Done: CPU pipeline, baselines (PCA, IForest, mask-only) and tests. Next: real-data run on Colab, torch LSTM-AE/USAD, SCCA-AD.

## Reproducing the primary baseline analysis
```bash
python scripts/validate_results.py results/baselines      # schema, counts, duplicates, ranges, invariants
python scripts/summarize.py results/baselines             # -> results/summary/{A..E}.csv and SUMMARY.md
```
Primary results (SMD 28 machines x 3 seeds, PSM x 2 native policies) are in `results/baselines/`; tuning machine machine-1-1 is excluded from the summary.

## Sensitivity runs and H2 (status)
- Primary results (`results/baselines/smd_split_ffill`, PSM folders) are frozen; see `results/baselines/PRIMARY.sha256`.
- Sensitivities: `smd_train_ffill` (train-frozen MAR/MNAR intercepts) and `smd_split_ffill_keepconst` (constant channels kept).
  Summaries: `results/summary_sensitivity/`; comparison with primary: `results/summary_sensitivity/COMPARISON.md`.
  Conclusion: primary conclusions are robust; train calibration inflates realised MAR/MNAR missing rates (mean 0.16-0.53 for nominal 0.1-0.5).
- H2 protocol: `PROTOCOL_H2.md` (draft, separate from `PROTOCOL.md`). Numpy core in `src/maskaudit/h2/` (windows, scoring rules,
  support calibration, training masks); torch models are the next step (run on Colab). See `HANDOFF.md`.

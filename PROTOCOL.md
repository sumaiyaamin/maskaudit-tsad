# Protocol v0.2 (DRAFT - tag `protocol-v1` before the core runs)

## Hypotheses
RQ0 mask-only detector at chance under label-independent gaps. H1/RQ1 scoring rule vs filled values (2x2x2 variance decomposition).
H2/RQ2 mask flag helps when train/test gaps match, hurts when they shift. H3/RQ3 frozen clean thresholds vs recalibrated.
RQ4 event-linked dropout. SCCA-AD is secondary (comparators RC-WMRAD, M2SC2-AD); report a null result if it does not help.

## Data and preprocessing (decisions of 2026-12-17)
- **Datasets:** SMD (28 machines; machine-1-1 is the tuning machine and is excluded from final summaries) and PSM (replication).
- **Constant channels: dropped.** A channel is dropped if it has no variation among observed TRAINING entries (std < 1e-8) or is all-NaN
  in training. The decision uses training data only, applies to every model and scenario, and the number and indices of dropped channels
  are written to every results row (`n_channels_dropped`, `dropped_channels`). Report per-machine counts in the paper.
  Sensitivity: `--keep-constant`.
- **Scaling / fill / driver / PCA / IForest** fitted on training data only. Validation = last 20% of train after a one-window gap.
- **Native NaNs (PSM train: 4,195 entries, 12 columns, outage-style bursts; test has none):** kept as a NATIVE mask, filled causally
  (past only, training-mean start), and held missing (mask 0) in every scenario. Rows record `native_nan_train/test` and
  `synthetic_missing` separately from total `missing`. Sensitivity: `--native drop_rows` fits on rows with no native NaN.
- Window 100, train stride 10, test stride 1 (deep models).

## Gap mechanisms
| family | mechanism | role |
|---|---|---|
| label_independent | MCAR, block (Markov, mean length 10) | primary |
| value_dependent | MAR (driver never removed), MNAR; beta 2 (check 1) | primary |
| label_correlated | `event_leak` (10% outside / 50% inside events) | explicit **leakage upper bound** |
| label_correlated | `event_mild` (5% / 15%) | sensitivity; rates are NOT empirically calibrated |
Rates 10/30/50%. Event-linked missingness is test-only and is always reported separately from the other families.
- **Calibration:** `split` (primary) solves MAR/MNAR intercepts on the series being masked (label-free) so realised rates match nominal.
  `train` (sensitivity / shift-realism) freezes train-fitted intercepts; realised test rates then drift with the data. Always report `synthetic_missing`.

## Thresholds and metrics
- No test labels for fitting, tuning or thresholds; no point adjustment in headline metrics (PA only as a flagged side column).
- Threshold = 0.99 quantile of normal validation scores (0.995 sensitivity): `clean` (frozen on gap-free validation) and `matched`
  (recalibrated on unlabelled validation data with the same gap mechanism; for event-linked, MCAR at the test mask's overall missing rate).
- **Primary metric PR-AUC with prevalence.** False alarms per 1k normal points are interpreted only relative to the gap-free row, because
  absolute rates are inflated by train-to-test drift (SMD PCA: ~500/1k with no gaps). Also ROC-AUC, VUS-PR, event recall, delay.
- Statistics: bootstrap 95% CIs, Wilcoxon signed-rank with Holm correction, >= 10 machines; 3 seeds per machine.
- SCCA-AD success rule: >= 0.02 smaller PR-AUC drop than LSTM-AE+mask under shift, CI excludes 0, <= 0.02 loss when conditions match.

## Run plan (Colab, ~1 min per machine per seed on CPU)
Per-machine CSVs under `results/baselines/<dataset>_<calibration>_<native>[_keepconst]/` (resumable). Batches: `--start/--stop`.
1. SMD split, ffill, 3 seeds, all 28 machines (about 72 min in total, so 4 batches of 7).  2. PSM split ffill and drop_rows.
3. Sensitivities: SMD `--calibrate train`, `--keep-constant`.

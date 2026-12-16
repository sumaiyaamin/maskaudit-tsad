# Protocol (DRAFT - tag `protocol-v1` before any core run)
Hypotheses: RQ0 (mask-only at chance under random gaps), H1/RQ1 (scoring rule vs fill, 2x2x2 variance decomposition),
H2/RQ2 (mask flag helps when train/test gaps match, hurts when they shift), H3/RQ3 (frozen clean thresholds -> more false alarms), RQ4 (event-linked dropout).
SCCA-AD is secondary; comparators RC-WMRAD and M2SC2-AD; report a null result if it does not help.

Fixed rules:
- No test labels for fitting, tuning or thresholds. No point adjustment in headline metrics (PA only as a flagged side column).
- Scaler, fill values, driver channel and PCA fit on observed training data only. Validation = last 20% of train after a one-window gap.
- Gap intercepts solved on train, then frozen. Same mask seeds for every model.
- Window 100, train stride 10, test stride 1. Tuning machine (machine-1-1) excluded from final results.
- Threshold: 0.99 quantile of normal validation scores (0.995 sensitivity); frozen and recalibrated variants.
- Metrics: PR-AUC (with prevalence), ROC-AUC, VUS-PR, FA per 1k normal points (per hour once cadence is confirmed), event recall, delay.
- Statistics: bootstrap 95% CIs, Wilcoxon signed-rank with Holm correction, >= 10 machines.
- SCCA-AD success rule: >= 0.02 smaller PR-AUC drop than LSTM-AE+mask under shift, CI excludes 0, <= 0.02 loss when conditions match.

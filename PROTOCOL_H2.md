# H2 protocol (DRAFT v0.1, mask-trained models). Separate from PROTOCOL.md, which is unchanged.
Status: design only. No H2 code has been run. Finalise and tag (`protocol-h2-v1`) before any evaluation-machine run.

## Scope and separation
- Results go to `results/h2/` (never `results/baselines/`); code in `src/maskaudit/models/` and `scripts/run_h2.py`; pilot notebook separate.
- Same data pipeline as the baselines (training-only channel drop, scaler, native-NaN causal fill, 80/20 split with one-window gap,
  window 100, train stride 10, test stride 1, same mask seeds, split calibration of gaps).

## Machines
- Pilot / debugging only: `machine-1-1` (never used for inference).
- Evaluation: 10 machines drawn once with `numpy.random.default_rng(20261218).choice(<27 machines excl. machine-1-1>, 10, replace=False)`:
  machine-1-4, 1-5, 1-6, 1-7, 2-1, 2-2, 2-8, 2-9, 3-3, 3-6. The draw is fixed and will not be redone.
- Extension to all 27 is a later (journal) step.

## Models and trainings
- LSTM-AE: schemes {clean, mcar30, block30, mnar30, mixture} x flag {actual, allobs} x 10 machines x 3 seeds = 300 trainings.
- SCCA-AD: scheme {mixture} x flag {actual, allobs} x 10 machines x 3 seeds = 60 trainings (flag `actual` alone would be 30).
- mixture = per window, mechanism uniform in {mcar, block, mnar}, rate U(0, 0.5); SCCA-AD additionally hides 20% of observed entries (weight 1+gamma*u, gamma=1).
- Flag `allobs`: mask input = 1, time-since-last-seen = 0, and (SCCA-AD) attention logit bias = log(1) = 0. Same input width, same capacity.
- Optional ablations (not in the counts): SCCA-AD without attention bias; without extra hiding.

## Window score (primary rule fixed before the evaluation machines are run)
Candidates: (a) window-mean error assigned to the window's last timestep (default), (b) error at the last timestep only.
Pilot on machine-1-1 (1-2 seeds) compares both. Rule: keep (a) unless (b) has mean PR-AUC at least 0.01 higher across
{none, mcar30, block30, mar30, mnar30}. Event recall, delay and post-event false alarms are reported for both but not used to choose.
This uses machine-1-1 test labels (the designated tuning machine, excluded from inference); if you prefer no test labels at all,
the fallback is (a) as primary and (b) as sensitivity. Both rules are reported for every evaluation machine.

## Support calibration (a scoring-pathway switch, crossed with everything)
- Coverage = observed share of the scored window under the TRUE mask, in both flag settings (the flag controls only what the model sees).
- Calibrator fitted per model, per flag setting and per scoring support, on normal validation windows with fixed label-free masks
  (mixture of MCAR/block, rate 0-60%, same seeds for all models): 5 equal-count coverage bins, median and IQR of window scores per bin;
  calibrated score z = (e - median_bin) / (IQR_bin + eps); test windows outside the fitted range use the nearest bin.
- Thresholds (frozen/clean and matched) are 0.99 quantiles of calibrated validation scores. PCA and IForest get the same calibration.
- Every model is reported with and without calibration; calibration uses no test data or labels.

## Tests and statistics
- Test grid: none, mcar30, block30, mar30, mnar30; test-only stress: event_leak, event_mild. matched = train mechanism equals test mechanism.
- H2 statistic per machine: delta = PR-AUC(flag actual) - PR-AUC(flag allobs); contrasts: matched, shifted, and matched - shifted.
  Bootstrap CI over machines, Wilcoxon, Holm within each table.
- SCCA-AD success rule unchanged: >= 0.02 smaller PR-AUC drop than LSTM-AE+mask under shift, CI excludes 0, <= 0.02 loss when matched.
- Metrics: PR-AUC (primary, with prevalence), ROC-AUC, event recall, false alarms per 1k, delay; ROC curve and confusion matrix for the report.

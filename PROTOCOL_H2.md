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
Pre-registered (v0.2 of this draft, per the group's decision): PRIMARY = window-mean error assigned to the window's last timestep;
SENSITIVITY = error at the last timestep only. Both are reported for every evaluation machine and every scenario.
No test labels, on machine-1-1 or any other machine, are used to choose between them.
machine-1-1 is used only for debugging and runtime profiling (no metric from it enters a table or a decision).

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

## Model design details (v0.3, after review)
- Window-local TSL: computed inside each window; a channel unobserved since the window start has tsl = (t+1)/L (as if last seen at step -1),
  so a channel with no observation in the window has tsl = (t+1)/L throughout, reaching 1.0 at the last step; observed entries 0; scaled by L.
- Value fill: the pipeline forward-fills the whole series (training-mean start) before windowing; artificially hidden entries in SCCA-AD training are
  refilled in-window with the last still-visible value, or 0 (standardised training mean) if none earlier in the window. The two can differ at window starts.
- SCCA-AD attention bias (revised, causal): key-channel bias lambda*log(r[t,d] + eps), r[t,d] = sum(m[:t+1,d])/(t+1) (cumulative observed share).
  Channel-specific, no future mask information, exactly 0 under allobs. lambda = 1 (fixed), eps = 0.01. SCCA-AD output at t depends only on steps <= t.
- LSTM-AE is a window-level autoencoder (not causal by design); scoring rules are unchanged (window-mean primary, last-timestep sensitivity).
- Frozen architecture hyperparameters (not to be tuned on test labels): LSTM hidden 64 / latent 32 / 1 layer; SCCA-AD 32 channels, 4 heads, dilations (1,2,4,8), hide 0.2, gamma 1.

## Fill policy and training masks (v0.6)
Training and test use one causal fill (last observed value, training-mean start, `fill.causal_ffill`). For clean, mcar30, block30 and mnar30 the training mask is
drawn per epoch over the whole fit series with the test-scenario generators and split calibration (rate 0.3), then filled with that same function; windows are cut from the
filled series (100 steps, stride 10) and the model receives the window only. SCCA-AD extra hiding is also series-level. Masks, window order and initial weights are
independent of the mask flag. The mixture scheme uses 10 independent tiled passes per epoch (see RUNNER_H2.md: head/full/tail tiles each draw mechanism and rate, only full tiles are scored, fill is the same series-level causal fill). Training-vs-test outage exposure differs for MAR/MNAR on some
machines (value drift); this is a documented limitation, see RUNNER_H2.md. Baselines are re-scored on the same timestamps 99..T-1 before the final comparison.

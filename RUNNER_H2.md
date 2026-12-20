# H2 runner design (for review; nothing has been executed)
Code: `src/maskaudit/h2/pipeline.py` (numpy, model-agnostic), `src/maskaudit/h2/train.py` (torch), `scripts/run_h2.py`.
`PROTOCOL.md`, primary baseline results and `PRIMARY.sha256` are not modified.

## Data separation
| Rows | Used for | Never used for |
|---|---|---|
| fit = first 80% of normal train, minus a 100-row gap | training windows (stride 10); scaler, channel selection, driver, gap-factory intercepts (training data only) | scoring thresholds |
| validation = last 20% of normal train | support calibrators; clean and matched thresholds | training, early stopping, model selection |
| test | scoring and metrics | any fit, calibration, threshold, hyperparameter, rule choice |
Labels `y` appear only in metric functions and in the label-linked event masks (test-only stress masks, as in the baselines).
Training uses a frozen config (30 epochs, Adam 1e-3, batch 64, clip 1.0, final weights, no early stopping, no validation loss used).
machine-1-1: `--debug` only; labels are not loaded into the evaluation, no metrics are computed or written, output goes to `results/h2_debug/`.
`--eval` refuses machine-1-1 and any machine outside the fixed 10 (assertion that the seeded draw still equals the protocol list).

## Per trained model (model, scheme, flag, seed)
1. Train on fit windows; per-window training masks from the scheme (clean, mcar30, block30, mnar30, mixture) times the native mask. Input values are refilled in-window (documented); loss on observed entries under the true mask.
2. Calibrators (one per window rule x support): normal validation windows under 5 fixed label-free masks (MCAR/block alternating, rates 0, 15, 30, 45, 60%, seeded by machine, identical for every model and flag); coverage = observed share under the TRUE mask over the scored span; 5 equal-count bins, median/IQR.
3. Thresholds (0.99 quantile of normal validation scores): `clean` = validation with native gaps only (frozen); `matched` = validation masked with the test scenario's mechanism and rate (events: MCAR at the test mask's overall rate), same seeds as the baselines. Both are computed for raw and for calibrated scores.
4. Test scenarios: none, mcar30, block30, mar30, mnar30, plus event_leak and event_mild (test-only). Test masks use the baselines' seed formula. Test input = series-level causal fill under the scenario mask.
5. Rows: scenario x window rule {window_mean = PRIMARY, last = sensitivity} x support {observed, all} x calibration {raw, calibrated} x threshold {clean, matched} = 112 rows per training, with PR-AUC, ROC-AUC, false alarms/1k, event recall, delay, threshold, train scheme, flag, `relation` (matched / shifted / mixture).
Output: `results/h2/<model>/<machine>__<scheme>__<flag>__s<seed>.csv` + `.json` (loss curve, runtime, parameters); existing files are skipped, there is no `--force`.

## Deviations / decisions for review
1. Test scoring uses stride-1 windows, so the first L-1 = 99 test points are not scored. Metrics use the remaining points (labels aligned to window ends). Baseline comparisons must be re-run on the same points; not yet done.
2. Value input only "filled"; no oracle "true" cells for H2.
3. Training fill is in-window (windows are masked independently); test fill is series-level. Boundary effect documented in PROTOCOL_H2.md.
4. Training config (epochs, lr, batch, clip) is new and frozen here, not in the earlier protocol text.
5. matched = train scheme equals test mechanism (clean-none, mcar30-mcar, block30-block, mnar30-mnar). mar30 has no matched scheme, and `mixture` is labelled separately.
6. PCA/IForest calibrated baselines (protocol: "same calibration") are not in this runner; the numpy pipeline can score them via `err_fn`, as a follow-up.
7. Event masks use test labels by definition (stress test), never for any model fit.

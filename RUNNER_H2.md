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
3. Fill policy (revised, see "Fill policy" below): training now uses the same series-level-style causal fill as test, via C = 100 steps of fill context.
4. Training config (epochs, lr, batch, clip) is new and frozen here, not in the earlier protocol text.
5. matched = train scheme equals test mechanism (clean-none, mcar30-mcar, block30-block, mnar30-mnar). mar30 has no matched scheme, and `mixture` is labelled separately.
6. PCA/IForest calibrated baselines: committed to run through this same pipeline before the final comparison (see "Baseline comparability").
7. Event masks use test labels by definition (stress test), never for any model fit.

## Fill policy (revised after review)
Test time: the whole test series is forward-filled causally under the scenario mask (training-mean start), then windowed.
Earlier training: each window was masked and refilled independently using ONLY its own 100 steps (0 where a channel had no earlier observation in the window).
They differ only for a missing entry whose channel has no observation earlier in the window but does have one before the window: test uses that older value, training used 0.
Synthetic AR(1) check (rho 0.95, L = 100; real-data numbers come from `scripts/diagnose_fill.py`, label-free, to be run on Colab):
| mask | missing entries differing | all entries differing | mean abs difference | missing entries in first 10 steps differing |
|---|---|---|---|---|
| MCAR 30% | 1.4% | 0.4% | 0.80 sd | 14% |
| MCAR 50% | 2.0% | 1.0% | 0.80 sd | 20% |
| block 30% | 9.8% | 2.9% | 0.79 sd | 65% |
| block 50% | 10.0% | 5.0% | 0.80 sd | 65% |
So the mismatch is small overall but concentrated at window starts, and larger for block gaps (long runs), exactly where H2 is tested.
Revision: training samples a segment of C + L = 200 steps (C = 100 context), masks it, fills causally over the segment, and the model sees and is scored on the last L = 100 steps only (context never hidden or scored). In the same synthetic check this removes the difference entirely (0 differing entries), because it would take a channel missing for more than 100 consecutive steps. Training masks (mixture rate, MNAR intercepts) are therefore drawn per 200-step segment instead of per 100-step window; the rate within the scored window is unchanged in expectation.
Remaining, documented differences: tsl and the cumulative attention bias are window-local (approved); a channel missing for more than C steps before a window still starts from 0 during training but from the older value at test.

## Baseline comparability
All models enter through `evaluate_model`, which scores `window_ends(T, L, 1)`, i.e. test timestamps 99..T-1. PCA and Isolation Forest will be scored through the same function (adapter `err_fn`: PCA per-entry squared error, Isolation Forest row score broadcast over channels and supported on all entries only), with the same calibrators, clean/matched thresholds and the same labels y[99:]. The primary baseline CSVs (all timestamps) are not re-sliced or edited; re-scored baselines go to a new folder, e.g. `results/h2/baselines_rescored/`, and the final H2 comparison uses only those. This is not yet implemented and does not block the machine-1-1 debug run.

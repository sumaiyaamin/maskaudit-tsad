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
1. Train on fit windows cut from SERIES-LEVEL training masks (clean, mcar30, block30, mnar30: one mask per epoch over the fit series; mixture: tiled passes), times the native mask, filled with the same causal fill as at test time (see "Fill policy and training masks"); loss on observed entries under the true mask.
2. Calibrators (one per window rule x support): normal validation windows under 5 fixed label-free masks (MCAR/block alternating, rates 0, 15, 30, 45, 60%, seeded by machine, identical for every model and flag); coverage = observed share under the TRUE mask over the scored span; 5 equal-count bins, median/IQR.
3. Thresholds (0.99 quantile of normal validation scores): `clean` = validation with native gaps only (frozen); `matched` = validation masked with the test scenario's mechanism and rate (event scenarios: `matched` = the clean threshold, so no label-derived quantity enters a threshold), same seeds as the baselines. Both are computed for raw and for calibrated scores.
4. Test scenarios: none, mcar30, block30, mar30, mnar30, plus event_leak and event_mild (test-only). Test masks use the baselines' seed formula. Test input = series-level causal fill under the scenario mask.
5. Rows: scenario x window rule {window_mean = PRIMARY, last = sensitivity} x support {observed, all} x calibration {raw, calibrated} x threshold {clean, matched} = 112 rows per training, with PR-AUC, ROC-AUC, false alarms/1k, event recall, delay, threshold, train scheme, flag, `relation` (matched / shifted / mixture).
Output: `results/h2/<model>/<machine>__<scheme>__<flag>__s<seed>.csv` + `.json` (loss curve, runtime, parameters); existing files are skipped, there is no `--force`.

## Deviations / decisions for review
1. Test scoring uses stride-1 windows, so the first L-1 = 99 test points are not scored. Metrics use the remaining points (labels aligned to window ends). Baseline comparisons must be re-run on the same points; not yet done.
2. Value input only "filled"; no oracle "true" cells for H2.
3. Fill policy: training uses series-level masks and the exact test-time causal fill (see "Fill policy and training masks").
4. Training config (epochs, lr, batch, clip; no context length any more) is new and frozen here, not in the earlier protocol text.
5. matched = train scheme equals test mechanism (clean-none, mcar30-mcar, block30-block, mnar30-mnar). mar30 has no matched scheme, and `mixture` is labelled separately.
6. PCA/IForest calibrated baselines: committed to run through this same pipeline before the final comparison (see "Baseline comparability").
7. Event masks use test labels by definition (stress test), never for any model fit.

## Fill policy and training masks (final for clean, mcar30, block30, mnar30)
Test time: the whole test series is forward-filled causally under the scenario mask (training-mean start), then windowed.
Training now does the same. Each epoch draws ONE mask over the whole fit series with the same generators and the same label-free
split calibration as the test scenarios (`GapFactory(calibrate="split")`, intercepts solved on the fit series; rate 0.3), multiplied by
the native mask, then fills it with the same function (`fill.causal_ffill`). Windows (100 steps, stride 10) are cut from the filled
series; the model receives the window only, and history enters solely through fill values at missing entries.
The earlier per-window refill and the 100-step context revision are dropped (they could not reach observations older than the
segment; real-data diagnostics showed 6-39% residual mismatch for MAR/MNAR on some machines).
SCCA-AD extra hiding: once per epoch at series level (20% of observed entries), refill under the reduced mask with the same fill; loss weight
m_true * (1 + gamma * u), gamma = 1.
Seeds: mask seed = f(machine, scheme, seed, epoch); hiding seed = f(machine, scheme, seed, epoch); initial weights = f(machine, model, scheme, seed);
window order = f(machine, model, scheme, seed, epoch). None depends on the mask flag, so actual vs allobs use identical masks, windows and initial
weights; LSTM-AE and SCCA-AD see identical true masks. Test-mask seeds are unchanged (baseline `scenario_seed`).
Mixture (approved specification, per window law preserved): each epoch runs L / stride = 10 independent passes with tile offsets 0, 10, ..., 90. In every pass the fit series is
cut into non-overlapping 100-step tiles (full tiles) plus a head tile (the rows before the offset) and a tail tile (leftover rows). EVERY tile, partial ones included, independently draws a
mechanism uniform over {MCAR, block, MNAR} and a rate U(0, 0.5); the rate is the target probability (a very short partial tile need not realise it). Block: fresh chain with stationary start per tile
(no carry-over). MNAR: intercepts solved on that tile's own rows (`fit_mnar_fast`, a vectorised copy of `fit_mnar`, equal to 1e-9) with `apply_mnar`. MCAR: `mcar`. The tile masks are concatenated into one series
mask (times the native mask) and filled with the same `fill.causal_ffill`; only full tiles are scored and trained on, so each scored window has exactly one mechanism and rate and its fill history comes from earlier tiles.
Across the 10 passes every stride-10 window start appears exactly once per epoch. Each pass draws its own mask, extra hiding (SCCA-AD) and fill; nothing is shared between passes. Pass seeds depend on machine, seed, epoch and pass only
(not on model or flag). About 2 s of CPU data preparation per epoch (about 1 min per training).

### Documented limitation: fit-test exposure to outages (MAR/MNAR)
Training masks are generated from fit rows only. On four of the ten fixed machines (1-6, 1-7, 2-8, 2-9) the MAR/MNAR test masks contain much longer outages
than the fit-style masks (e.g. mean longest run 476 vs 128 for MAR 30%, 1,193 vs 150 for MNAR 30%; windows with a fully missing channel 8.3% vs 0.6% at
MNAR 30%). MCAR and block are consistent between fit and test. The gap is associated with fit-test value drift interacting with the value-dependent
mechanisms; it is neither sufficient nor universal as an explanation (machine-1-4 has strong drift but no excess outage). "Matched" training therefore means a
matched mechanism and rate, not matched outage structure. Test values are never used to modify training masks.

## Baseline comparability
All models enter through `evaluate_model`, which scores `window_ends(T, L, 1)`, i.e. test timestamps 99..T-1. PCA and Isolation Forest will be scored through the same function (adapter `err_fn`: PCA per-entry squared error, Isolation Forest row score broadcast over channels and supported on all entries only), with the same calibrators, clean/matched thresholds and the same labels y[99:]. The primary baseline CSVs (all timestamps) are not re-sliced or edited; re-scored baselines go to a new folder, e.g. `results/h2/baselines_rescored/`, and the final H2 comparison uses only those. This is not yet implemented and does not block the machine-1-1 debug run.

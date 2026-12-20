# H2 protocol, v1 CANDIDATE (mask-trained models). Separate from PROTOCOL.md, which is unchanged.
Status: **candidate for review. NOT frozen.** It becomes binding only when the repository commit that contains it is tagged `protocol-h2-v1`
after the group's explicit approval. No evaluation-machine run (H2 models or re-scored baselines) may start before that tag; the runner refuses
to start on any commit that does not carry the tag or on a dirty tree. After the tag, changes are made only as dated entries in "Deviations log"
at the end (append-only); the text above it is not edited. Items marked **[REVIEW]** are analysis decisions written down here for the first time.

## 1. Scope and separation
- Results: `results/h2/` (H2 models) and `results/h2/baselines_rescored/` (PCA, Isolation Forest). `results/baselines/`, `PROTOCOL.md` and `PRIMARY.sha256` are never modified.
- Code: `src/maskaudit/h2/`, `scripts/run_h2.py`, `scripts/check_h2_results.py`, `scripts/rescore_baselines.py`. Design details: `RUNNER_H2.md`.
- No test labels are used for fitting, tuning, calibration or thresholds. Labels enter only metric functions and the label-linked event masks (test-only stress).
- No point adjustment in any reported metric. SMAP/MSL excluded (test-set scaling leaks).

## 2. Data and preprocessing (identical to the primary baselines)
- SMD, 38 channels. Channels constant in the TRAINING series are dropped; scaler (per-channel mean/std) fitted on the training series only.
- Native NaNs, if any, are kept as a native mask and causally forward-filled (PSM has them; not an H2 dataset). Native-missing entries stay missing in every scenario.
- Fit rows = first 80% of the training series minus a one-window (100-row) gap; validation rows = last 20% (normal). Validation is never trained on.
- Window L = 100; training stride 10; scoring stride 1. Test scoring covers windows ending at timestamps 99..T-1 (the first 99 test points are not scored, for every model including the re-scored baselines).

## 3. Machines
- Debugging and runtime profiling only: `machine-1-1` (no metric from it enters any table or decision; debug runs read no labels).
- Evaluation: 10 machines drawn once with `numpy.random.default_rng(20261218).choice(<27 machines excl. machine-1-1>, 10, replace=False)`, listed in machine order:
  machine-1-4, 1-5, 1-6, 1-7, 2-1, 2-2, 2-8, 2-9, 3-3, 3-6. The draw is fixed (asserted in code) and is not redone. Extension to all 27 is a later (journal) step.

## 4. Models, training schemes, mask flag
- **LSTM-AE** (non-causal window autoencoder): input [value, mask, time-since-last-seen], 1-layer LSTM encoder (hidden 64, latent 32), LSTM decoder. 79,358 parameters on machine-1-1 (34 non-constant channels; the count depends on the channel count).
- **SCCA-AD** (causal in time): per-channel features -> shared dilated causal CNN (dilations 1, 2, 4, 8; 32 channels) -> channel embedding -> cross-channel attention (4 heads) with a causal key-side bias
  lambda*log(r[t,d]+eps), r = cumulative observed share up to t, lambda = 1, eps = 0.01 -> shared output head. Extra hiding of 20% of observed entries during training, loss weight 1 + gamma*u, gamma = 1.
- Window-local time-since-last-seen: tsl = (t+1)/L for a channel with no observation yet in the window, 0 when observed, scaled by L. The model never fills; it receives the filled series window as given.
- **Mask flag** (affects only what the model sees; loss and scoring always use the true mask): `actual` = real mask and tsl; `allobs` = mask 1, tsl 0 and (SCCA-AD) attention bias exactly 0. Same input width and capacity.
- **Schemes and trainings.** LSTM-AE: {clean, mcar30, block30, mnar30, mixture} x {actual, allobs} x 10 machines x 3 seeds = 300. SCCA-AD: {mixture} x 2 flags x 10 x 3 = 60. Total 360 trainings.
- **Training masks (series level).** clean, mcar30, block30, mnar30: one mask per epoch over the whole fit series with the test-scenario generators and split calibration at rate 0.3, times the native mask; filled with
  `fill.causal_ffill` (the same function as at test time, training-mean start); windows (100, stride 10) cut from the filled series; SCCA-AD extra hiding is series-level, then refilled and reweighted.
- **Mixture.** Each epoch has 10 independent passes at tile offsets 0, 10, ..., 90. Per pass the fit series is cut into 100-step full tiles plus a head tile and a tail tile; every tile independently draws a mechanism uniform over
  {MCAR, block, MNAR} and a rate U(0, 0.5) (partial tiles: the rate is a target). Block starts each tile from its stationary state; MNAR intercepts are solved on the tile's own rows. Tile masks are joined, multiplied by the native
  mask, filled with the same causal fill; only full tiles are trained on. Across the 10 passes every stride-10 window start appears exactly once per epoch.
- **Seeds.** Mask, hiding, window-order and initial-weight seeds depend on (machine, model, scheme, seed[, epoch, pass]) and NOT on the flag; mask seeds do not depend on the model. `actual` and `allobs` therefore share initial weights, masks and
  window order; LSTM-AE and SCCA-AD see identical true masks. Test masks use the baselines' `scenario_seed` formula (identical across models, schemes, flags).
- **Frozen training config** (not tuned on any labels): 30 epochs, Adam lr 1e-3, batch 64, gradient clip 1.0, no early stopping, final weights used. Architecture hyperparameters as above.
- Optional ablations (not in the counts, not part of the registered analysis): SCCA-AD without attention bias; without extra hiding.

## 5. Scoring
- Score of a window is assigned to its last timestamp. **Window rules:** PRIMARY = window-mean error; SENSITIVITY = error at the last timestep only. Chosen before any evaluation machine was run; no test labels (machine-1-1 included) were used to choose.
- **Supports:** `observed` (error averaged over observed entries under the TRUE mask) and `all` (all entries).
- **Support calibration** (a scoring-pathway switch): coverage = observed share of the scored span under the TRUE mask in both flag settings. Per (model, flag, window rule, support) fitted on normal validation windows under 5 fixed label-free masks
  (MCAR/block alternating, 0, 15, 30, 45, 60% missing, seeded by machine, same for every model): 5 equal-count coverage bins, median and IQR per bin, z = (e - median)/(IQR + eps), nearest bin outside the fitted range. Every model is reported raw and calibrated.
- **Thresholds:** 0.99 quantile of normal validation scores. `clean` = validation with native gaps only (frozen); `matched` = validation masked with the test scenario's mechanism and rate (event scenarios: MCAR at the test mask's overall missing rate).
- **Rows per training: 112** = 7 scenarios x 2 window rules x 2 supports x raw/calibrated x clean/matched thresholds, with PR-AUC (primary metric, with prevalence), ROC-AUC, false alarms per 1k, event recall and delay (delay may be NaN when no event is detected).
- **Test scenarios:** none, mcar30, block30, mar30, mnar30 (rate 0.3 where applicable); test-only stress: event_leak (10% outside / 50% inside events; a leakage upper bound) and event_mild (5% / 15%).
- **matched / shifted / mixture** (analysis labels, no effect on fitting): matched = clean-none, mcar30-mcar, block30-block, mnar30-mnar; every other cell of a single-mechanism scheme is `shifted` (mar30 and the event scenarios have no matched scheme);
  `mixture`-trained models are labelled `mixture` and are not part of the matched/shifted contrasts.

## 6. Hypothesis H2 and primary analysis
- Unit of analysis = machine (10). Per machine, metrics are first averaged over the 3 seeds. Statistics: percentile bootstrap 95% CI of the mean over machines (5,000 resamples), two-sided Wilcoxon signed-rank test, Holm correction within each table.
- **Statistic:** delta = PR-AUC(flag `actual`) - PR-AUC(flag `allobs`), per machine and cell. H2 predicts delta > 0 when matched and delta < 0 (or smaller) when shifted.
- **[REVIEW] Primary cell** (PR-AUC is threshold-free, so the threshold mode is irrelevant for it): LSTM-AE, window rule = window-mean, support = `all`, raw (uncalibrated) scores. Rationale: the most basic scoring configuration, so the flag effect is not mixed with the
  support and calibration pathways, which are separate factors reported in their own tables. All other (rule, support, calibration) cells are pre-registered secondary tables, each with its own Holm family.
- **[REVIEW] Primary contrasts (LSTM-AE, single-mechanism schemes only, scenarios none/mcar30/block30/mnar30):** matched = mean of delta over the 4 diagonal cells; shifted = mean of delta over the 12 off-diagonal cells; difference = matched - shifted.
  The 3 contrasts form one Holm family. mar30 (a mechanism no scheme was trained on) and the event scenarios are reported as separate secondary tables, not inside "shifted".
- Mixture-trained models: delta per scenario reported as its own table (both models); not part of the matched/shifted contrasts.
- **[REVIEW] SCCA-AD success rule** (v0.1 wording was ambiguous; operationalised here on the mixture-trained `actual` models, primary cell, per machine): (i) under shift, the PR-AUC drop from the `none` scenario to the mean of {mcar30, block30, mnar30, mar30} is at least 0.02 smaller for
  SCCA-AD than for LSTM-AE, with a bootstrap 95% CI of the paired difference excluding 0; (ii) on the `none` scenario SCCA-AD loses at most 0.02 PR-AUC relative to LSTM-AE. Both must hold for "supported"; otherwise the result is reported as not supported.
- Secondary (reported, not part of the success rule): the H1 scoring-support contrast, H3 clean vs matched thresholds, ROC-AUC, false alarms, event recall and delay, window-rule sensitivity, calibrated vs raw; ROC curve and confusion matrix (at the clean threshold) for the report.
- Baselines (PCA 95% variance, Isolation Forest 50 trees, random_state 0) are re-scored through exactly this pipeline (section 7) and compared in their own table; they have no flag and no training mask (clean fit rows).

## 7. Baseline re-scoring (E)
`scripts/rescore_baselines.py`: PCA and Isolation Forest enter `pipeline.evaluate_model` as error adapters, giving the same timestamps (99..T-1), window rules, supports, calibration, thresholds, test masks and seeds, and the same 112-row grid
(`train_scheme = clean`, `flag = none`). Isolation Forest has a row score only: it is broadcast over channels, so its `observed` support is not a meaningful contrast. Results do not replace `results/baselines/`. Same tag gate as the runner.

## 8. Execution, interruption safety and acceptance
- **One machine per batch**, in the order of section 3. After machine-1-4 the batch is validated, finalized and reviewed by the group before the next machine is started. Nothing proceeds automatically.
- **Run completion.** A run is `<machine>__<scheme>__<flag>__s<seed>.csv` + `.json`. It is complete only if both exist and are valid: the JSON parses, has all required keys, names the same job, and its `csv_sha256` and `n_rows` match the CSV. The CSV is written first and the JSON is atomically
  renamed last (completion marker). Anything else is incomplete: never skipped, moved to `<out-root>/_incomplete/<stamp>/` and rerun. Complete runs are never retrained (no `--force`).
- **Provenance** in every JSON: exact git commit, dirty flag, protocol tag, protocol-file sha256, frozen config, PyTorch and Python versions, CUDA, GPU name and memory, peak GPU memory, seconds per phase.
- **Gate:** evaluation starts only on a clean checkout of the commit tagged `protocol-h2-v1`, exactly one evaluation machine per invocation, outputs not under a debug folder.
- **Batch acceptance** (`scripts/check_h2_results.py --finalize`) requires: all 36 expected runs present exactly once and complete; no stray or temp files; each CSV has the full 112-row grid, finite scores/thresholds/metrics, correct machine/model/scheme/flag/seed and relation labels;
  run mode `eval`, protocol tag, clean tree and the frozen config in every JSON; a single git commit, protocol hash and PyTorch version across the batch; every `actual` run has an `allobs` partner (and vice versa) with identical initial-weight and training-mask hashes; different schemes have different mask hashes;
  test-mask realised missing rates agree across all runs of the same seed and scenario. Then a sha256 manifest and a backup ZIP are written and independently re-verified (every file and every ZIP member) before the `ACCEPTED` marker is written.
- GPU runs are not bit-reproducible; a resumed batch therefore keeps completed runs and the single-commit check guards consistency. Runtime and peak memory are reported with each batch.

## 9. Documented limitations
- Fit-vs-test outage exposure differs for MAR/MNAR on some machines (long outages, associated with fit-test value drift interacting with the value-dependent mechanisms); training masks use fit rows only. Details and diagnostics: `RUNNER_H2.md`.
- LSTM-AE is a non-causal window autoencoder; SCCA-AD is causal in time. The two are compared as designed, not as architecture-matched ablations.
- Event masks are test-only stress tests whose rates are not empirically calibrated. 10 evaluation machines is a pilot-scale sample (27 for the journal extension).
- A single causal-fill policy is used for all models; "true values" oracle cells are not part of H2.

## Deviations log (append-only after the tag)
(empty)

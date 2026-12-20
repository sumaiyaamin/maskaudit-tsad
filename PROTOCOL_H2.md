# H2 protocol, v1 CANDIDATE (mask-trained models). Separate from PROTOCOL.md, which is unchanged.
Status: **v1 candidate, revision 6 (after review). NOT frozen.** It becomes binding only when the repository commit that contains it is tagged `protocol-h2-v1`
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
- **SCCA-AD extra hiding and the flag (exact behaviour).** In every SCCA-AD training epoch 20% of the observed entries are hidden at random (series level, seeds independent of the flag); u = 1 marks them. The model input is the causal fill computed under m_in = m_true x (1 - u), so a hidden entry carries the last still-visible value (training mean if none), and the mask input is m_in.
  - `actual`: the model sees m_in and the time-since-last-seen computed from m_in (and the attention bias from m_in). Hidden entries therefore look exactly like naturally missing ones (m_in = 0); the model cannot tell artificial from native or generated gaps.
  - `allobs`: the model is **completely mask-blind, including for the extra-hidden entries**: mask input 1, tsl 0, attention bias 0; it sees only the refilled values, so a hidden entry is indistinguishable from an observed one and its stale fill value must be reconstructed toward the true value.
  - In both flags u is used only as a loss weight, weight = m_true x (1 + gamma u) with the target the true value; u is never a model input. Hiding, fill, weights and training masks are identical in the two flags; only `model_inputs` differs. At test time no hiding is applied (mask = true test mask; scoring support from the true mask). LSTM-AE has no extra hiding. Pinned by a unit test.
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
- **Thresholds:** 0.99 quantile of normal validation scores. `clean` = validation with native gaps only (frozen); `matched` = validation masked with the test scenario's mechanism and nominal rate (label-free). **Event scenarios (event_leak, event_mild): `matched` is defined to be the clean threshold** (identical values; the rows stay in the grid so every scenario has the same 16 variants). Reason: the event masks are label-linked, so nothing derived from them, including their realised missing rate, may enter a threshold. The primary baselines in `results/baselines/` used the earlier rule (MCAR at the event mask's realised rate) for their event `matched` rows; those rows are not comparable with H2 and are not used in any H2 comparison (the re-scored baselines follow this rule).
- **Rows per training: 112** = 7 scenarios x 2 window rules x 2 supports x raw/calibrated x clean/matched thresholds, with PR-AUC (primary metric, with prevalence), ROC-AUC, false alarms per 1k, event recall and delay. PR-AUC, ROC-AUC, false alarms and event recall are always finite; **delay is NaN if and only if event recall is 0 (no event detected)**; otherwise it is finite and non-negative. Each row also carries the exact hash of the test mask (`test_mask_sha`) and of the matched validation mask (`val_mask_sha`).
- **Test scenarios:** none, mcar30, block30, mar30, mnar30 (rate 0.3 where applicable); test-only stress: event_leak (10% outside / 50% inside events; a leakage upper bound) and event_mild (5% / 15%).
- **matched / shifted / mixture** (analysis labels, no effect on fitting): matched = clean-none, mcar30-mcar, block30-block, mnar30-mnar; every other cell of a single-mechanism scheme is `shifted` (mar30 and the event scenarios have no matched scheme);
  `mixture`-trained models are labelled `mixture` and are not part of the matched/shifted contrasts.

## 6. Hypothesis H2 and primary analysis
- Unit of analysis = machine (10). Per machine, metrics are first averaged over the 3 seeds. Statistics: percentile bootstrap 95% CI of the mean over machines (5,000 resamples), two-sided Wilcoxon signed-rank test, Holm correction within each table.
- **Statistic:** delta = PR-AUC(flag `actual`) - PR-AUC(flag `allobs`), per machine and cell. H2 predicts delta > 0 when matched and delta < 0 (or smaller) when shifted.
- **Canonical primary row.** For every (machine, scheme, flag, seed, scenario) the primary PR-AUC is the single row **`LSTM-AE / window-mean / all / raw / clean threshold`** (`window_rule = window_mean`, `support = all`, `calibrated = False`, `thr_mode = clean`). PR-AUC is threshold-independent, so the `matched` twin carries the same value; the analysis code
  (`src/maskaudit/h2/analysis.py: canonical_rows`) selects the clean row, asserts that the matched twin exists and is identical (to 1e-12; otherwise it stops with an error) and discards it, so each cell is ONE observation and never two. Rationale for the cell: the most basic scoring configuration, so the flag effect is not mixed with the support and calibration pathways (separate factors, exploratory tables). **[REVIEW]**
- **[REVIEW] Primary contrasts (LSTM-AE, single-mechanism schemes only, scenarios none/mcar30/block30/mnar30):** delta = PR-AUC(actual) - PR-AUC(allobs) per cell, seeds averaged per machine first (a machine/scenario/flag with other than 3 seeds is an error). matched = mean of delta over the 4 diagonal cells; shifted = mean over the 12 off-diagonal cells; matched - shifted.
  mar30 (a mechanism no scheme was trained on) and the event scenarios are reported as separate exploratory tables, not inside "shifted".
- **Primary hypotheses and tests** (unit = machine, n = 10; one Holm family of exactly these 3 tests, alpha = 0.05):
  | contrast | predicted direction (H2) |
  |---|---|
  | matched | positive: the flag helps when training and test gaps match |
  | shifted | negative: the flag hurts under shift |
  | matched - shifted | positive |
  - **Three different objects, stated separately.** (a) **Null of the Wilcoxon signed-rank test:** the per-machine contrast values are independent draws from a distribution that is **symmetric about 0**. Rejection means the data are inconsistent with symmetry about 0; it is read as a location shift from 0 under the usual working assumption of a symmetric alternative, and no stronger. It is not a test of mean = 0. (b) **Hodges-Lehmann pseudomedian** (median of the Walsh averages of the 10 values): a point estimate of the location (pseudomedian) of the contrast. It is a descriptive companion, not a test statistic: a zero pseudomedian alone does not establish the symmetry null, and under symmetry the pseudomedian, median and mean coincide. (c) **Percentile bootstrap 95% CI** (5,000 resamples over machines): an interval for the **mean** of the contrast over machines. The three answer related but different questions and are all reported (`p`, `pseudomedian`, `mean` with `ci_lo/ci_hi` in the primary table). Inference concerns the 10 evaluation machines, a seeded sample of the 27 non-debug SMD machines.
  - **Ties, zeros and exactness.** The primary p-value is computed by our own function `analysis.signed_rank_exact_p`, NOT by relying on SciPy's `method="auto"` (whose behaviour with ties and zeros depends on SciPy version and n: in current SciPy, with ties or zeros, exhaustive permutations are used only for n <= 13 and the asymptotic method above that; without ties/zeros exact is used for n <= 50). Our function: differences exactly equal to 0 are discarded (n is reduced to the non-zero count); tied absolute values receive average ranks; the two-sided p is the share of **all 2^n sign assignments** (exhaustive enumeration, n <= 16 enforced, n = 10 here) whose statistic |W+ - n(n+1)/4| is at least as large as observed; if no non-zero difference remains, p = 1 (explicit branch). No asymptotic approximation is ever used. Unit tests compare it with an independently written brute-force reference (no ties, ties, zeros, ties plus zeros, heavy ties) and with SciPy for those cases (n <= 13, where SciPy's exhaustive path applies), so the result does not depend on SciPy version. The SciPy version is still recorded. Exact ties are not expected (differences of averaged PR-AUCs are continuous).
  - **Attainability under Holm** (exact two-sided minimum p for n non-zero differences is 2/2^n): n <= 5 can never give p < 0.05 (2/32 = 0.0625); n = 6 has minimum raw p 2/64 = 0.03125, which survives Holm only if it is the largest of the three p-values (factor 1; as the smallest p the adjusted value is 3 x 0.03125 = 0.09375, as the middle one 0.0625); n >= 7 has minimum 2/128, adjusted 0.046875 even as the smallest p, so it can pass at any Holm rank. A contrast that cannot pass is reported as not supported.
  - **Holm:** step-down Holm over exactly the 3 two-sided p-values (sorted ascending, adjusted p_(i) = max over j <= i of (3 - j + 1) p_(j), capped at 1), `maskaudit.stats.holm`.
  - **The tests are intentionally two-sided** (two-sided Wilcoxon signed-rank against zero location, as in the earlier protocol and the primary baseline analysis), although the predictions are directional: this audit must also detect an effect opposite to the prediction, and a one-sided test would hide it. The direction enters the decision rule instead of the test: a contrast is **supported** only if (1) its mean AND its pseudomedian have the predicted sign (the pseudomedian condition guards against a mean driven by one outlier machine), (2) its Holm-adjusted two-sided Wilcoxon p < 0.05 (Holm over exactly these 3 tests), and (3) its bootstrap 95% CI of the mean lies entirely on the predicted side of 0. A significant effect in the opposite direction is reported as contradicting H2. No one-sided p-values are computed. **[REVIEW: confirm two-sided]**
  - H2 as a whole is "supported" only if all three contrasts are supported; partial support is reported as such.
- Mixture-trained models: delta per scenario reported as its own table (both models); not part of the matched/shifted contrasts.
- **[REVIEW] SCCA-AD success rule** (mixture-trained `actual` models, primary cell, per machine after averaging seeds; paired by machine; percentile bootstrap over machines, 5,000 resamples, 95% CI; no multiplicity adjustment because both conditions must hold):
  - Shifted drop of a model = PR-AUC(`none`) minus the mean PR-AUC over {mcar30, block30, mnar30, mar30}. **D = (shifted drop of LSTM-AE) - (shifted drop of SCCA-AD).**
    Condition (i): the observed mean D >= 0.02 AND the lower bound of the bootstrap 95% CI of D > 0.02.
  - **N = PR-AUC(SCCA-AD, `none`) - PR-AUC(LSTM-AE, `none`).** Condition (ii) (non-inferiority): the lower bound of the bootstrap 95% CI of N > -0.02.
  - SCCA-AD is "supported" only if (i) and (ii) both hold; otherwise it is reported as not supported. Both conditions use the same 10 machines and the same seeds-averaged values.
- **Exploratory analyses.** Everything except the primary contrasts and the SCCA-AD rule above is labelled EXPLORATORY in every table and in the paper: separate Holm families across multiple secondary tables give no single global family-wise error guarantee, and no secondary result is presented as confirmatory.
- Exploratory (reported, not part of the success rule): the H1 scoring-support contrast, H3 clean vs matched thresholds, ROC-AUC, false alarms, event recall and delay, window-rule sensitivity, calibrated vs raw; ROC curve and confusion matrix (at the clean threshold) for the report.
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
- **Batch acceptance** (`scripts/check_h2_results.py --finalize`) requires: all 36 expected runs present exactly once and complete; no stray or temp files; each CSV has the full 112-row grid, finite scores/thresholds and finite PR-AUC, ROC-AUC, false-alarm and event-recall values, delay NaN only when event recall is 0 (and set otherwise; never negative or infinite), event scenarios with `matched` threshold equal to `clean`, correct machine/model/scheme/flag/seed and relation labels;
  run mode `eval`, protocol tag, clean tree and the frozen config in every JSON; a single git commit, protocol hash and PyTorch version across the batch; every `actual` run has an `allobs` partner (and vice versa) with identical initial-weight and training-mask hashes; different schemes have different mask hashes;
  the exact test-mask hash (and matched-validation-mask hash) is identical across every model, scheme and flag for the same seed and scenario, differs between seeds for the stochastic scenarios, and the `none` mask is a single mask; realised missing rates agree. Then a sha256 manifest and a backup ZIP are written and independently re-verified (every file and every ZIP member) before the `ACCEPTED` marker is written.
- GPU runs are not bit-reproducible; a resumed batch therefore keeps completed runs and the single-commit check guards consistency. Runtime and peak memory are reported with each batch.

## 9. Documented limitations
- Fit-vs-test outage exposure differs for MAR/MNAR on some machines (long outages, associated with fit-test value drift interacting with the value-dependent mechanisms); training masks use fit rows only. Details and diagnostics: `RUNNER_H2.md`.
- LSTM-AE is a non-causal window autoencoder; SCCA-AD is causal in time. The two are compared as designed, not as architecture-matched ablations.
- Event masks are test-only stress tests whose rates are not empirically calibrated. 10 evaluation machines is a pilot-scale sample (27 for the journal extension).
- A single causal-fill policy is used for all models; "true values" oracle cells are not part of H2.

## Deviations log (append-only after the tag)
(empty)

# HANDOFF - MaskAudit-TSAD (state as of 2026-12-19)

Repo: github.com/sumaiyaamin/maskaudit-tsad (private); local clone /home/claude/maskaudit-tsad. Sandbox has no torch/network: data download and torch runs happen on Colab.

## Goal
BRACU DNN course project, extended to a journal paper (no binding deadline; confirm with instructor). Factorial audit of missing data in normal-only time-series anomaly detection: value input (filled/true) x mask flag x scoring support. RQ0 mask-only at chance; H1 scoring vs fill; H2 mask flag helps when train/test gaps match, hurts under shift; H3 frozen vs recalibrated thresholds; RQ4 event-linked dropout.
Rubric: Springer Nature template, <=15 pages, must contain ROC-AUC curve, confusion matrix, feature correlation matrix.

## Hard rules
- No test labels for fitting/tuning/thresholds. No point adjustment in headline metrics.
- Never edit primary results or PROTOCOL.md (v0.2). Never pass --force to scripts/run_baselines.py. Verify: `cd results/baselines && sha256sum -c --quiet PRIMARY.sha256`.
- H2: window-mean = pre-registered primary scoring rule, last-timestep = sensitivity; machine-1-1 only for debugging/runtime profiling.
- Eval machines (fixed, do not redraw): machine-1-4,1-5,1-6,1-7,2-1,2-2,2-8,2-9,3-3,3-6 (rng 20261218). MNAR is a training scheme.
- Read result CSVs with keep_default_na=False, na_values=[""] (label "n/a" is real).
- Commit trailer: Co-Authored-By: Claude Sonnet 5.5 <noreply@anthropic.com> and Claude-Session line; use scratchpad for temp files; untrusted downloads in own dirs, python -I.

## Done
Primary SMD (27 machines x 3 seeds) + PSM; validated (0 failures). Sensitivities smd_train_ffill and smd_split_ffill_keepconst validated (0 failures), summarised, compared (scripts/compare_sensitivity.py -> results/summary_sensitivity/COMPARISON.md).
Robustness: train-calibration: same sign 98-100%, same Holm significance 95-100%, 2/178 primary-significant rows lost. keepconst: same sign 82-100%, 15/178 lost (mostly tiny IForest/mask-only rows; event_mild mask-only leak slightly stronger). Headline findings unchanged: support effect negative everywhere; fill dominates under MNAR; mask-only at chance for MCAR/block, informative for MNAR/event; H3 is miscalibration in either direction depending on detector.
H2 numpy core written and tested (41 tests pass): src/maskaudit/h2/{windows,calibration,train_masks}.py, tests/test_h2_core.py. PROTOCOL_H2.md updated to window-mean primary.

## Next (in order)
1. Torch models in src/maskaudit/h2/models.py: LSTM-AE (input = filled value + mask + time-since-last-seen; flag allobs sets mask=1, tsl=0) and SCCA-AD (per-channel shared dilated causal CNN, channel embeddings, cross-channel attention with logit bias lambda*log(observed share+eps), extra 20% hiding with weight 1+gamma*u, gamma=1).
2. scripts/run_h2.py reusing baseline preprocessing/mask seeds/thresholds; schemes {clean,mcar30,block30,mnar30,mixture} x flag {actual,allobs} x 10 machines x 3 seeds (300) + SCCA-AD mixture x 2 flags x 10 x 3 (60); score with both window rules and support calibration (5 coverage bins, normal validation windows masked 0-60%).
3. Colab pilot notebook (machine-1-1, debugging/runtime only); outputs in results/h2/.
4. Open questions for user: group size/hours, instructor's expectation of new architecture, mark values, deadline, literature 112 vs 106 included-study mismatch.

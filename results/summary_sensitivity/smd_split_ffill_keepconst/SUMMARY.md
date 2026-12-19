# Baseline summary (generated) - folder `smd_split_ffill_keepconst`

SMD: 27 machines (excluded: machine-1-1), seed-averaged, 3 seeds. Mean within-machine seed SD of PR-AUC: 0.0057. Channels dropped per machine (training-only rule): min 0, max 0.
CIs: bootstrap over machines. p: Wilcoxon signed-rank; p_holm: Holm within each table.

## RQ0 - mask-only detector vs chance (D)

| scen | family | metric | mean [95% CI] | p_holm | sig |
|---|---|---|---|---|---|
| block@10 | label_independent | roc_auc - 0.5 | -0.002 [-0.012, +0.008] | 1 |  |
| block@10 | label_independent | pr_auc - prevalence | +0.000 [-0.000, +0.001] | 1 |  |
| block@30 | label_independent | roc_auc - 0.5 | +0.011 [+0.003, +0.021] | 0.308 |  |
| block@30 | label_independent | pr_auc - prevalence | +0.001 [+0.001, +0.002] | 0.00857 | yes |
| block@50 | label_independent | roc_auc - 0.5 | +0.000 [-0.006, +0.006] | 1 |  |
| block@50 | label_independent | pr_auc - prevalence | +0.001 [-0.000, +0.001] | 1 |  |
| event_leak | label_correlated | roc_auc - 0.5 | +0.500 [+0.500, +0.500] | 4.17e-07 | yes |
| event_leak | label_correlated | pr_auc - prevalence | +0.959 [+0.944, +0.972] | 4.17e-07 | yes |
| event_mild | label_correlated | roc_auc - 0.5 | +0.430 [+0.429, +0.432] | 4.17e-07 | yes |
| event_mild | label_correlated | pr_auc - prevalence | +0.459 [+0.420, +0.495] | 4.17e-07 | yes |
| mar@10 | value_dependent | roc_auc - 0.5 | +0.084 [+0.029, +0.138] | 0.115 |  |
| mar@10 | value_dependent | pr_auc - prevalence | +0.109 [+0.055, +0.174] | 0.000357 | yes |
| mar@30 | value_dependent | roc_auc - 0.5 | +0.082 [+0.022, +0.142] | 0.257 |  |
| mar@30 | value_dependent | pr_auc - prevalence | +0.079 [+0.034, +0.139] | 1.72e-05 | yes |
| mar@50 | value_dependent | roc_auc - 0.5 | +0.079 [+0.019, +0.139] | 0.289 |  |
| mar@50 | value_dependent | pr_auc - prevalence | +0.046 [+0.019, +0.083] | 0.000133 | yes |
| mcar@10 | label_independent | roc_auc - 0.5 | +0.001 [-0.002, +0.004] | 1 |  |
| mcar@10 | label_independent | pr_auc - prevalence | +0.000 [+0.000, +0.001] | 0.289 |  |
| mcar@30 | label_independent | roc_auc - 0.5 | -0.004 [-0.007, -0.001] | 0.289 |  |
| mcar@30 | label_independent | pr_auc - prevalence | -0.000 [-0.000, +0.000] | 1 |  |
| mcar@50 | label_independent | roc_auc - 0.5 | -0.000 [-0.003, +0.002] | 1 |  |
| mcar@50 | label_independent | pr_auc - prevalence | +0.000 [+0.000, +0.001] | 0.21 |  |
| mnar@10 | value_dependent | roc_auc - 0.5 | +0.220 [+0.176, +0.264] | 1.07e-06 | yes |
| mnar@10 | value_dependent | pr_auc - prevalence | +0.133 [+0.085, +0.187] | 2.4e-06 | yes |
| mnar@30 | value_dependent | roc_auc - 0.5 | +0.152 [+0.100, +0.204] | 0.000133 | yes |
| mnar@30 | value_dependent | pr_auc - prevalence | +0.060 [+0.035, +0.089] | 4.59e-06 | yes |
| mnar@50 | value_dependent | roc_auc - 0.5 | +0.107 [+0.052, +0.161] | 0.0229 | yes |
| mnar@50 | value_dependent | pr_auc - prevalence | +0.031 [+0.016, +0.048] | 0.000242 | yes |


## H1 - single-switch effects on PR-AUC, PCA (B)
(support_effect = score observed entries only with true values; fill_effect = filled values, score all)

| scen | family | quantity | mean [95% CI] | p_holm | sig |
|---|---|---|---|---|---|
| block@10 | label_independent | support_effect | -0.007 [-0.011, -0.003] | 0.00215 | yes |
| block@10 | label_independent | fill_effect | -0.001 [-0.008, +0.006] | 1 |  |
| block@10 | label_independent | H1: |support| - |fill| | -0.006 [-0.012, +0.001] | 1 |  |
| block@30 | label_independent | support_effect | -0.020 [-0.030, -0.011] | 0.00144 | yes |
| block@30 | label_independent | fill_effect | +0.006 [-0.010, +0.025] | 1 |  |
| block@30 | label_independent | H1: |support| - |fill| | -0.009 [-0.026, +0.007] | 1 |  |
| block@50 | label_independent | support_effect | -0.040 [-0.055, -0.028] | 1.25e-06 | yes |
| block@50 | label_independent | fill_effect | +0.002 [-0.017, +0.022] | 1 |  |
| block@50 | label_independent | H1: |support| - |fill| | +0.004 [-0.016, +0.024] | 1 |  |
| event_leak | label_correlated | support_effect | -0.021 [-0.036, -0.004] | 0.00163 | yes |
| event_leak | label_correlated | fill_effect | +0.051 [+0.033, +0.073] | 6.23e-05 | yes |
| event_leak | label_correlated | H1: |support| - |fill| | -0.021 [-0.046, +0.003] | 1 |  |
| event_mild | label_correlated | support_effect | -0.001 [-0.009, +0.012] | 0.00557 | yes |
| event_mild | label_correlated | fill_effect | +0.018 [+0.010, +0.027] | 6.03e-06 | yes |
| event_mild | label_correlated | H1: |support| - |fill| | -0.006 [-0.020, +0.009] | 1 |  |
| mar@10 | value_dependent | support_effect | -0.055 [-0.100, -0.024] | 0.000275 | yes |
| mar@10 | value_dependent | fill_effect | -0.013 [-0.035, +0.006] | 1 |  |
| mar@10 | value_dependent | H1: |support| - |fill| | +0.027 [-0.009, +0.071] | 1 |  |
| mar@30 | value_dependent | support_effect | -0.076 [-0.124, -0.038] | 0.000153 | yes |
| mar@30 | value_dependent | fill_effect | -0.027 [-0.052, -0.005] | 1 |  |
| mar@30 | value_dependent | H1: |support| - |fill| | +0.034 [-0.009, +0.085] | 1 |  |
| mar@50 | value_dependent | support_effect | -0.092 [-0.143, -0.048] | 0.00107 | yes |
| mar@50 | value_dependent | fill_effect | -0.029 [-0.051, -0.007] | 1 |  |
| mar@50 | value_dependent | H1: |support| - |fill| | +0.050 [+0.004, +0.103] | 1 |  |
| mcar@10 | label_independent | support_effect | -0.007 [-0.010, -0.004] | 0.000275 | yes |
| mcar@10 | label_independent | fill_effect | +0.003 [-0.003, +0.011] | 1 |  |
| mcar@10 | label_independent | H1: |support| - |fill| | -0.003 [-0.010, +0.004] | 1 |  |
| mcar@30 | label_independent | support_effect | -0.020 [-0.030, -0.013] | 1.65e-05 | yes |
| mcar@30 | label_independent | fill_effect | +0.009 [-0.001, +0.023] | 1 |  |
| mcar@30 | label_independent | H1: |support| - |fill| | +0.002 [-0.012, +0.014] | 1 |  |
| mcar@50 | label_independent | support_effect | -0.041 [-0.055, -0.028] | 1.25e-06 | yes |
| mcar@50 | label_independent | fill_effect | +0.014 [+0.000, +0.031] | 1 |  |
| mcar@50 | label_independent | H1: |support| - |fill| | +0.015 [-0.002, +0.033] | 1 |  |
| mnar@10 | value_dependent | support_effect | -0.063 [-0.104, -0.030] | 0.00163 | yes |
| mnar@10 | value_dependent | fill_effect | -0.186 [-0.274, -0.108] | 0.00124 | yes |
| mnar@10 | value_dependent | H1: |support| - |fill| | -0.131 [-0.216, -0.059] | 0.0162 | yes |
| mnar@30 | value_dependent | support_effect | -0.086 [-0.128, -0.049] | 0.00046 | yes |
| mnar@30 | value_dependent | fill_effect | -0.199 [-0.287, -0.122] | 0.00046 | yes |
| mnar@30 | value_dependent | H1: |support| - |fill| | -0.121 [-0.204, -0.047] | 0.0874 |  |
| mnar@50 | value_dependent | support_effect | -0.112 [-0.156, -0.071] | 4.93e-05 | yes |
| mnar@50 | value_dependent | fill_effect | -0.234 [-0.325, -0.149] | 0.000325 | yes |
| mnar@50 | value_dependent | H1: |support| - |fill| | -0.132 [-0.211, -0.060] | 0.0566 |  |


Variance fractions (within-machine SS of PR-AUC over the 2x2 values x support cells):

| scen | family | var_values(fill) | var_support | var_interaction | var_machine_specific |
|---|---|---|---|---|---|
| block@10 | label_independent | 0.0 | 0.077 | 0.004 | 0.918 |
| block@30 | label_independent | 0.024 | 0.124 | 0.001 | 0.852 |
| block@50 | label_independent | 0.006 | 0.3 | 0.003 | 0.691 |
| event_leak | label_correlated | 0.335 | 0.083 | 0.001 | 0.58 |
| event_mild | label_correlated | 0.148 | 0.008 | 0.005 | 0.839 |
| mar@10 | value_dependent | 0.005 | 0.079 | 0.031 | 0.886 |
| mar@30 | value_dependent | 0.003 | 0.149 | 0.018 | 0.83 |
| mar@50 | value_dependent | 0.003 | 0.192 | 0.016 | 0.789 |
| mcar@10 | label_independent | 0.027 | 0.112 | 0.0 | 0.861 |
| mcar@30 | label_independent | 0.058 | 0.227 | 0.0 | 0.714 |
| mcar@50 | label_independent | 0.054 | 0.348 | 0.001 | 0.598 |
| mnar@10 | value_dependent | 0.354 | 0.033 | 0.001 | 0.612 |
| mnar@30 | value_dependent | 0.376 | 0.058 | 0.002 | 0.564 |
| mnar@50 | value_dependent | 0.4 | 0.064 | 0.009 | 0.527 |


## Change against the gap-free reference, deployable cells, PR-AUC (A)

| model | values | support | scen | mean [95% CI] | p_holm | sig |
|---|---|---|---|---|---|---|
| iforest | filled | all | block@10 | +0.004 [+0.001, +0.006] | 0.84 |  |
| iforest | filled | all | block@30 | +0.018 [+0.010, +0.026] | 0.0169 | yes |
| iforest | filled | all | block@50 | +0.023 [+0.011, +0.036] | 0.04 | yes |
| iforest | filled | all | event_leak | +0.006 [+0.000, +0.013] | 1 |  |
| iforest | filled | all | event_mild | +0.003 [+0.001, +0.005] | 0.84 |  |
| iforest | filled | all | mar@10 | -0.030 [-0.077, +0.003] | 1 |  |
| iforest | filled | all | mar@30 | -0.010 [-0.057, +0.031] | 1 |  |
| iforest | filled | all | mar@50 | -0.032 [-0.078, +0.003] | 1 |  |
| iforest | filled | all | mcar@10 | +0.005 [+0.003, +0.007] | 2.73e-05 | yes |
| iforest | filled | all | mcar@30 | +0.012 [+0.007, +0.018] | 0.000506 | yes |
| iforest | filled | all | mcar@50 | +0.023 [+0.014, +0.033] | 2.73e-05 | yes |
| iforest | filled | all | mnar@10 | -0.117 [-0.188, -0.064] | 0.000416 | yes |
| iforest | filled | all | mnar@30 | -0.134 [-0.208, -0.074] | 0.000345 | yes |
| iforest | filled | all | mnar@50 | -0.146 [-0.221, -0.082] | 0.00105 | yes |
| mask_only | none | n/a | block@10 | +0.000 [-0.000, +0.001] | 1 |  |
| mask_only | none | n/a | block@30 | +0.001 [+0.001, +0.002] | 0.0707 |  |
| mask_only | none | n/a | block@50 | +0.001 [-0.000, +0.001] | 1 |  |
| mask_only | none | n/a | event_leak | +0.959 [+0.944, +0.972] | 2.92e-06 | yes |
| mask_only | none | n/a | event_mild | +0.459 [+0.420, +0.495] | 2.92e-06 | yes |
| mask_only | none | n/a | mar@10 | +0.109 [+0.055, +0.174] | 0.00302 | yes |
| mask_only | none | n/a | mar@30 | +0.079 [+0.034, +0.139] | 0.000142 | yes |
| mask_only | none | n/a | mar@50 | +0.046 [+0.019, +0.083] | 0.00105 | yes |
| mask_only | none | n/a | mcar@10 | +0.000 [+0.000, +0.001] | 1 |  |
| mask_only | none | n/a | mcar@30 | -0.000 [-0.000, +0.000] | 1 |  |
| mask_only | none | n/a | mcar@50 | +0.000 [+0.000, +0.001] | 1 |  |
| mask_only | none | n/a | mnar@10 | +0.133 [+0.085, +0.187] | 1.92e-05 | yes |
| mask_only | none | n/a | mnar@30 | +0.060 [+0.035, +0.089] | 3.76e-05 | yes |
| mask_only | none | n/a | mnar@50 | +0.031 [+0.016, +0.048] | 0.00199 | yes |
| pca | filled | all | block@10 | -0.001 [-0.008, +0.006] | 1 |  |
| pca | filled | all | block@30 | +0.006 [-0.010, +0.025] | 1 |  |
| pca | filled | all | block@50 | +0.002 [-0.017, +0.022] | 1 |  |
| pca | filled | all | event_leak | +0.051 [+0.033, +0.073] | 0.000142 | yes |
| pca | filled | all | event_mild | +0.018 [+0.010, +0.027] | 1.38e-05 | yes |
| pca | filled | all | mar@10 | -0.013 [-0.035, +0.006] | 1 |  |
| pca | filled | all | mar@30 | -0.027 [-0.052, -0.005] | 1 |  |
| pca | filled | all | mar@50 | -0.029 [-0.051, -0.007] | 1 |  |
| pca | filled | all | mcar@10 | +0.003 [-0.003, +0.011] | 1 |  |
| pca | filled | all | mcar@30 | +0.009 [-0.001, +0.023] | 1 |  |
| pca | filled | all | mcar@50 | +0.014 [+0.000, +0.031] | 1 |  |
| pca | filled | all | mnar@10 | -0.186 [-0.274, -0.108] | 0.00272 | yes |
| pca | filled | all | mnar@30 | -0.199 [-0.287, -0.122] | 0.00105 | yes |
| pca | filled | all | mnar@50 | -0.234 [-0.325, -0.149] | 0.000727 | yes |
| pca | filled | observed | block@10 | -0.005 [-0.010, -0.000] | 1 |  |
| pca | filled | observed | block@30 | -0.010 [-0.024, +0.004] | 1 |  |
| pca | filled | observed | block@50 | -0.031 [-0.048, -0.015] | 0.0778 |  |
| pca | filled | observed | event_leak | +0.024 [+0.003, +0.047] | 1 |  |
| pca | filled | observed | event_mild | +0.012 [+0.002, +0.025] | 1 |  |
| pca | filled | observed | mar@10 | -0.026 [-0.043, -0.008] | 0.719 |  |
| pca | filled | observed | mar@30 | -0.064 [-0.093, -0.036] | 0.0247 | yes |
| pca | filled | observed | mar@50 | -0.079 [-0.113, -0.047] | 0.0131 | yes |
| pca | filled | observed | mcar@10 | -0.003 [-0.008, +0.002] | 1 |  |
| pca | filled | observed | mcar@30 | -0.010 [-0.022, +0.002] | 1 |  |
| pca | filled | observed | mcar@50 | -0.024 [-0.042, -0.007] | 1 |  |
| pca | filled | observed | mnar@10 | -0.231 [-0.317, -0.151] | 0.000345 | yes |
| pca | filled | observed | mnar@30 | -0.261 [-0.347, -0.183] | 5.04e-05 | yes |
| pca | filled | observed | mnar@50 | -0.284 [-0.372, -0.200] | 2.73e-05 | yes |


## H3 - thresholds (C), PCA filled/all and IForest

| model | metric | scen | contrast | mean [95% CI] | p_holm | sig |
|---|---|---|---|---|---|---|
| iforest | fa_per_1k | block@10 | frozen: scenario - gap-free | -0.581 [-1.211, +0.185] | 0.509 |  |
| iforest | fa_per_1k | block@10 | recalibrated - frozen (same scenario) | +5.227 [+1.729, +10.315] | 0.000524 | yes |
| iforest | fa_per_1k | block@30 | frozen: scenario - gap-free | -2.250 [-3.692, -0.741] | 0.211 |  |
| iforest | fa_per_1k | block@30 | recalibrated - frozen (same scenario) | +19.915 [+6.046, +39.038] | 5.33e-05 | yes |
| iforest | fa_per_1k | block@50 | frozen: scenario - gap-free | -2.889 [-5.162, -0.447] | 0.485 |  |
| iforest | fa_per_1k | block@50 | recalibrated - frozen (same scenario) | +31.687 [+9.328, +62.312] | 2.5e-06 | yes |
| iforest | fa_per_1k | event_leak | frozen: scenario - gap-free | -0.583 [-1.049, -0.100] | 0.455 |  |
| iforest | fa_per_1k | event_leak | recalibrated - frozen (same scenario) | +3.721 [+1.394, +7.105] | 0.00598 | yes |
| iforest | fa_per_1k | event_mild | frozen: scenario - gap-free | -0.266 [-0.520, +0.000] | 1 |  |
| iforest | fa_per_1k | event_mild | recalibrated - frozen (same scenario) | +1.845 [+0.551, +3.970] | 0.209 |  |
| iforest | fa_per_1k | mar@10 | frozen: scenario - gap-free | -4.343 [-6.597, -2.171] | 0.0367 | yes |
| iforest | fa_per_1k | mar@10 | recalibrated - frozen (same scenario) | +16.343 [+8.265, +26.255] | 2.5e-06 | yes |
| iforest | fa_per_1k | mar@30 | frozen: scenario - gap-free | -8.370 [-11.115, -5.751] | 2.21e-05 | yes |
| iforest | fa_per_1k | mar@30 | recalibrated - frozen (same scenario) | +34.813 [+18.129, +54.213] | 2.5e-06 | yes |
| iforest | fa_per_1k | mar@50 | frozen: scenario - gap-free | -15.737 [-24.375, -10.097] | 4.71e-06 | yes |
| iforest | fa_per_1k | mar@50 | recalibrated - frozen (same scenario) | +46.715 [+26.478, +69.440] | 2.5e-06 | yes |
| iforest | fa_per_1k | mcar@10 | frozen: scenario - gap-free | -0.622 [-1.099, -0.137] | 0.964 |  |
| iforest | fa_per_1k | mcar@10 | recalibrated - frozen (same scenario) | +3.749 [+1.324, +7.431] | 0.0367 | yes |
| iforest | fa_per_1k | mcar@30 | frozen: scenario - gap-free | -1.588 [-2.826, -0.306] | 0.567 |  |
| iforest | fa_per_1k | mcar@30 | recalibrated - frozen (same scenario) | +10.383 [+3.717, +19.332] | 0.00598 | yes |
| iforest | fa_per_1k | mcar@50 | frozen: scenario - gap-free | -2.210 [-4.214, -0.074] | 0.509 |  |
| iforest | fa_per_1k | mcar@50 | recalibrated - frozen (same scenario) | +20.429 [+5.901, +40.463] | 0.00522 | yes |
| iforest | fa_per_1k | mnar@10 | frozen: scenario - gap-free | -16.110 [-21.986, -10.877] | 2.5e-06 | yes |
| iforest | fa_per_1k | mnar@10 | recalibrated - frozen (same scenario) | +69.009 [+29.824, +118.316] | 2.5e-06 | yes |
| iforest | fa_per_1k | mnar@30 | frozen: scenario - gap-free | -24.273 [-34.534, -15.255] | 2.5e-06 | yes |
| iforest | fa_per_1k | mnar@30 | recalibrated - frozen (same scenario) | +82.927 [+37.121, +139.602] | 2.5e-06 | yes |
| iforest | fa_per_1k | mnar@50 | frozen: scenario - gap-free | -33.856 [-56.393, -18.120] | 2.5e-06 | yes |
| iforest | fa_per_1k | mnar@50 | recalibrated - frozen (same scenario) | +93.670 [+41.623, +155.222] | 2.5e-06 | yes |
| iforest | event_recall | block@10 | frozen: scenario - gap-free | -0.018 [-0.035, -0.003] | 0.862 |  |
| iforest | event_recall | block@10 | recalibrated - frozen (same scenario) | +0.013 [+0.005, +0.022] | 0.633 |  |
| iforest | event_recall | block@30 | frozen: scenario - gap-free | -0.086 [-0.128, -0.049] | 0.0492 | yes |
| iforest | event_recall | block@30 | recalibrated - frozen (same scenario) | +0.055 [+0.032, +0.081] | 0.0275 | yes |
| iforest | event_recall | block@50 | frozen: scenario - gap-free | -0.166 [-0.232, -0.103] | 0.00911 | yes |
| iforest | event_recall | block@50 | recalibrated - frozen (same scenario) | +0.072 [+0.040, +0.108] | 0.0388 | yes |
| iforest | event_recall | event_leak | frozen: scenario - gap-free | -0.100 [-0.156, -0.052] | 0.0388 | yes |
| iforest | event_recall | event_leak | recalibrated - frozen (same scenario) | +0.010 [+0.002, +0.019] | 1 |  |
| iforest | event_recall | event_mild | frozen: scenario - gap-free | -0.021 [-0.039, -0.004] | 1 |  |
| iforest | event_recall | event_mild | recalibrated - frozen (same scenario) | +0.008 [+0.001, +0.016] | 1 |  |
| iforest | event_recall | mar@10 | frozen: scenario - gap-free | -0.075 [-0.136, -0.030] | 0.171 |  |
| iforest | event_recall | mar@10 | recalibrated - frozen (same scenario) | +0.082 [+0.039, +0.132] | 0.081 |  |
| iforest | event_recall | mar@30 | frozen: scenario - gap-free | -0.189 [-0.275, -0.112] | 0.013 | yes |
| iforest | event_recall | mar@30 | recalibrated - frozen (same scenario) | +0.169 [+0.098, +0.252] | 0.019 | yes |
| iforest | event_recall | mar@50 | frozen: scenario - gap-free | -0.253 [-0.340, -0.172] | 0.00213 | yes |
| iforest | event_recall | mar@50 | recalibrated - frozen (same scenario) | +0.187 [+0.111, +0.274] | 0.00308 | yes |
| iforest | event_recall | mcar@10 | frozen: scenario - gap-free | -0.020 [-0.041, -0.004] | 1 |  |
| iforest | event_recall | mcar@10 | recalibrated - frozen (same scenario) | +0.011 [+0.004, +0.020] | 0.633 |  |
| iforest | event_recall | mcar@30 | frozen: scenario - gap-free | -0.050 [-0.080, -0.025] | 0.171 |  |
| iforest | event_recall | mcar@30 | recalibrated - frozen (same scenario) | +0.026 [+0.011, +0.043] | 0.209 |  |
| iforest | event_recall | mcar@50 | frozen: scenario - gap-free | -0.099 [-0.158, -0.050] | 0.0783 |  |
| iforest | event_recall | mcar@50 | recalibrated - frozen (same scenario) | +0.046 [+0.021, +0.074] | 0.137 |  |
| iforest | event_recall | mnar@10 | frozen: scenario - gap-free | -0.398 [-0.509, -0.285] | 0.00149 | yes |
| iforest | event_recall | mnar@10 | recalibrated - frozen (same scenario) | +0.249 [+0.161, +0.336] | 0.00911 | yes |
| iforest | event_recall | mnar@30 | frozen: scenario - gap-free | -0.521 [-0.624, -0.412] | 0.000766 | yes |
| iforest | event_recall | mnar@30 | recalibrated - frozen (same scenario) | +0.299 [+0.218, +0.385] | 0.00112 | yes |
| iforest | event_recall | mnar@50 | frozen: scenario - gap-free | -0.553 [-0.649, -0.449] | 0.000766 | yes |
| iforest | event_recall | mnar@50 | recalibrated - frozen (same scenario) | +0.327 [+0.236, +0.428] | 0.00112 | yes |
| pca | fa_per_1k | block@10 | frozen: scenario - gap-free | +16.294 [+11.131, +21.558] | 0.00117 | yes |
| pca | fa_per_1k | block@10 | recalibrated - frozen (same scenario) | -69.799 [-109.741, -34.359] | 4.71e-06 | yes |
| pca | fa_per_1k | block@30 | frozen: scenario - gap-free | +42.757 [+29.710, +56.164] | 1.13e-05 | yes |
| pca | fa_per_1k | block@30 | recalibrated - frozen (same scenario) | -130.133 [-195.403, -72.227] | 0.00112 | yes |
| pca | fa_per_1k | block@50 | frozen: scenario - gap-free | +62.116 [+43.548, +81.077] | 6.88e-06 | yes |
| pca | fa_per_1k | block@50 | recalibrated - frozen (same scenario) | -157.742 [-232.069, -92.570] | 0.00112 | yes |
| pca | fa_per_1k | event_leak | frozen: scenario - gap-free | +10.426 [+6.946, +14.229] | 0.00112 | yes |
| pca | fa_per_1k | event_leak | recalibrated - frozen (same scenario) | -46.520 [-75.472, -21.902] | 0.00112 | yes |
| pca | fa_per_1k | event_mild | frozen: scenario - gap-free | +5.367 [+3.573, +7.337] | 0.00149 | yes |
| pca | fa_per_1k | event_mild | recalibrated - frozen (same scenario) | -28.102 [-47.786, -12.351] | 0.00213 | yes |
| pca | fa_per_1k | mar@10 | frozen: scenario - gap-free | +8.396 [+4.707, +12.545] | 0.00238 | yes |
| pca | fa_per_1k | mar@10 | recalibrated - frozen (same scenario) | -60.076 [-95.944, -28.815] | 0.00149 | yes |
| pca | fa_per_1k | mar@30 | frozen: scenario - gap-free | +23.962 [+14.713, +34.248] | 3.05e-05 | yes |
| pca | fa_per_1k | mar@30 | recalibrated - frozen (same scenario) | -87.851 [-137.470, -44.685] | 0.00156 | yes |
| pca | fa_per_1k | mar@50 | frozen: scenario - gap-free | +41.302 [+27.804, +56.129] | 4.11e-05 | yes |
| pca | fa_per_1k | mar@50 | recalibrated - frozen (same scenario) | -125.528 [-179.929, -74.255] | 0.00112 | yes |
| pca | fa_per_1k | mcar@10 | frozen: scenario - gap-free | +10.317 [+6.878, +14.045] | 4.71e-06 | yes |
| pca | fa_per_1k | mcar@10 | recalibrated - frozen (same scenario) | -46.591 [-77.925, -20.735] | 0.00112 | yes |
| pca | fa_per_1k | mcar@30 | frozen: scenario - gap-free | +27.887 [+18.842, +37.621] | 6.88e-06 | yes |
| pca | fa_per_1k | mcar@30 | recalibrated - frozen (same scenario) | -86.232 [-135.350, -44.302] | 0.00112 | yes |
| pca | fa_per_1k | mcar@50 | frozen: scenario - gap-free | +42.748 [+28.962, +57.167] | 4.71e-06 | yes |
| pca | fa_per_1k | mcar@50 | recalibrated - frozen (same scenario) | -120.555 [-184.239, -65.693] | 0.00112 | yes |
| pca | fa_per_1k | mnar@10 | frozen: scenario - gap-free | -4.489 [-9.632, +0.837] | 1 |  |
| pca | fa_per_1k | mnar@10 | recalibrated - frozen (same scenario) | +14.925 [-13.223, +48.769] | 1 |  |
| pca | fa_per_1k | mnar@30 | frozen: scenario - gap-free | -13.358 [-24.302, -3.477] | 0.567 |  |
| pca | fa_per_1k | mnar@30 | recalibrated - frozen (same scenario) | +13.302 [-18.141, +47.611] | 1 |  |
| pca | fa_per_1k | mnar@50 | frozen: scenario - gap-free | -16.743 [-30.358, -4.017] | 0.533 |  |
| pca | fa_per_1k | mnar@50 | recalibrated - frozen (same scenario) | +21.976 [-13.010, +58.054] | 1 |  |
| pca | event_recall | block@10 | frozen: scenario - gap-free | +0.019 [+0.004, +0.039] | 1 |  |
| pca | event_recall | block@10 | recalibrated - frozen (same scenario) | -0.020 [-0.037, -0.006] | 1 |  |
| pca | event_recall | block@30 | frozen: scenario - gap-free | +0.026 [-0.005, +0.068] | 1 |  |
| pca | event_recall | block@30 | recalibrated - frozen (same scenario) | -0.043 [-0.065, -0.022] | 0.118 |  |
| pca | event_recall | block@50 | frozen: scenario - gap-free | +0.021 [-0.010, +0.062] | 1 |  |
| pca | event_recall | block@50 | recalibrated - frozen (same scenario) | -0.078 [-0.118, -0.043] | 0.0388 | yes |
| pca | event_recall | event_leak | frozen: scenario - gap-free | +0.028 [-0.001, +0.065] | 1 |  |
| pca | event_recall | event_leak | recalibrated - frozen (same scenario) | -0.011 [-0.021, -0.003] | 0.862 |  |
| pca | event_recall | event_mild | frozen: scenario - gap-free | +0.025 [+0.004, +0.055] | 1 |  |
| pca | event_recall | event_mild | recalibrated - frozen (same scenario) | -0.009 [-0.017, -0.002] | 1 |  |
| pca | event_recall | mar@10 | frozen: scenario - gap-free | +0.006 [-0.001, +0.016] | 1 |  |
| pca | event_recall | mar@10 | recalibrated - frozen (same scenario) | -0.020 [-0.034, -0.007] | 0.862 |  |
| pca | event_recall | mar@30 | frozen: scenario - gap-free | +0.009 [-0.009, +0.033] | 1 |  |
| pca | event_recall | mar@30 | recalibrated - frozen (same scenario) | -0.036 [-0.061, -0.015] | 0.485 |  |
| pca | event_recall | mar@50 | frozen: scenario - gap-free | +0.000 [-0.030, +0.036] | 1 |  |
| pca | event_recall | mar@50 | recalibrated - frozen (same scenario) | -0.069 [-0.099, -0.040] | 0.0388 | yes |
| pca | event_recall | mcar@10 | frozen: scenario - gap-free | +0.020 [+0.003, +0.043] | 1 |  |
| pca | event_recall | mcar@10 | recalibrated - frozen (same scenario) | -0.014 [-0.027, -0.004] | 1 |  |
| pca | event_recall | mcar@30 | frozen: scenario - gap-free | +0.031 [+0.003, +0.068] | 1 |  |
| pca | event_recall | mcar@30 | recalibrated - frozen (same scenario) | -0.021 [-0.036, -0.009] | 0.337 |  |
| pca | event_recall | mcar@50 | frozen: scenario - gap-free | +0.033 [+0.001, +0.077] | 1 |  |
| pca | event_recall | mcar@50 | recalibrated - frozen (same scenario) | -0.032 [-0.054, -0.013] | 0.233 |  |
| pca | event_recall | mnar@10 | frozen: scenario - gap-free | -0.334 [-0.470, -0.207] | 0.019 | yes |
| pca | event_recall | mnar@10 | recalibrated - frozen (same scenario) | +0.128 [+0.041, +0.224] | 0.635 |  |
| pca | event_recall | mnar@30 | frozen: scenario - gap-free | -0.397 [-0.536, -0.260] | 0.00628 | yes |
| pca | event_recall | mnar@30 | recalibrated - frozen (same scenario) | +0.104 [+0.034, +0.180] | 1 |  |
| pca | event_recall | mnar@50 | frozen: scenario - gap-free | -0.415 [-0.555, -0.274] | 0.00448 | yes |
| pca | event_recall | mnar@50 | recalibrated - frozen (same scenario) | +0.103 [+0.038, +0.173] | 0.209 |  |

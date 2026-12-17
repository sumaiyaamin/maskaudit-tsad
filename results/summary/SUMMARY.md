# Baseline summary (generated)

SMD: 27 machines (excluded: machine-1-1), seed-averaged, 3 seeds. Mean within-machine seed SD of PR-AUC: 0.0058. Channels dropped per machine (training-only rule): min 2, max 10.
CIs: bootstrap over machines. p: Wilcoxon signed-rank; p_holm: Holm within each table.

## RQ0 - mask-only detector vs chance (D)

| scen | family | metric | mean [95% CI] | p_holm | sig |
|---|---|---|---|---|---|
| block@10 | label_independent | roc_auc - 0.5 | +0.001 [-0.005, +0.008] | 1 |  |
| block@10 | label_independent | pr_auc - prevalence | +0.001 [+0.000, +0.002] | 0.178 |  |
| block@30 | label_independent | roc_auc - 0.5 | -0.005 [-0.014, +0.003] | 1 |  |
| block@30 | label_independent | pr_auc - prevalence | +0.000 [-0.000, +0.001] | 1 |  |
| block@50 | label_independent | roc_auc - 0.5 | +0.012 [+0.003, +0.022] | 0.071 |  |
| block@50 | label_independent | pr_auc - prevalence | +0.001 [+0.001, +0.002] | 0.000193 | yes |
| event_leak | label_correlated | roc_auc - 0.5 | +0.500 [+0.500, +0.500] | 4.17e-07 | yes |
| event_leak | label_correlated | pr_auc - prevalence | +0.956 [+0.942, +0.968] | 4.17e-07 | yes |
| event_mild | label_correlated | roc_auc - 0.5 | +0.408 [+0.405, +0.411] | 4.17e-07 | yes |
| event_mild | label_correlated | pr_auc - prevalence | +0.384 [+0.342, +0.424] | 4.17e-07 | yes |
| mar@10 | value_dependent | roc_auc - 0.5 | +0.086 [+0.032, +0.139] | 0.0774 |  |
| mar@10 | value_dependent | pr_auc - prevalence | +0.106 [+0.053, +0.169] | 0.000336 | yes |
| mar@30 | value_dependent | roc_auc - 0.5 | +0.082 [+0.022, +0.142] | 0.178 |  |
| mar@30 | value_dependent | pr_auc - prevalence | +0.075 [+0.032, +0.133] | 2.19e-05 | yes |
| mar@50 | value_dependent | roc_auc - 0.5 | +0.079 [+0.019, +0.138] | 0.196 |  |
| mar@50 | value_dependent | pr_auc - prevalence | +0.043 [+0.017, +0.079] | 0.000152 | yes |
| mcar@10 | label_independent | roc_auc - 0.5 | +0.001 [-0.001, +0.004] | 1 |  |
| mcar@10 | label_independent | pr_auc - prevalence | +0.000 [+0.000, +0.001] | 0.178 |  |
| mcar@30 | label_independent | roc_auc - 0.5 | +0.000 [-0.002, +0.003] | 1 |  |
| mcar@30 | label_independent | pr_auc - prevalence | +0.000 [-0.000, +0.000] | 0.668 |  |
| mcar@50 | label_independent | roc_auc - 0.5 | +0.002 [-0.000, +0.005] | 0.668 |  |
| mcar@50 | label_independent | pr_auc - prevalence | +0.001 [+0.000, +0.001] | 0.00277 | yes |
| mnar@10 | value_dependent | roc_auc - 0.5 | +0.224 [+0.178, +0.269] | 1.07e-06 | yes |
| mnar@10 | value_dependent | pr_auc - prevalence | +0.137 [+0.089, +0.191] | 2.4e-06 | yes |
| mnar@30 | value_dependent | roc_auc - 0.5 | +0.155 [+0.103, +0.208] | 0.000152 | yes |
| mnar@30 | value_dependent | pr_auc - prevalence | +0.067 [+0.039, +0.100] | 4.59e-06 | yes |
| mnar@50 | value_dependent | roc_auc - 0.5 | +0.112 [+0.056, +0.168] | 0.0175 | yes |
| mnar@50 | value_dependent | pr_auc - prevalence | +0.036 [+0.019, +0.054] | 0.000133 | yes |


## H1 - single-switch effects on PR-AUC, PCA (B)
(support_effect = score observed entries only with true values; fill_effect = filled values, score all)

| scen | family | quantity | mean [95% CI] | p_holm | sig |
|---|---|---|---|---|---|
| block@10 | label_independent | support_effect | -0.007 [-0.011, -0.004] | 0.0144 | yes |
| block@10 | label_independent | fill_effect | +0.001 [-0.006, +0.009] | 1 |  |
| block@10 | label_independent | H1: |support| - |fill| | -0.005 [-0.013, +0.002] | 1 |  |
| block@30 | label_independent | support_effect | -0.021 [-0.030, -0.013] | 1.21e-05 | yes |
| block@30 | label_independent | fill_effect | -0.001 [-0.013, +0.012] | 1 |  |
| block@30 | label_independent | H1: |support| - |fill| | -0.005 [-0.018, +0.010] | 1 |  |
| block@50 | label_independent | support_effect | -0.042 [-0.057, -0.028] | 1.25e-06 | yes |
| block@50 | label_independent | fill_effect | +0.004 [-0.010, +0.022] | 1 |  |
| block@50 | label_independent | H1: |support| - |fill| | +0.012 [-0.006, +0.031] | 1 |  |
| event_leak | label_correlated | support_effect | -0.022 [-0.037, -0.005] | 0.00141 | yes |
| event_leak | label_correlated | fill_effect | +0.050 [+0.033, +0.070] | 1.25e-06 | yes |
| event_leak | label_correlated | H1: |support| - |fill| | -0.018 [-0.043, +0.005] | 1 |  |
| event_mild | label_correlated | support_effect | -0.001 [-0.009, +0.011] | 0.00537 | yes |
| event_mild | label_correlated | fill_effect | +0.018 [+0.010, +0.028] | 6.23e-05 | yes |
| event_mild | label_correlated | H1: |support| - |fill| | -0.007 [-0.020, +0.008] | 0.678 |  |
| mar@10 | value_dependent | support_effect | -0.056 [-0.103, -0.023] | 0.000795 | yes |
| mar@10 | value_dependent | fill_effect | -0.006 [-0.023, +0.009] | 1 |  |
| mar@10 | value_dependent | H1: |support| - |fill| | +0.033 [-0.002, +0.078] | 1 |  |
| mar@30 | value_dependent | support_effect | -0.079 [-0.130, -0.039] | 0.000795 | yes |
| mar@30 | value_dependent | fill_effect | -0.020 [-0.045, +0.004] | 1 |  |
| mar@30 | value_dependent | H1: |support| - |fill| | +0.040 [-0.003, +0.092] | 1 |  |
| mar@50 | value_dependent | support_effect | -0.094 [-0.148, -0.049] | 0.00124 | yes |
| mar@50 | value_dependent | fill_effect | -0.024 [-0.048, -0.002] | 1 |  |
| mar@50 | value_dependent | H1: |support| - |fill| | +0.056 [+0.010, +0.109] | 1 |  |
| mcar@10 | label_independent | support_effect | -0.007 [-0.012, -0.004] | 0.00124 | yes |
| mcar@10 | label_independent | fill_effect | +0.003 [-0.003, +0.011] | 1 |  |
| mcar@10 | label_independent | H1: |support| - |fill| | -0.002 [-0.010, +0.005] | 1 |  |
| mcar@30 | label_independent | support_effect | -0.021 [-0.031, -0.013] | 0.000153 | yes |
| mcar@30 | label_independent | fill_effect | +0.011 [+0.000, +0.025] | 1 |  |
| mcar@30 | label_independent | H1: |support| - |fill| | +0.000 [-0.014, +0.015] | 1 |  |
| mcar@50 | label_independent | support_effect | -0.040 [-0.055, -0.026] | 1.25e-06 | yes |
| mcar@50 | label_independent | fill_effect | +0.016 [+0.003, +0.033] | 1 |  |
| mcar@50 | label_independent | H1: |support| - |fill| | +0.014 [-0.004, +0.033] | 1 |  |
| mnar@10 | value_dependent | support_effect | -0.060 [-0.100, -0.026] | 0.00477 | yes |
| mnar@10 | value_dependent | fill_effect | -0.177 [-0.267, -0.099] | 0.000795 | yes |
| mnar@10 | value_dependent | H1: |support| - |fill| | -0.123 [-0.210, -0.051] | 0.0626 |  |
| mnar@30 | value_dependent | support_effect | -0.081 [-0.123, -0.045] | 0.000398 | yes |
| mnar@30 | value_dependent | fill_effect | -0.205 [-0.293, -0.125] | 0.000795 | yes |
| mnar@30 | value_dependent | H1: |support| - |fill| | -0.135 [-0.220, -0.060] | 0.0176 | yes |
| mnar@50 | value_dependent | support_effect | -0.107 [-0.148, -0.069] | 4.93e-05 | yes |
| mnar@50 | value_dependent | fill_effect | -0.223 [-0.312, -0.140] | 0.000473 | yes |
| mnar@50 | value_dependent | H1: |support| - |fill| | -0.129 [-0.207, -0.061] | 0.0305 | yes |


Variance fractions (within-machine SS of PR-AUC over the 2x2 values x support cells):

| scen | family | var_values(fill) | var_support | var_interaction | var_machine_specific |
|---|---|---|---|---|---|
| block@10 | label_independent | 0.007 | 0.095 | 0.001 | 0.897 |
| block@30 | label_independent | 0.003 | 0.181 | 0.006 | 0.81 |
| block@50 | label_independent | 0.025 | 0.315 | 0.008 | 0.653 |
| event_leak | label_correlated | 0.349 | 0.087 | 0.001 | 0.563 |
| event_mild | label_correlated | 0.165 | 0.009 | 0.004 | 0.822 |
| mar@10 | value_dependent | 0.01 | 0.088 | 0.023 | 0.878 |
| mar@30 | value_dependent | 0.0 | 0.161 | 0.014 | 0.825 |
| mar@50 | value_dependent | 0.002 | 0.206 | 0.01 | 0.782 |
| mcar@10 | label_independent | 0.028 | 0.123 | 0.0 | 0.849 |
| mcar@30 | label_independent | 0.065 | 0.223 | 0.0 | 0.712 |
| mcar@50 | label_independent | 0.064 | 0.334 | 0.0 | 0.601 |
| mnar@10 | value_dependent | 0.34 | 0.033 | 0.0 | 0.626 |
| mnar@30 | value_dependent | 0.379 | 0.048 | 0.002 | 0.571 |
| mnar@50 | value_dependent | 0.389 | 0.066 | 0.007 | 0.538 |


## Change against the gap-free reference, deployable cells, PR-AUC (A)

| model | values | support | scen | mean [95% CI] | p_holm | sig |
|---|---|---|---|---|---|---|
| iforest | filled | all | block@10 | +0.004 [+0.002, +0.007] | 0.928 |  |
| iforest | filled | all | block@30 | +0.017 [+0.009, +0.025] | 0.00229 | yes |
| iforest | filled | all | block@50 | +0.024 [+0.013, +0.037] | 0.00352 | yes |
| iforest | filled | all | event_leak | +0.006 [+0.002, +0.011] | 0.755 |  |
| iforest | filled | all | event_mild | +0.003 [+0.001, +0.005] | 0.104 |  |
| iforest | filled | all | mar@10 | -0.026 [-0.075, +0.005] | 1 |  |
| iforest | filled | all | mar@30 | -0.015 [-0.067, +0.027] | 1 |  |
| iforest | filled | all | mar@50 | -0.015 [-0.052, +0.016] | 1 |  |
| iforest | filled | all | mcar@10 | +0.005 [+0.003, +0.007] | 1.91e-05 | yes |
| iforest | filled | all | mcar@30 | +0.013 [+0.008, +0.018] | 0.000177 | yes |
| iforest | filled | all | mcar@50 | +0.023 [+0.014, +0.033] | 8.27e-06 | yes |
| iforest | filled | all | mnar@10 | -0.105 [-0.168, -0.055] | 0.00553 | yes |
| iforest | filled | all | mnar@30 | -0.136 [-0.213, -0.074] | 0.00122 | yes |
| iforest | filled | all | mnar@50 | -0.145 [-0.220, -0.080] | 0.000403 | yes |
| mask_only | none | n/a | block@10 | +0.001 [+0.000, +0.002] | 1 |  |
| mask_only | none | n/a | block@30 | +0.000 [-0.000, +0.001] | 1 |  |
| mask_only | none | n/a | block@50 | +0.001 [+0.001, +0.002] | 0.0017 | yes |
| mask_only | none | n/a | event_leak | +0.956 [+0.942, +0.968] | 2.92e-06 | yes |
| mask_only | none | n/a | event_mild | +0.384 [+0.342, +0.424] | 2.92e-06 | yes |
| mask_only | none | n/a | mar@10 | +0.106 [+0.053, +0.169] | 0.0029 | yes |
| mask_only | none | n/a | mar@30 | +0.075 [+0.032, +0.133] | 0.000177 | yes |
| mask_only | none | n/a | mar@50 | +0.043 [+0.017, +0.079] | 0.00122 | yes |
| mask_only | none | n/a | mcar@10 | +0.000 [+0.000, +0.001] | 1 |  |
| mask_only | none | n/a | mcar@30 | +0.000 [-0.000, +0.000] | 1 |  |
| mask_only | none | n/a | mcar@50 | +0.001 [+0.000, +0.001] | 0.024 | yes |
| mask_only | none | n/a | mnar@10 | +0.137 [+0.089, +0.191] | 1.91e-05 | yes |
| mask_only | none | n/a | mnar@30 | +0.067 [+0.039, +0.100] | 3.73e-05 | yes |
| mask_only | none | n/a | mnar@50 | +0.036 [+0.019, +0.054] | 0.00103 | yes |
| pca | filled | all | block@10 | +0.001 [-0.006, +0.009] | 1 |  |
| pca | filled | all | block@30 | -0.001 [-0.013, +0.012] | 1 |  |
| pca | filled | all | block@50 | +0.004 [-0.010, +0.022] | 1 |  |
| pca | filled | all | event_leak | +0.050 [+0.033, +0.070] | 2.92e-06 | yes |
| pca | filled | all | event_mild | +0.018 [+0.010, +0.028] | 0.00014 | yes |
| pca | filled | all | mar@10 | -0.006 [-0.023, +0.009] | 1 |  |
| pca | filled | all | mar@30 | -0.020 [-0.045, +0.004] | 1 |  |
| pca | filled | all | mar@50 | -0.024 [-0.048, -0.002] | 1 |  |
| pca | filled | all | mcar@10 | +0.003 [-0.003, +0.011] | 1 |  |
| pca | filled | all | mcar@30 | +0.011 [+0.000, +0.025] | 1 |  |
| pca | filled | all | mcar@50 | +0.016 [+0.003, +0.033] | 1 |  |
| pca | filled | all | mnar@10 | -0.177 [-0.267, -0.099] | 0.0017 | yes |
| pca | filled | all | mnar@30 | -0.205 [-0.293, -0.125] | 0.0017 | yes |
| pca | filled | all | mnar@50 | -0.223 [-0.312, -0.140] | 0.00103 | yes |
| pca | filled | observed | block@10 | -0.005 [-0.010, +0.001] | 1 |  |
| pca | filled | observed | block@30 | -0.015 [-0.026, -0.005] | 1 |  |
| pca | filled | observed | block@50 | -0.026 [-0.043, -0.010] | 0.469 |  |
| pca | filled | observed | event_leak | +0.024 [+0.004, +0.046] | 1 |  |
| pca | filled | observed | event_mild | +0.012 [+0.002, +0.024] | 1 |  |
| pca | filled | observed | mar@10 | -0.024 [-0.042, -0.007] | 1 |  |
| pca | filled | observed | mar@30 | -0.063 [-0.091, -0.037] | 0.0213 | yes |
| pca | filled | observed | mar@50 | -0.085 [-0.118, -0.052] | 0.00636 | yes |
| pca | filled | observed | mcar@10 | -0.004 [-0.009, +0.001] | 1 |  |
| pca | filled | observed | mcar@30 | -0.010 [-0.023, +0.003] | 1 |  |
| pca | filled | observed | mcar@50 | -0.022 [-0.040, -0.005] | 1 |  |
| pca | filled | observed | mnar@10 | -0.224 [-0.310, -0.144] | 0.000339 | yes |
| pca | filled | observed | mnar@30 | -0.259 [-0.343, -0.181] | 5.04e-05 | yes |
| pca | filled | observed | mnar@50 | -0.278 [-0.366, -0.195] | 2.7e-05 | yes |


## H3 - thresholds (C), PCA filled/all and IForest

| model | metric | scen | contrast | mean [95% CI] | p_holm | sig |
|---|---|---|---|---|---|---|
| iforest | fa_per_1k | block@10 | frozen: scenario - gap-free | -0.804 [-1.150, -0.460] | 0.0094 | yes |
| iforest | fa_per_1k | block@10 | recalibrated - frozen (same scenario) | +3.305 [+1.551, +5.378] | 0.00144 | yes |
| iforest | fa_per_1k | block@30 | frozen: scenario - gap-free | -1.901 [-3.122, -0.610] | 0.192 |  |
| iforest | fa_per_1k | block@30 | recalibrated - frozen (same scenario) | +13.037 [+4.466, +24.127] | 0.00303 | yes |
| iforest | fa_per_1k | block@50 | frozen: scenario - gap-free | -3.104 [-4.722, -1.504] | 0.0274 | yes |
| iforest | fa_per_1k | block@50 | recalibrated - frozen (same scenario) | +20.905 [+8.835, +37.119] | 1.59e-05 | yes |
| iforest | fa_per_1k | event_leak | frozen: scenario - gap-free | -0.551 [-0.853, -0.266] | 0.121 |  |
| iforest | fa_per_1k | event_leak | recalibrated - frozen (same scenario) | +2.935 [+0.953, +5.218] | 0.00522 | yes |
| iforest | fa_per_1k | event_mild | frozen: scenario - gap-free | -0.282 [-0.444, -0.124] | 0.0339 | yes |
| iforest | fa_per_1k | event_mild | recalibrated - frozen (same scenario) | +1.591 [+0.718, +2.760] | 0.0154 | yes |
| iforest | fa_per_1k | mar@10 | frozen: scenario - gap-free | -4.358 [-6.296, -2.516] | 0.00825 | yes |
| iforest | fa_per_1k | mar@10 | recalibrated - frozen (same scenario) | +16.266 [+8.059, +26.262] | 9.35e-05 | yes |
| iforest | fa_per_1k | mar@30 | frozen: scenario - gap-free | -8.514 [-10.928, -6.063] | 3.13e-05 | yes |
| iforest | fa_per_1k | mar@30 | recalibrated - frozen (same scenario) | +28.986 [+15.795, +45.014] | 2.5e-06 | yes |
| iforest | fa_per_1k | mar@50 | frozen: scenario - gap-free | -15.375 [-22.793, -9.699] | 2.5e-06 | yes |
| iforest | fa_per_1k | mar@50 | recalibrated - frozen (same scenario) | +41.709 [+22.435, +64.240] | 0.00117 | yes |
| iforest | fa_per_1k | mcar@10 | frozen: scenario - gap-free | -0.453 [-0.777, -0.120] | 0.672 |  |
| iforest | fa_per_1k | mcar@10 | recalibrated - frozen (same scenario) | +2.903 [+0.999, +5.499] | 0.00846 | yes |
| iforest | fa_per_1k | mcar@30 | frozen: scenario - gap-free | -1.512 [-2.319, -0.708] | 0.0274 | yes |
| iforest | fa_per_1k | mcar@30 | recalibrated - frozen (same scenario) | +7.672 [+3.495, +13.270] | 0.000659 | yes |
| iforest | fa_per_1k | mcar@50 | frozen: scenario - gap-free | -2.346 [-3.723, -0.921] | 0.0646 |  |
| iforest | fa_per_1k | mcar@50 | recalibrated - frozen (same scenario) | +12.714 [+5.514, +21.857] | 0.00261 | yes |
| iforest | fa_per_1k | mnar@10 | frozen: scenario - gap-free | -15.587 [-21.595, -10.419] | 2.5e-06 | yes |
| iforest | fa_per_1k | mnar@10 | recalibrated - frozen (same scenario) | +59.500 [+28.885, +98.426] | 2.5e-06 | yes |
| iforest | fa_per_1k | mnar@30 | frozen: scenario - gap-free | -23.597 [-33.763, -14.796] | 2.5e-06 | yes |
| iforest | fa_per_1k | mnar@30 | recalibrated - frozen (same scenario) | +76.111 [+36.024, +126.392] | 2.5e-06 | yes |
| iforest | fa_per_1k | mnar@50 | frozen: scenario - gap-free | -37.463 [-65.780, -18.305] | 2.5e-06 | yes |
| iforest | fa_per_1k | mnar@50 | recalibrated - frozen (same scenario) | +96.056 [+46.634, +154.581] | 2.5e-06 | yes |
| iforest | event_recall | block@10 | frozen: scenario - gap-free | -0.020 [-0.036, -0.005] | 1 |  |
| iforest | event_recall | block@10 | recalibrated - frozen (same scenario) | +0.011 [-0.000, +0.022] | 1 |  |
| iforest | event_recall | block@30 | frozen: scenario - gap-free | -0.096 [-0.147, -0.051] | 0.0424 | yes |
| iforest | event_recall | block@30 | recalibrated - frozen (same scenario) | +0.046 [+0.025, +0.069] | 0.0536 |  |
| iforest | event_recall | block@50 | frozen: scenario - gap-free | -0.168 [-0.252, -0.091] | 0.0225 | yes |
| iforest | event_recall | block@50 | recalibrated - frozen (same scenario) | +0.072 [+0.033, +0.121] | 0.0385 | yes |
| iforest | event_recall | event_leak | frozen: scenario - gap-free | -0.122 [-0.184, -0.065] | 0.0636 |  |
| iforest | event_recall | event_leak | recalibrated - frozen (same scenario) | +0.025 [+0.007, +0.048] | 0.435 |  |
| iforest | event_recall | event_mild | frozen: scenario - gap-free | -0.029 [-0.051, -0.009] | 0.807 |  |
| iforest | event_recall | event_mild | recalibrated - frozen (same scenario) | +0.012 [+0.004, +0.023] | 1 |  |
| iforest | event_recall | mar@10 | frozen: scenario - gap-free | -0.090 [-0.170, -0.035] | 0.104 |  |
| iforest | event_recall | mar@10 | recalibrated - frozen (same scenario) | +0.092 [+0.050, +0.142] | 0.0536 |  |
| iforest | event_recall | mar@30 | frozen: scenario - gap-free | -0.184 [-0.271, -0.109] | 0.00569 | yes |
| iforest | event_recall | mar@30 | recalibrated - frozen (same scenario) | +0.152 [+0.084, +0.229] | 0.0184 | yes |
| iforest | event_recall | mar@50 | frozen: scenario - gap-free | -0.270 [-0.358, -0.187] | 0.00217 | yes |
| iforest | event_recall | mar@50 | recalibrated - frozen (same scenario) | +0.186 [+0.111, +0.272] | 0.00884 | yes |
| iforest | event_recall | mcar@10 | frozen: scenario - gap-free | -0.008 [-0.024, +0.007] | 1 |  |
| iforest | event_recall | mcar@10 | recalibrated - frozen (same scenario) | +0.009 [+0.003, +0.017] | 0.8 |  |
| iforest | event_recall | mcar@30 | frozen: scenario - gap-free | -0.061 [-0.097, -0.027] | 0.368 |  |
| iforest | event_recall | mcar@30 | recalibrated - frozen (same scenario) | +0.024 [+0.010, +0.041] | 0.352 |  |
| iforest | event_recall | mcar@50 | frozen: scenario - gap-free | -0.122 [-0.182, -0.067] | 0.0534 |  |
| iforest | event_recall | mcar@50 | recalibrated - frozen (same scenario) | +0.049 [+0.021, +0.081] | 0.2 |  |
| iforest | event_recall | mnar@10 | frozen: scenario - gap-free | -0.423 [-0.531, -0.314] | 0.00117 | yes |
| iforest | event_recall | mnar@10 | recalibrated - frozen (same scenario) | +0.246 [+0.165, +0.329] | 0.00636 | yes |
| iforest | event_recall | mnar@30 | frozen: scenario - gap-free | -0.548 [-0.653, -0.433] | 0.0008 | yes |
| iforest | event_recall | mnar@30 | recalibrated - frozen (same scenario) | +0.327 [+0.224, +0.433] | 0.00153 | yes |
| iforest | event_recall | mnar@50 | frozen: scenario - gap-free | -0.586 [-0.683, -0.478] | 0.0008 | yes |
| iforest | event_recall | mnar@50 | recalibrated - frozen (same scenario) | +0.349 [+0.257, +0.441] | 0.00153 | yes |
| pca | fa_per_1k | block@10 | frozen: scenario - gap-free | +16.303 [+11.215, +21.640] | 0.00123 | yes |
| pca | fa_per_1k | block@10 | recalibrated - frozen (same scenario) | -65.998 [-104.584, -32.030] | 4.74e-06 | yes |
| pca | fa_per_1k | block@30 | frozen: scenario - gap-free | +42.962 [+29.808, +56.376] | 0.00123 | yes |
| pca | fa_per_1k | block@30 | recalibrated - frozen (same scenario) | -127.645 [-191.845, -70.104] | 0.00117 | yes |
| pca | fa_per_1k | block@50 | frozen: scenario - gap-free | +62.684 [+43.867, +82.021] | 1.15e-05 | yes |
| pca | fa_per_1k | block@50 | recalibrated - frozen (same scenario) | -157.848 [-229.467, -94.181] | 0.00117 | yes |
| pca | fa_per_1k | event_leak | frozen: scenario - gap-free | +10.424 [+7.002, +14.163] | 0.00117 | yes |
| pca | fa_per_1k | event_leak | recalibrated - frozen (same scenario) | -52.552 [-85.302, -24.902] | 0.00123 | yes |
| pca | fa_per_1k | event_mild | frozen: scenario - gap-free | +5.325 [+3.532, +7.306] | 0.00153 | yes |
| pca | fa_per_1k | event_mild | recalibrated - frozen (same scenario) | -26.610 [-45.232, -11.470] | 0.00213 | yes |
| pca | fa_per_1k | mar@10 | frozen: scenario - gap-free | +8.553 [+4.791, +12.761] | 0.00349 | yes |
| pca | fa_per_1k | mar@10 | recalibrated - frozen (same scenario) | -57.347 [-91.155, -26.941] | 0.00153 | yes |
| pca | fa_per_1k | mar@30 | frozen: scenario - gap-free | +23.880 [+14.482, +34.359] | 0.0018 | yes |
| pca | fa_per_1k | mar@30 | recalibrated - frozen (same scenario) | -95.593 [-145.635, -49.851] | 0.00149 | yes |
| pca | fa_per_1k | mar@50 | frozen: scenario - gap-free | +42.064 [+27.992, +57.439] | 4.22e-05 | yes |
| pca | fa_per_1k | mar@50 | recalibrated - frozen (same scenario) | -122.456 [-177.243, -71.142] | 0.00117 | yes |
| pca | fa_per_1k | mcar@10 | frozen: scenario - gap-free | +10.468 [+7.014, +14.235] | 4.74e-06 | yes |
| pca | fa_per_1k | mcar@10 | recalibrated - frozen (same scenario) | -47.271 [-77.714, -21.597] | 0.00117 | yes |
| pca | fa_per_1k | mcar@30 | frozen: scenario - gap-free | +27.708 [+18.684, +37.328] | 0.00123 | yes |
| pca | fa_per_1k | mcar@30 | recalibrated - frozen (same scenario) | -91.820 [-143.654, -47.337] | 0.00117 | yes |
| pca | fa_per_1k | mcar@50 | frozen: scenario - gap-free | +42.284 [+28.643, +56.613] | 4.74e-06 | yes |
| pca | fa_per_1k | mcar@50 | recalibrated - frozen (same scenario) | -115.215 [-171.845, -64.970] | 0.00117 | yes |
| pca | fa_per_1k | mnar@10 | frozen: scenario - gap-free | -4.238 [-9.429, +1.050] | 1 |  |
| pca | fa_per_1k | mnar@10 | recalibrated - frozen (same scenario) | +12.561 [-15.972, +46.579] | 1 |  |
| pca | fa_per_1k | mnar@30 | frozen: scenario - gap-free | -12.621 [-23.251, -3.058] | 0.8 |  |
| pca | fa_per_1k | mnar@30 | recalibrated - frozen (same scenario) | +20.627 [-10.537, +54.955] | 1 |  |
| pca | fa_per_1k | mnar@50 | frozen: scenario - gap-free | -16.129 [-30.361, -2.941] | 0.879 |  |
| pca | fa_per_1k | mnar@50 | recalibrated - frozen (same scenario) | +17.767 [-15.582, +53.991] | 1 |  |
| pca | event_recall | block@10 | frozen: scenario - gap-free | +0.018 [+0.005, +0.035] | 1 |  |
| pca | event_recall | block@10 | recalibrated - frozen (same scenario) | -0.018 [-0.032, -0.006] | 0.435 |  |
| pca | event_recall | block@30 | frozen: scenario - gap-free | +0.024 [-0.002, +0.060] | 1 |  |
| pca | event_recall | block@30 | recalibrated - frozen (same scenario) | -0.039 [-0.060, -0.020] | 0.108 |  |
| pca | event_recall | block@50 | frozen: scenario - gap-free | +0.030 [-0.002, +0.075] | 1 |  |
| pca | event_recall | block@50 | recalibrated - frozen (same scenario) | -0.066 [-0.100, -0.036] | 0.0744 |  |
| pca | event_recall | event_leak | frozen: scenario - gap-free | +0.027 [-0.001, +0.067] | 1 |  |
| pca | event_recall | event_leak | recalibrated - frozen (same scenario) | -0.015 [-0.026, -0.005] | 0.8 |  |
| pca | event_recall | event_mild | frozen: scenario - gap-free | +0.021 [-0.001, +0.050] | 1 |  |
| pca | event_recall | event_mild | recalibrated - frozen (same scenario) | -0.009 [-0.018, -0.002] | 1 |  |
| pca | event_recall | mar@10 | frozen: scenario - gap-free | +0.006 [-0.001, +0.015] | 1 |  |
| pca | event_recall | mar@10 | recalibrated - frozen (same scenario) | -0.015 [-0.030, -0.003] | 1 |  |
| pca | event_recall | mar@30 | frozen: scenario - gap-free | +0.006 [-0.011, +0.027] | 1 |  |
| pca | event_recall | mar@30 | recalibrated - frozen (same scenario) | -0.043 [-0.068, -0.020] | 0.323 |  |
| pca | event_recall | mar@50 | frozen: scenario - gap-free | +0.001 [-0.031, +0.039] | 1 |  |
| pca | event_recall | mar@50 | recalibrated - frozen (same scenario) | -0.072 [-0.108, -0.039] | 0.0536 |  |
| pca | event_recall | mcar@10 | frozen: scenario - gap-free | +0.020 [+0.003, +0.043] | 1 |  |
| pca | event_recall | mcar@10 | recalibrated - frozen (same scenario) | -0.015 [-0.027, -0.005] | 0.621 |  |
| pca | event_recall | mcar@30 | frozen: scenario - gap-free | +0.034 [+0.006, +0.076] | 1 |  |
| pca | event_recall | mcar@30 | recalibrated - frozen (same scenario) | -0.024 [-0.040, -0.010] | 0.323 |  |
| pca | event_recall | mcar@50 | frozen: scenario - gap-free | +0.030 [+0.000, +0.070] | 1 |  |
| pca | event_recall | mcar@50 | recalibrated - frozen (same scenario) | -0.031 [-0.050, -0.014] | 0.231 |  |
| pca | event_recall | mnar@10 | frozen: scenario - gap-free | -0.330 [-0.467, -0.201] | 0.0184 | yes |
| pca | event_recall | mnar@10 | recalibrated - frozen (same scenario) | +0.140 [+0.054, +0.236] | 0.0647 |  |
| pca | event_recall | mnar@30 | frozen: scenario - gap-free | -0.387 [-0.524, -0.251] | 0.00636 | yes |
| pca | event_recall | mnar@30 | recalibrated - frozen (same scenario) | +0.134 [+0.061, +0.209] | 0.244 |  |
| pca | event_recall | mnar@50 | frozen: scenario - gap-free | -0.412 [-0.551, -0.273] | 0.00636 | yes |
| pca | event_recall | mnar@50 | recalibrated - frozen (same scenario) | +0.092 [+0.031, +0.154] | 0.323 |  |

# Baseline summary (generated) - folder `smd_train_ffill`

SMD: 27 machines (excluded: machine-1-1), seed-averaged, 3 seeds. Mean within-machine seed SD of PR-AUC: 0.0059. Channels dropped per machine (training-only rule): min 2, max 10.
CIs: bootstrap over machines. p: Wilcoxon signed-rank; p_holm: Holm within each table.

## RQ0 - mask-only detector vs chance (D)

| scen | family | metric | mean [95% CI] | p_holm | sig |
|---|---|---|---|---|---|
| block@10 | label_independent | roc_auc - 0.5 | +0.001 [-0.005, +0.008] | 1 |  |
| block@10 | label_independent | pr_auc - prevalence | +0.001 [+0.000, +0.002] | 0.178 |  |
| block@30 | label_independent | roc_auc - 0.5 | -0.005 [-0.014, +0.003] | 1 |  |
| block@30 | label_independent | pr_auc - prevalence | +0.000 [-0.000, +0.001] | 1 |  |
| block@50 | label_independent | roc_auc - 0.5 | +0.012 [+0.003, +0.022] | 0.071 |  |
| block@50 | label_independent | pr_auc - prevalence | +0.001 [+0.001, +0.002] | 0.000216 | yes |
| event_leak | label_correlated | roc_auc - 0.5 | +0.500 [+0.500, +0.500] | 4.17e-07 | yes |
| event_leak | label_correlated | pr_auc - prevalence | +0.956 [+0.942, +0.968] | 4.17e-07 | yes |
| event_mild | label_correlated | roc_auc - 0.5 | +0.408 [+0.405, +0.411] | 4.17e-07 | yes |
| event_mild | label_correlated | pr_auc - prevalence | +0.384 [+0.342, +0.424] | 4.17e-07 | yes |
| mar@10 | value_dependent | roc_auc - 0.5 | +0.082 [+0.027, +0.136] | 0.145 |  |
| mar@10 | value_dependent | pr_auc - prevalence | +0.084 [+0.040, +0.135] | 2.88e-05 | yes |
| mar@30 | value_dependent | roc_auc - 0.5 | +0.076 [+0.018, +0.133] | 0.236 |  |
| mar@30 | value_dependent | pr_auc - prevalence | +0.049 [+0.025, +0.077] | 6.17e-05 | yes |
| mar@50 | value_dependent | roc_auc - 0.5 | +0.071 [+0.013, +0.128] | 0.236 |  |
| mar@50 | value_dependent | pr_auc - prevalence | +0.032 [+0.015, +0.051] | 0.000696 | yes |
| mcar@10 | label_independent | roc_auc - 0.5 | +0.001 [-0.001, +0.004] | 1 |  |
| mcar@10 | label_independent | pr_auc - prevalence | +0.000 [+0.000, +0.001] | 0.178 |  |
| mcar@30 | label_independent | roc_auc - 0.5 | +0.000 [-0.002, +0.003] | 1 |  |
| mcar@30 | label_independent | pr_auc - prevalence | +0.000 [-0.000, +0.000] | 0.668 |  |
| mcar@50 | label_independent | roc_auc - 0.5 | +0.002 [-0.000, +0.005] | 0.668 |  |
| mcar@50 | label_independent | pr_auc - prevalence | +0.001 [+0.000, +0.001] | 0.00277 | yes |
| mnar@10 | value_dependent | roc_auc - 0.5 | +0.188 [+0.134, +0.239] | 3.44e-05 | yes |
| mnar@10 | value_dependent | pr_auc - prevalence | +0.103 [+0.067, +0.143] | 3.43e-06 | yes |
| mnar@30 | value_dependent | roc_auc - 0.5 | +0.141 [+0.087, +0.194] | 0.000696 | yes |
| mnar@30 | value_dependent | pr_auc - prevalence | +0.054 [+0.034, +0.076] | 2.5e-06 | yes |
| mnar@50 | value_dependent | roc_auc - 0.5 | +0.110 [+0.054, +0.164] | 0.0194 | yes |
| mnar@50 | value_dependent | pr_auc - prevalence | +0.029 [+0.016, +0.045] | 0.000242 | yes |


## H1 - single-switch effects on PR-AUC, PCA (B)
(support_effect = score observed entries only with true values; fill_effect = filled values, score all)

| scen | family | quantity | mean [95% CI] | p_holm | sig |
|---|---|---|---|---|---|
| block@10 | label_independent | support_effect | -0.007 [-0.011, -0.004] | 0.0144 | yes |
| block@10 | label_independent | fill_effect | +0.001 [-0.006, +0.009] | 1 |  |
| block@10 | label_independent | H1: |support| - |fill| | -0.005 [-0.013, +0.002] | 1 |  |
| block@30 | label_independent | support_effect | -0.021 [-0.030, -0.013] | 1.19e-05 | yes |
| block@30 | label_independent | fill_effect | -0.001 [-0.013, +0.012] | 1 |  |
| block@30 | label_independent | H1: |support| - |fill| | -0.005 [-0.018, +0.010] | 1 |  |
| block@50 | label_independent | support_effect | -0.042 [-0.057, -0.028] | 1.25e-06 | yes |
| block@50 | label_independent | fill_effect | +0.004 [-0.010, +0.022] | 1 |  |
| block@50 | label_independent | H1: |support| - |fill| | +0.012 [-0.006, +0.031] | 1 |  |
| event_leak | label_correlated | support_effect | -0.022 [-0.037, -0.005] | 0.00146 | yes |
| event_leak | label_correlated | fill_effect | +0.050 [+0.033, +0.070] | 1.25e-06 | yes |
| event_leak | label_correlated | H1: |support| - |fill| | -0.018 [-0.043, +0.005] | 1 |  |
| event_mild | label_correlated | support_effect | -0.001 [-0.009, +0.011] | 0.00566 | yes |
| event_mild | label_correlated | fill_effect | +0.018 [+0.010, +0.028] | 6.31e-05 | yes |
| event_mild | label_correlated | H1: |support| - |fill| | -0.007 [-0.020, +0.008] | 0.678 |  |
| mar@10 | value_dependent | support_effect | -0.058 [-0.108, -0.020] | 0.00637 | yes |
| mar@10 | value_dependent | fill_effect | -0.015 [-0.035, +0.003] | 1 |  |
| mar@10 | value_dependent | H1: |support| - |fill| | +0.032 [-0.003, +0.079] | 1 |  |
| mar@30 | value_dependent | support_effect | -0.079 [-0.131, -0.037] | 0.00386 | yes |
| mar@30 | value_dependent | fill_effect | -0.027 [-0.054, -0.004] | 1 |  |
| mar@30 | value_dependent | H1: |support| - |fill| | +0.039 [-0.005, +0.092] | 1 |  |
| mar@50 | value_dependent | support_effect | -0.097 [-0.151, -0.051] | 0.00128 | yes |
| mar@50 | value_dependent | fill_effect | -0.026 [-0.050, -0.004] | 1 |  |
| mar@50 | value_dependent | H1: |support| - |fill| | +0.056 [+0.008, +0.111] | 0.944 |  |
| mcar@10 | label_independent | support_effect | -0.007 [-0.012, -0.004] | 0.00128 | yes |
| mcar@10 | label_independent | fill_effect | +0.003 [-0.003, +0.011] | 1 |  |
| mcar@10 | label_independent | H1: |support| - |fill| | -0.002 [-0.010, +0.005] | 1 |  |
| mcar@30 | label_independent | support_effect | -0.021 [-0.031, -0.013] | 0.000151 | yes |
| mcar@30 | label_independent | fill_effect | +0.011 [+0.000, +0.025] | 1 |  |
| mcar@30 | label_independent | H1: |support| - |fill| | +0.000 [-0.014, +0.015] | 1 |  |
| mcar@50 | label_independent | support_effect | -0.040 [-0.055, -0.026] | 1.25e-06 | yes |
| mcar@50 | label_independent | fill_effect | +0.016 [+0.003, +0.033] | 1 |  |
| mcar@50 | label_independent | H1: |support| - |fill| | +0.014 [-0.004, +0.033] | 1 |  |
| mnar@10 | value_dependent | support_effect | -0.061 [-0.103, -0.026] | 0.0222 | yes |
| mnar@10 | value_dependent | fill_effect | -0.190 [-0.278, -0.112] | 0.00168 | yes |
| mnar@10 | value_dependent | H1: |support| - |fill| | -0.141 [-0.227, -0.071] | 0.00714 | yes |
| mnar@30 | value_dependent | support_effect | -0.085 [-0.127, -0.048] | 0.000795 | yes |
| mnar@30 | value_dependent | fill_effect | -0.226 [-0.318, -0.141] | 0.000929 | yes |
| mnar@30 | value_dependent | H1: |support| - |fill| | -0.157 [-0.241, -0.084] | 0.00437 | yes |
| mnar@50 | value_dependent | support_effect | -0.108 [-0.150, -0.069] | 7.93e-05 | yes |
| mnar@50 | value_dependent | fill_effect | -0.230 [-0.322, -0.143] | 0.000567 | yes |
| mnar@50 | value_dependent | H1: |support| - |fill| | -0.138 [-0.216, -0.070] | 0.013 | yes |


Variance fractions (within-machine SS of PR-AUC over the 2x2 values x support cells):

| scen | family | var_values(fill) | var_support | var_interaction | var_machine_specific |
|---|---|---|---|---|---|
| block@10 | label_independent | 0.007 | 0.095 | 0.001 | 0.897 |
| block@30 | label_independent | 0.003 | 0.181 | 0.006 | 0.81 |
| block@50 | label_independent | 0.025 | 0.315 | 0.008 | 0.653 |
| event_leak | label_correlated | 0.349 | 0.087 | 0.001 | 0.563 |
| event_mild | label_correlated | 0.165 | 0.009 | 0.004 | 0.822 |
| mar@10 | value_dependent | 0.001 | 0.08 | 0.02 | 0.899 |
| mar@30 | value_dependent | 0.001 | 0.132 | 0.018 | 0.848 |
| mar@50 | value_dependent | 0.001 | 0.202 | 0.014 | 0.782 |
| mcar@10 | label_independent | 0.028 | 0.123 | 0.0 | 0.849 |
| mcar@30 | label_independent | 0.065 | 0.223 | 0.0 | 0.712 |
| mcar@50 | label_independent | 0.064 | 0.334 | 0.0 | 0.601 |
| mnar@10 | value_dependent | 0.362 | 0.029 | 0.001 | 0.608 |
| mnar@30 | value_dependent | 0.393 | 0.033 | 0.007 | 0.566 |
| mnar@50 | value_dependent | 0.38 | 0.055 | 0.011 | 0.554 |


## Change against the gap-free reference, deployable cells, PR-AUC (A)

| model | values | support | scen | mean [95% CI] | p_holm | sig |
|---|---|---|---|---|---|---|
| iforest | filled | all | block@10 | +0.004 [+0.002, +0.007] | 0.945 |  |
| iforest | filled | all | block@30 | +0.017 [+0.009, +0.025] | 0.00229 | yes |
| iforest | filled | all | block@50 | +0.024 [+0.013, +0.037] | 0.00362 | yes |
| iforest | filled | all | event_leak | +0.006 [+0.002, +0.011] | 0.761 |  |
| iforest | filled | all | event_mild | +0.003 [+0.001, +0.005] | 0.105 |  |
| iforest | filled | all | mar@10 | -0.034 [-0.084, -0.000] | 1 |  |
| iforest | filled | all | mar@30 | -0.032 [-0.083, +0.006] | 1 |  |
| iforest | filled | all | mar@50 | -0.017 [-0.057, +0.018] | 1 |  |
| iforest | filled | all | mcar@10 | +0.005 [+0.003, +0.007] | 1.92e-05 | yes |
| iforest | filled | all | mcar@30 | +0.013 [+0.008, +0.018] | 0.000178 | yes |
| iforest | filled | all | mcar@50 | +0.023 [+0.014, +0.033] | 8.27e-06 | yes |
| iforest | filled | all | mnar@10 | -0.126 [-0.196, -0.069] | 0.000339 | yes |
| iforest | filled | all | mnar@30 | -0.142 [-0.219, -0.079] | 0.000403 | yes |
| iforest | filled | all | mnar@50 | -0.146 [-0.222, -0.079] | 0.00121 | yes |
| mask_only | none | n/a | block@10 | +0.001 [+0.000, +0.002] | 1 |  |
| mask_only | none | n/a | block@30 | +0.000 [-0.000, +0.001] | 1 |  |
| mask_only | none | n/a | block@50 | +0.001 [+0.001, +0.002] | 0.00169 | yes |
| mask_only | none | n/a | event_leak | +0.956 [+0.942, +0.968] | 2.92e-06 | yes |
| mask_only | none | n/a | event_mild | +0.384 [+0.342, +0.424] | 2.92e-06 | yes |
| mask_only | none | n/a | mar@10 | +0.084 [+0.040, +0.135] | 0.000222 | yes |
| mask_only | none | n/a | mar@30 | +0.049 [+0.025, +0.077] | 0.00049 | yes |
| mask_only | none | n/a | mar@50 | +0.032 [+0.015, +0.051] | 0.00561 | yes |
| mask_only | none | n/a | mcar@10 | +0.000 [+0.000, +0.001] | 1 |  |
| mask_only | none | n/a | mcar@30 | +0.000 [-0.000, +0.000] | 1 |  |
| mask_only | none | n/a | mcar@50 | +0.001 [+0.000, +0.001] | 0.0243 | yes |
| mask_only | none | n/a | mnar@10 | +0.103 [+0.067, +0.143] | 2.7e-05 | yes |
| mask_only | none | n/a | mnar@30 | +0.054 [+0.034, +0.076] | 1.92e-05 | yes |
| mask_only | none | n/a | mnar@50 | +0.029 [+0.016, +0.045] | 0.00198 | yes |
| pca | filled | all | block@10 | +0.001 [-0.006, +0.009] | 1 |  |
| pca | filled | all | block@30 | -0.001 [-0.013, +0.012] | 1 |  |
| pca | filled | all | block@50 | +0.004 [-0.010, +0.022] | 1 |  |
| pca | filled | all | event_leak | +0.050 [+0.033, +0.070] | 2.92e-06 | yes |
| pca | filled | all | event_mild | +0.018 [+0.010, +0.028] | 0.000141 | yes |
| pca | filled | all | mar@10 | -0.015 [-0.035, +0.003] | 1 |  |
| pca | filled | all | mar@30 | -0.027 [-0.054, -0.004] | 1 |  |
| pca | filled | all | mar@50 | -0.026 [-0.050, -0.004] | 1 |  |
| pca | filled | all | mcar@10 | +0.003 [-0.003, +0.011] | 1 |  |
| pca | filled | all | mcar@30 | +0.011 [+0.000, +0.025] | 1 |  |
| pca | filled | all | mcar@50 | +0.016 [+0.003, +0.033] | 1 |  |
| pca | filled | all | mnar@10 | -0.190 [-0.278, -0.112] | 0.00362 | yes |
| pca | filled | all | mnar@30 | -0.226 [-0.318, -0.141] | 0.00198 | yes |
| pca | filled | all | mnar@50 | -0.230 [-0.322, -0.143] | 0.00121 | yes |
| pca | filled | observed | block@10 | -0.005 [-0.010, +0.001] | 1 |  |
| pca | filled | observed | block@30 | -0.015 [-0.026, -0.005] | 1 |  |
| pca | filled | observed | block@50 | -0.026 [-0.043, -0.010] | 0.477 |  |
| pca | filled | observed | event_leak | +0.024 [+0.004, +0.046] | 1 |  |
| pca | filled | observed | event_mild | +0.012 [+0.002, +0.024] | 1 |  |
| pca | filled | observed | mar@10 | -0.034 [-0.058, -0.012] | 0.661 |  |
| pca | filled | observed | mar@30 | -0.064 [-0.094, -0.035] | 0.0274 | yes |
| pca | filled | observed | mar@50 | -0.082 [-0.116, -0.051] | 0.00103 | yes |
| pca | filled | observed | mcar@10 | -0.004 [-0.009, +0.001] | 1 |  |
| pca | filled | observed | mcar@30 | -0.010 [-0.023, +0.003] | 1 |  |
| pca | filled | observed | mcar@50 | -0.022 [-0.040, -0.005] | 1 |  |
| pca | filled | observed | mnar@10 | -0.231 [-0.317, -0.151] | 0.000275 | yes |
| pca | filled | observed | mnar@30 | -0.257 [-0.346, -0.175] | 5.01e-05 | yes |
| pca | filled | observed | mnar@50 | -0.272 [-0.363, -0.188] | 1.92e-05 | yes |


## H3 - thresholds (C), PCA filled/all and IForest

| model | metric | scen | contrast | mean [95% CI] | p_holm | sig |
|---|---|---|---|---|---|---|
| iforest | fa_per_1k | block@10 | frozen: scenario - gap-free | -0.804 [-1.150, -0.460] | 0.00902 | yes |
| iforest | fa_per_1k | block@10 | recalibrated - frozen (same scenario) | +3.305 [+1.551, +5.378] | 0.00141 | yes |
| iforest | fa_per_1k | block@30 | frozen: scenario - gap-free | -1.901 [-3.122, -0.610] | 0.181 |  |
| iforest | fa_per_1k | block@30 | recalibrated - frozen (same scenario) | +13.037 [+4.466, +24.127] | 0.00292 | yes |
| iforest | fa_per_1k | block@50 | frozen: scenario - gap-free | -3.104 [-4.722, -1.504] | 0.0265 | yes |
| iforest | fa_per_1k | block@50 | recalibrated - frozen (same scenario) | +20.905 [+8.835, +37.119] | 1.58e-05 | yes |
| iforest | fa_per_1k | event_leak | frozen: scenario - gap-free | -0.551 [-0.853, -0.266] | 0.118 |  |
| iforest | fa_per_1k | event_leak | recalibrated - frozen (same scenario) | +2.935 [+0.953, +5.218] | 0.00475 | yes |
| iforest | fa_per_1k | event_mild | frozen: scenario - gap-free | -0.282 [-0.444, -0.124] | 0.0327 | yes |
| iforest | fa_per_1k | event_mild | recalibrated - frozen (same scenario) | +1.591 [+0.718, +2.760] | 0.0148 | yes |
| iforest | fa_per_1k | mar@10 | frozen: scenario - gap-free | -10.248 [-16.452, -5.048] | 9.42e-05 | yes |
| iforest | fa_per_1k | mar@10 | recalibrated - frozen (same scenario) | +17.069 [+8.619, +28.342] | 9.42e-05 | yes |
| iforest | fa_per_1k | mar@30 | frozen: scenario - gap-free | -14.789 [-22.449, -8.477] | 2.5e-06 | yes |
| iforest | fa_per_1k | mar@30 | recalibrated - frozen (same scenario) | +28.235 [+15.915, +42.553] | 2.5e-06 | yes |
| iforest | fa_per_1k | mar@50 | frozen: scenario - gap-free | -20.855 [-32.743, -11.321] | 2.5e-06 | yes |
| iforest | fa_per_1k | mar@50 | recalibrated - frozen (same scenario) | +43.286 [+24.392, +64.256] | 0.00115 | yes |
| iforest | fa_per_1k | mcar@10 | frozen: scenario - gap-free | -0.453 [-0.777, -0.120] | 0.63 |  |
| iforest | fa_per_1k | mcar@10 | recalibrated - frozen (same scenario) | +2.903 [+0.999, +5.499] | 0.00812 | yes |
| iforest | fa_per_1k | mcar@30 | frozen: scenario - gap-free | -1.512 [-2.319, -0.708] | 0.0265 | yes |
| iforest | fa_per_1k | mcar@30 | recalibrated - frozen (same scenario) | +7.672 [+3.495, +13.270] | 0.000654 | yes |
| iforest | fa_per_1k | mcar@50 | frozen: scenario - gap-free | -2.346 [-3.723, -0.921] | 0.0621 |  |
| iforest | fa_per_1k | mcar@50 | recalibrated - frozen (same scenario) | +12.714 [+5.514, +21.857] | 0.00252 | yes |
| iforest | fa_per_1k | mnar@10 | frozen: scenario - gap-free | -33.131 [-55.290, -15.812] | 2.5e-06 | yes |
| iforest | fa_per_1k | mnar@10 | recalibrated - frozen (same scenario) | +63.558 [+29.263, +105.208] | 2.5e-06 | yes |
| iforest | fa_per_1k | mnar@30 | frozen: scenario - gap-free | -47.462 [-81.752, -20.387] | 2.5e-06 | yes |
| iforest | fa_per_1k | mnar@30 | recalibrated - frozen (same scenario) | +86.417 [+40.370, +139.528] | 2.5e-06 | yes |
| iforest | fa_per_1k | mnar@50 | frozen: scenario - gap-free | -52.825 [-92.165, -22.483] | 2.5e-06 | yes |
| iforest | fa_per_1k | mnar@50 | recalibrated - frozen (same scenario) | +92.384 [+46.538, +145.614] | 2.5e-06 | yes |
| iforest | event_recall | block@10 | frozen: scenario - gap-free | -0.020 [-0.036, -0.005] | 1 |  |
| iforest | event_recall | block@10 | recalibrated - frozen (same scenario) | +0.011 [-0.000, +0.022] | 1 |  |
| iforest | event_recall | block@30 | frozen: scenario - gap-free | -0.096 [-0.147, -0.051] | 0.0409 | yes |
| iforest | event_recall | block@30 | recalibrated - frozen (same scenario) | +0.046 [+0.025, +0.069] | 0.0515 |  |
| iforest | event_recall | block@50 | frozen: scenario - gap-free | -0.168 [-0.252, -0.091] | 0.022 | yes |
| iforest | event_recall | block@50 | recalibrated - frozen (same scenario) | +0.072 [+0.033, +0.121] | 0.0372 | yes |
| iforest | event_recall | event_leak | frozen: scenario - gap-free | -0.122 [-0.184, -0.065] | 0.0612 |  |
| iforest | event_recall | event_leak | recalibrated - frozen (same scenario) | +0.025 [+0.007, +0.048] | 0.42 |  |
| iforest | event_recall | event_mild | frozen: scenario - gap-free | -0.029 [-0.051, -0.009] | 0.75 |  |
| iforest | event_recall | event_mild | recalibrated - frozen (same scenario) | +0.012 [+0.004, +0.023] | 1 |  |
| iforest | event_recall | mar@10 | frozen: scenario - gap-free | -0.152 [-0.248, -0.071] | 0.00682 | yes |
| iforest | event_recall | mar@10 | recalibrated - frozen (same scenario) | +0.118 [+0.067, +0.179] | 0.0121 | yes |
| iforest | event_recall | mar@30 | frozen: scenario - gap-free | -0.243 [-0.351, -0.145] | 0.0042 | yes |
| iforest | event_recall | mar@30 | recalibrated - frozen (same scenario) | +0.181 [+0.103, +0.270] | 0.0112 | yes |
| iforest | event_recall | mar@50 | frozen: scenario - gap-free | -0.295 [-0.400, -0.199] | 0.00151 | yes |
| iforest | event_recall | mar@50 | recalibrated - frozen (same scenario) | +0.193 [+0.118, +0.275] | 0.00846 | yes |
| iforest | event_recall | mcar@10 | frozen: scenario - gap-free | -0.008 [-0.024, +0.007] | 1 |  |
| iforest | event_recall | mcar@10 | recalibrated - frozen (same scenario) | +0.009 [+0.003, +0.017] | 0.748 |  |
| iforest | event_recall | mcar@30 | frozen: scenario - gap-free | -0.061 [-0.097, -0.027] | 0.343 |  |
| iforest | event_recall | mcar@30 | recalibrated - frozen (same scenario) | +0.024 [+0.010, +0.041] | 0.329 |  |
| iforest | event_recall | mcar@50 | frozen: scenario - gap-free | -0.122 [-0.182, -0.067] | 0.0514 |  |
| iforest | event_recall | mcar@50 | recalibrated - frozen (same scenario) | +0.049 [+0.021, +0.081] | 0.189 |  |
| iforest | event_recall | mnar@10 | frozen: scenario - gap-free | -0.480 [-0.578, -0.378] | 0.000786 | yes |
| iforest | event_recall | mnar@10 | recalibrated - frozen (same scenario) | +0.270 [+0.184, +0.356] | 0.00211 | yes |
| iforest | event_recall | mnar@30 | frozen: scenario - gap-free | -0.597 [-0.693, -0.491] | 0.000786 | yes |
| iforest | event_recall | mnar@30 | recalibrated - frozen (same scenario) | +0.361 [+0.256, +0.465] | 0.00151 | yes |
| iforest | event_recall | mnar@50 | frozen: scenario - gap-free | -0.632 [-0.728, -0.526] | 0.000786 | yes |
| iforest | event_recall | mnar@50 | recalibrated - frozen (same scenario) | +0.374 [+0.276, +0.470] | 0.00151 | yes |
| pca | fa_per_1k | block@10 | frozen: scenario - gap-free | +16.303 [+11.215, +21.640] | 0.0012 | yes |
| pca | fa_per_1k | block@10 | recalibrated - frozen (same scenario) | -65.998 [-104.584, -32.030] | 4.68e-06 | yes |
| pca | fa_per_1k | block@30 | frozen: scenario - gap-free | +42.962 [+29.808, +56.376] | 0.0012 | yes |
| pca | fa_per_1k | block@30 | recalibrated - frozen (same scenario) | -127.645 [-191.845, -70.104] | 0.00115 | yes |
| pca | fa_per_1k | block@50 | frozen: scenario - gap-free | +62.684 [+43.867, +82.021] | 1.15e-05 | yes |
| pca | fa_per_1k | block@50 | recalibrated - frozen (same scenario) | -157.848 [-229.467, -94.181] | 0.00115 | yes |
| pca | fa_per_1k | event_leak | frozen: scenario - gap-free | +10.424 [+7.002, +14.163] | 0.00115 | yes |
| pca | fa_per_1k | event_leak | recalibrated - frozen (same scenario) | -52.552 [-85.302, -24.902] | 0.0012 | yes |
| pca | fa_per_1k | event_mild | frozen: scenario - gap-free | +5.325 [+3.532, +7.306] | 0.00151 | yes |
| pca | fa_per_1k | event_mild | recalibrated - frozen (same scenario) | -26.610 [-45.232, -11.470] | 0.00207 | yes |
| pca | fa_per_1k | mar@10 | frozen: scenario - gap-free | +18.121 [+10.787, +26.114] | 0.00165 | yes |
| pca | fa_per_1k | mar@10 | recalibrated - frozen (same scenario) | -67.385 [-107.680, -31.423] | 0.00115 | yes |
| pca | fa_per_1k | mar@30 | frozen: scenario - gap-free | +34.353 [+22.189, +47.081] | 0.00176 | yes |
| pca | fa_per_1k | mar@30 | recalibrated - frozen (same scenario) | -106.712 [-161.160, -57.172] | 0.00115 | yes |
| pca | fa_per_1k | mar@50 | frozen: scenario - gap-free | +50.371 [+33.929, +67.230] | 2.5e-06 | yes |
| pca | fa_per_1k | mar@50 | recalibrated - frozen (same scenario) | -120.840 [-174.253, -71.232] | 0.00115 | yes |
| pca | fa_per_1k | mcar@10 | frozen: scenario - gap-free | +10.468 [+7.014, +14.235] | 4.68e-06 | yes |
| pca | fa_per_1k | mcar@10 | recalibrated - frozen (same scenario) | -47.271 [-77.714, -21.597] | 0.00115 | yes |
| pca | fa_per_1k | mcar@30 | frozen: scenario - gap-free | +27.708 [+18.684, +37.328] | 0.0012 | yes |
| pca | fa_per_1k | mcar@30 | recalibrated - frozen (same scenario) | -91.820 [-143.654, -47.337] | 0.00115 | yes |
| pca | fa_per_1k | mcar@50 | frozen: scenario - gap-free | +42.284 [+28.643, +56.613] | 4.68e-06 | yes |
| pca | fa_per_1k | mcar@50 | recalibrated - frozen (same scenario) | -115.215 [-171.845, -64.970] | 0.00115 | yes |
| pca | fa_per_1k | mnar@10 | frozen: scenario - gap-free | -21.667 [-36.199, -9.410] | 0.0573 |  |
| pca | fa_per_1k | mnar@10 | recalibrated - frozen (same scenario) | +3.916 [-20.911, +27.316] | 1 |  |
| pca | fa_per_1k | mnar@30 | frozen: scenario - gap-free | -27.091 [-43.289, -13.253] | 0.00373 | yes |
| pca | fa_per_1k | mnar@30 | recalibrated - frozen (same scenario) | +11.833 [-10.601, +33.298] | 1 |  |
| pca | fa_per_1k | mnar@50 | frozen: scenario - gap-free | -27.402 [-45.572, -11.278] | 0.128 |  |
| pca | fa_per_1k | mnar@50 | recalibrated - frozen (same scenario) | +8.509 [-14.029, +29.583] | 1 |  |
| pca | event_recall | block@10 | frozen: scenario - gap-free | +0.018 [+0.005, +0.035] | 1 |  |
| pca | event_recall | block@10 | recalibrated - frozen (same scenario) | -0.018 [-0.032, -0.006] | 0.42 |  |
| pca | event_recall | block@30 | frozen: scenario - gap-free | +0.024 [-0.002, +0.060] | 1 |  |
| pca | event_recall | block@30 | recalibrated - frozen (same scenario) | -0.039 [-0.060, -0.020] | 0.107 |  |
| pca | event_recall | block@50 | frozen: scenario - gap-free | +0.030 [-0.002, +0.075] | 1 |  |
| pca | event_recall | block@50 | recalibrated - frozen (same scenario) | -0.066 [-0.100, -0.036] | 0.0724 |  |
| pca | event_recall | event_leak | frozen: scenario - gap-free | +0.027 [-0.001, +0.067] | 1 |  |
| pca | event_recall | event_leak | recalibrated - frozen (same scenario) | -0.015 [-0.026, -0.005] | 0.748 |  |
| pca | event_recall | event_mild | frozen: scenario - gap-free | +0.021 [-0.001, +0.050] | 1 |  |
| pca | event_recall | event_mild | recalibrated - frozen (same scenario) | -0.009 [-0.018, -0.002] | 1 |  |
| pca | event_recall | mar@10 | frozen: scenario - gap-free | +0.007 [-0.000, +0.016] | 1 |  |
| pca | event_recall | mar@10 | recalibrated - frozen (same scenario) | -0.027 [-0.047, -0.009] | 0.592 |  |
| pca | event_recall | mar@30 | frozen: scenario - gap-free | +0.009 [-0.011, +0.033] | 1 |  |
| pca | event_recall | mar@30 | recalibrated - frozen (same scenario) | -0.060 [-0.087, -0.033] | 0.107 |  |
| pca | event_recall | mar@50 | frozen: scenario - gap-free | -0.007 [-0.041, +0.033] | 1 |  |
| pca | event_recall | mar@50 | recalibrated - frozen (same scenario) | -0.066 [-0.101, -0.035] | 0.0515 |  |
| pca | event_recall | mcar@10 | frozen: scenario - gap-free | +0.020 [+0.003, +0.043] | 1 |  |
| pca | event_recall | mcar@10 | recalibrated - frozen (same scenario) | -0.015 [-0.027, -0.005] | 0.592 |  |
| pca | event_recall | mcar@30 | frozen: scenario - gap-free | +0.034 [+0.006, +0.076] | 1 |  |
| pca | event_recall | mcar@30 | recalibrated - frozen (same scenario) | -0.024 [-0.040, -0.010] | 0.299 |  |
| pca | event_recall | mcar@50 | frozen: scenario - gap-free | +0.030 [+0.000, +0.070] | 1 |  |
| pca | event_recall | mcar@50 | recalibrated - frozen (same scenario) | -0.031 [-0.050, -0.014] | 0.214 |  |
| pca | event_recall | mnar@10 | frozen: scenario - gap-free | -0.359 [-0.493, -0.230] | 0.0042 | yes |
| pca | event_recall | mnar@10 | recalibrated - frozen (same scenario) | +0.140 [+0.050, +0.238] | 0.298 |  |
| pca | event_recall | mnar@30 | frozen: scenario - gap-free | -0.414 [-0.547, -0.282] | 0.00296 | yes |
| pca | event_recall | mnar@30 | recalibrated - frozen (same scenario) | +0.130 [+0.061, +0.200] | 0.18 |  |
| pca | event_recall | mnar@50 | frozen: scenario - gap-free | -0.437 [-0.569, -0.301] | 0.00296 | yes |
| pca | event_recall | mnar@50 | recalibrated - frozen (same scenario) | +0.081 [+0.019, +0.145] | 1 |  |

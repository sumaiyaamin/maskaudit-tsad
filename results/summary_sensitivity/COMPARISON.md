# Sensitivity comparison (generated)
Primary = `smd_split_ffill` (split calibration, constant channels dropped). Unit = machine (27, machine-1-1 excluded).

## `smd_train_ffill` vs primary
Effect-level agreement (all statistics in tables A, B, C, D recomputed on the sensitivity data):

| table | rows | same sign | same Holm significance | CIs overlap |
|---|---|---|---|---|
| A | 112 | 98% | 100% | 100% |
| B_H1_single_switch | 56 | 100% | 95% | 100% |
| C_H3_thresholds | 168 | 99% | 97% | 100% |
| D | 28 | 100% | 100% | 100% |

Primary-significant rows that did NOT replicate (sign flip or lost significance): 2 of 178.

| table              | scen    |   model | quantity                                          |   metric |   contrast |   primary |   sens |
|:-------------------|:--------|--------:|:--------------------------------------------------|---------:|-----------:|----------:|-------:|
| B_H1_single_switch | mar@30  |     nan | practical: observed-only minus score-all (filled) |      nan |        nan |    -0.044 | -0.036 |
| B_H1_single_switch | mnar@10 |     nan | practical: observed-only minus score-all (filled) |      nan |        nan |    -0.047 | -0.041 |

Paired per-machine change in PR-AUC (sensitivity minus primary), deployable cells: median +0.0000, largest |mean change| 0.034 (mnar@10, mask_only/n/a); 0 of 60 cells significantly different after Holm.

## `smd_split_ffill_keepconst` vs primary
Effect-level agreement (all statistics in tables A, B, C, D recomputed on the sensitivity data):

| table | rows | same sign | same Holm significance | CIs overlap |
|---|---|---|---|---|
| A | 112 | 93% | 96% | 97% |
| B_H1_single_switch | 56 | 96% | 91% | 100% |
| C_H3_thresholds | 168 | 100% | 93% | 100% |
| D | 28 | 82% | 89% | 89% |

Primary-significant rows that did NOT replicate (sign flip or lost significance): 15 of 178.

| table              | scen       | model     | quantity                                          | metric              | contrast                              |   primary |   sens |
|:-------------------|:-----------|:----------|:--------------------------------------------------|:--------------------|:--------------------------------------|----------:|-------:|
| A                  | block@10   | iforest   | nan                                               | roc_auc             | nan                                   |     0.003 |  0.002 |
| A                  | block@30   | iforest   | nan                                               | roc_auc             | nan                                   |     0.011 |  0.008 |
| A                  | block@50   | iforest   | nan                                               | roc_auc             | nan                                   |     0.015 |  0.011 |
| A                  | block@50   | mask_only | nan                                               | pr_auc              | nan                                   |     0.001 |  0.001 |
| A                  | mcar@50    | mask_only | nan                                               | pr_auc              | nan                                   |     0.001 |  0     |
| B_H1_single_switch | mar@50     | nan       | practical: observed-only minus score-all (filled) | nan                 | nan                                   |    -0.061 | -0.051 |
| B_H1_single_switch | mnar@30    | nan       | H1: |support| - |fill|                            | nan                 | nan                                   |    -0.135 | -0.121 |
| B_H1_single_switch | mnar@50    | nan       | H1: |support| - |fill|                            | nan                 | nan                                   |    -0.129 | -0.132 |
| C_H3_thresholds    | block@10   | iforest   | nan                                               | fa_per_1k           | frozen: scenario - gap-free           |    -0.804 | -0.581 |
| C_H3_thresholds    | block@50   | iforest   | nan                                               | fa_per_1k           | frozen: scenario - gap-free           |    -3.104 | -2.889 |
| C_H3_thresholds    | event_mild | iforest   | nan                                               | fa_per_1k           | frozen: scenario - gap-free           |    -0.282 | -0.266 |
| C_H3_thresholds    | event_mild | iforest   | nan                                               | fa_per_1k           | recalibrated - frozen (same scenario) |     1.591 |  1.845 |
| C_H3_thresholds    | mcar@30    | iforest   | nan                                               | fa_per_1k           | frozen: scenario - gap-free           |    -1.512 | -1.588 |
| D                  | block@50   | nan       | nan                                               | pr_auc - prevalence | nan                                   |     0.001 |  0.001 |
| D                  | mcar@50    | nan       | nan                                               | pr_auc - prevalence | nan                                   |     0.001 |  0     |

Paired per-machine change in PR-AUC (sensitivity minus primary), deployable cells: median -0.0003, largest |mean change| 0.075 (event_mild, mask_only/n/a); 7 of 60 cells significantly different after Holm.

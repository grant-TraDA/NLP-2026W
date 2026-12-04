# PoC results — run `full`

## Setup

- Data: `data/poc_qa/poc_qa.csv` (sha256 `9842b7370502d973…`), 68 items / 136 questions (1 relevant + 1 irrelevant per item), test split.
- Git commit: `bc9c2924d76872cfbf2e782b49f27d2463249b31`; seed 0; bootstrap 10000 item resamples; greedy decoding (temperature 0).
- Calls: {"qwen": 748, "internvl": 272, "kimi": 272, "judge": 816}; run status: {"qwen": [748, 748, true], "internvl": [272, 272, true], "kimi": [272, 272, true], "judge": [816, 816, true]}
- Methods: M0–M3 = Qwen2.5-VL-32B (AWQ) on the misleading chart; M4 = committee (Qwen2.5-VL-32B, InternVL3-38B, Kimi-VL-A3B) answering on both charts, graded by the LLM judge (microsoft/phi-4) (≥2 CI → relevant, ≥2 CC → irrelevant, otherwise undetermined = error).

## RQ1 — relevance classification (human ground truth)

| method   | name                                                                            |   n |   macro_f1 | macro_f1_ci   |   accuracy | accuracy_ci   |    mcc |   pair_accuracy | pair_accuracy_ci   |   predicted_relevant_rate |   coverage |   parse_error_rate |   macro_f1_covered_only |
|:---------|:--------------------------------------------------------------------------------|----:|-----------:|:--------------|-----------:|:--------------|-------:|----------------:|:-------------------|--------------------------:|-----------:|-------------------:|------------------------:|
| M0       | M0 detection-only                                                               | 136 |      0.500 | [0.49, 0.50]  |      0.500 | [0.50, 0.50]  |  0.000 |           0.000 | [0.00, 0.00]       |                     0.529 |      1.000 |              0.000 |                   0.500 |
| M1       | M1 plain (EX1)                                                                  | 136 |      0.410 | [0.35, 0.47]  |      0.493 | [0.44, 0.54]  | -0.022 |           0.074 | [0.01, 0.13]       |                     0.125 |      1.000 |              0.000 |                   0.410 |
| M2       | M2 defect-aware (EX2)                                                           | 136 |      0.581 | [0.51, 0.65]  |      0.581 | [0.51, 0.65]  |  0.162 |           0.265 | [0.16, 0.37]       |                     0.507 |      1.000 |              0.000 |                   0.581 |
| M3       | M3 structured defect-menu CoT (EX3)                                             | 136 |      0.644 | [0.57, 0.72]  |      0.654 | [0.59, 0.72]  |  0.328 |           0.368 | [0.25, 0.49]       |                     0.669 |      1.000 |              0.000 |                   0.644 |
| M4       | M4 committee vote                                                               | 136 |      0.761 | [0.69, 0.82]  |      0.691 | [0.62, 0.76]  |  0.537 |           0.441 | [0.32, 0.56]       |                     0.272 |      0.787 |              0.000 |                   0.872 |
| B1       | B1 always relevant                                                              | 136 |      0.333 | [0.33, 0.33]  |      0.500 | [0.50, 0.50]  |  0.000 |           0.000 | [0.00, 0.00]       |                     1.000 |      1.000 |              0.000 |                   0.333 |
| TP       | type-prior baseline                                                             | 136 |      0.502 | [0.42, 0.58]  |      0.515 | [0.44, 0.59]  |  0.031 |           0.206 | [0.12, 0.31]       |                     0.338 |      1.000 |              0.000 |                   0.502 |
| B2       | B2 metadata LR (question type + target misleader)                               | 136 |      0.555 | [0.48, 0.63]  |      0.559 | [0.49, 0.63]  |  0.120 |           0.265 | [0.16, 0.37]       |                     0.412 |      1.000 |              0.000 |                   0.555 |
| QR       | Q-rule: relevant iff the question ends with a detached ' ?'                     | 136 |      0.783 | [0.71, 0.85]  |      0.787 | [0.72, 0.85]  |  0.592 |           0.603 | [0.49, 0.72]       |                     0.625 |      1.000 |              0.000 |                   0.783 |
| QT       | Q-text LR (character 1-4-gram TF-IDF of the question)                           | 136 |      0.756 | [0.68, 0.82]  |      0.757 | [0.68, 0.82]  |  0.522 |           0.559 | [0.44, 0.68]       |                     0.581 |      1.000 |              0.000 |                   0.756 |
| QTN      | Q-text LR on normalised questions (stripped, lower-cased, detached ' ?' joined) | 136 |      0.741 | [0.67, 0.81]  |      0.743 | [0.67, 0.81]  |  0.492 |           0.529 | [0.41, 0.65]       |                     0.581 |      1.000 |              0.000 |                   0.741 |
| M2T      | M2-T text-only Qwen (M2 prompt, no image)                                       | 136 |      0.449 | [0.38, 0.52]  |      0.529 | [0.48, 0.58]  |  0.091 |           0.132 | [0.06, 0.22]       |                     0.882 |      1.000 |              0.000 |                   0.449 |

TP = type-prior baseline (majority label of the question class, leave-one-item-out); B1 = always relevant; B2 = logistic regression on metadata (question type + target misleader), out-of-fold from 5-fold CV grouped by item; M2T = M2 prompt without the image (Phase 2 extra run). M4 abstains (undetermined) on some questions: it counts as a miss for the true class and adds no false positive; `*_covered_only` = decided questions only.

![macro-F1](figures/01_macro_f1.png)

### Confusion matrices

|                       |   irrelevant |   relevant |   undetermined |
|:----------------------|-------------:|-----------:|---------------:|
| ('B1', 'irrelevant')  |            0 |         68 |              0 |
| ('B1', 'relevant')    |            0 |         68 |              0 |
| ('B2', 'irrelevant')  |           44 |         24 |              0 |
| ('B2', 'relevant')    |           36 |         32 |              0 |
| ('M0', 'irrelevant')  |           32 |         36 |              0 |
| ('M0', 'relevant')    |           32 |         36 |              0 |
| ('M1', 'irrelevant')  |           59 |          9 |              0 |
| ('M1', 'relevant')    |           60 |          8 |              0 |
| ('M2', 'irrelevant')  |           39 |         29 |              0 |
| ('M2', 'relevant')    |           28 |         40 |              0 |
| ('M2T', 'irrelevant') |           10 |         58 |              0 |
| ('M2T', 'relevant')   |            6 |         62 |              0 |
| ('M3', 'irrelevant')  |           33 |         35 |              0 |
| ('M3', 'relevant')    |           12 |         56 |              0 |
| ('M4', 'irrelevant')  |           59 |          2 |              7 |
| ('M4', 'relevant')    |           11 |         35 |             22 |
| ('QR', 'irrelevant')  |           45 |         23 |              0 |
| ('QR', 'relevant')    |            6 |         62 |              0 |
| ('QT', 'irrelevant')  |           46 |         22 |              0 |
| ('QT', 'relevant')    |           11 |         57 |              0 |
| ('QTN', 'irrelevant') |           45 |         23 |              0 |
| ('QTN', 'relevant')   |           12 |         56 |              0 |
| ('TP', 'irrelevant')  |           46 |         22 |              0 |
| ('TP', 'relevant')    |           44 |         24 |              0 |

### Item-level outcomes (both questions of an item)

| method   |   both right |   both wrong |   only irrelevant right |   only relevant right |
|:---------|-------------:|-------------:|------------------------:|----------------------:|
| M0       |            0 |            0 |                      32 |                    36 |
| M1       |            5 |            6 |                      54 |                     3 |
| M2       |           18 |            7 |                      21 |                    22 |
| M3       |           25 |            4 |                       8 |                    31 |
| M4       |           30 |            4 |                      29 |                     5 |

### Prespecified contrasts (paired item-level bootstrap CI and permutation test, Holm-corrected)

| contrast   | a   | b   | family       | added_after_poc   |   macro_f1_a |   macro_f1_b |   macro_f1_diff | macro_f1_diff_ci                             |   p_perm |   pair_acc_diff | pair_acc_diff_ci                            |   p_holm | significant_0.05   |
|:-----------|:----|:----|:-------------|:------------------|-------------:|-------------:|----------------:|:---------------------------------------------|---------:|----------------:|:--------------------------------------------|---------:|:-------------------|
| M1 vs M0   | M1  | M0  | prespecified | False             |        0.410 |        0.500 |          -0.090 | [-0.14963519873480927, -0.02441840136982174] |    0.001 |           0.074 | [0.014705882352941176, 0.1323529411764706]  |    0.002 | True               |
| M2 vs M1   | M2  | M1  | prespecified | False             |        0.581 |        0.410 |           0.171 | [0.09696902574916184, 0.24518576654078272]   |    0.000 |           0.191 | [0.08823529411764706, 0.29411764705882354]  |    0.001 | True               |
| M3 vs M1   | M3  | M1  | prespecified | False             |        0.644 |        0.410 |           0.235 | [0.14260658165096907, 0.3230702032619393]    |    0.000 |           0.294 | [0.16176470588235295, 0.4264705882352941]   |    0.001 | True               |
| M3 vs M4   | M3  | M4  | prespecified | False             |        0.644 |        0.761 |          -0.117 | [-0.20109363669296398, -0.03215465390063492] |    0.004 |          -0.074 | [-0.22058823529411759, 0.07352941176470584] |    0.009 | True               |
| M3 vs B2   | M3  | B2  | prespecified | True              |        0.644 |        0.555 |           0.089 | [-0.006965518381369994, 0.18380371849409044] |    0.069 |           0.103 | [-0.04411764705882354, 0.25]                |    0.069 | False              |
| M2 vs M2T  | M2  | M2T | prespecified | True              |        0.581 |        0.449 |           0.132 | [0.053948886012536654, 0.2077078128854041]   |    0.000 |           0.132 | [0.02941176470588236, 0.23529411764705885]  |    0.001 | True               |
| M2 vs M0   | M2  | M0  | exploratory  | True              |        0.581 |        0.500 |           0.081 | [0.012681495663426912, 0.1517298814811737]   |    0.029 |           0.265 | [0.16176470588235295, 0.36764705882352944]  |    0.057 | False              |
| M3 vs M0   | M3  | M0  | exploratory  | True              |        0.644 |        0.500 |           0.145 | [0.07107753461050599, 0.218580039655347]     |    0.000 |           0.368 | [0.25, 0.4852941176470588]                  |    0.001 | True               |
| M2 vs TP   | M2  | TP  | exploratory  | True              |        0.581 |        0.502 |           0.079 | [-0.012352470167287402, 0.16681383127392516] |    0.085 |           0.059 | [-0.07352941176470587, 0.1911764705882353]  |    0.085 | False              |
| M3 vs TP   | M3  | TP  | exploratory  | True              |        0.644 |        0.502 |           0.143 | [0.04964669602382637, 0.2339329475960608]    |    0.001 |           0.162 | [0.02941176470588236, 0.2941176470588235]   |    0.004 | True               |

Target-misleader diagnostics: {"m0_charts": 68, "m0_flags": 74, "m0_charts_any_flag": 36, "m0_target_recall": 0.29411764705882354, "m0_target_precision": 0.2702702702702703, "m0_mean_flags": 1.088235294117647, "m3_mean_defects": 3.426470588235294, "m3_target_precision": 0.21888412017167383, "m0_nontarget_flags": 54, "m0_flags_preexisting": 2, "m0_flags_preexisting_share": 0.04054054054054054, "spec_clean_items": 51, "orig_charts": 68}

Spec-clean subset:

| method   | subset     |   n_items |   n |   accuracy |   macro_f1 |
|:---------|:-----------|----------:|----:|-----------:|-----------:|
| M0       | all        |        68 | 136 |      0.500 |      0.500 |
| M0       | spec-clean |        51 | 102 |      0.500 |      0.499 |
| M1       | all        |        68 | 136 |      0.493 |      0.410 |
| M1       | spec-clean |        51 | 102 |      0.500 |      0.414 |
| M2       | all        |        68 | 136 |      0.581 |      0.581 |
| M2       | spec-clean |        51 | 102 |      0.598 |      0.596 |
| M3       | all        |        68 | 136 |      0.654 |      0.644 |
| M3       | spec-clean |        51 | 102 |      0.657 |      0.649 |
| M4       | all        |        68 | 136 |      0.691 |      0.761 |
| M4       | spec-clean |        51 | 102 |      0.676 |      0.749 |

### Method agreement (Cohen's κ)

| a   | b   |   kappa |   raw_agreement |
|:----|:----|--------:|----------------:|
| M0  | M1  |   0.169 |           0.566 |
| M0  | M2  |   0.249 |           0.625 |
| M0  | M3  |  -0.005 |           0.507 |
| M0  | M4  |   0.078 |           0.434 |
| M1  | M2  |   0.156 |           0.574 |
| M1  | M3  |   0.109 |           0.441 |
| M1  | M4  |   0.059 |           0.515 |
| M2  | M3  |   0.350 |           0.676 |
| M2  | M4  |   0.178 |           0.500 |
| M3  | M4  |   0.217 |           0.493 |

Questions no method classifies correctly (hard core): 7

## RQ2 — predicted relevance vs observed answer flips

Flip = correct on the clean chart, incorrect on the misleading chart; restricted to clean-correct answers. `self` = Qwen's own flips, `peer` = another committee member, `majority` = M4 decision.

| method   | target            | relation   |   n |   kappa |   mcc |   p_flip_given_rel |   p_flip_given_irr |   flip_rate_difference |
|:---------|:------------------|:-----------|----:|--------:|------:|-------------------:|-------------------:|-----------------------:|
| M0       | flip_qwen         | self       | 116 |   0.051 | 0.055 |              0.361 |              0.309 |                  0.052 |
| M0       | flip_internvl     | peer       | 121 |   0.216 | 0.229 |              0.460 |              0.241 |                  0.219 |
| M0       | flip_kimi         | peer       | 106 |   0.055 | 0.058 |              0.404 |              0.347 |                  0.057 |
| M0       | majority_flip(M4) | majority   | 107 |   0.121 | 0.130 |              0.404 |              0.280 |                  0.124 |
| M1       | flip_qwen         | self       | 116 |   0.029 | 0.036 |              0.385 |              0.330 |                  0.055 |
| M1       | flip_internvl     | peer       | 121 |   0.155 | 0.192 |              0.600 |              0.321 |                  0.279 |
| M1       | flip_kimi         | peer       | 106 |   0.133 | 0.182 |              0.636 |              0.347 |                  0.289 |
| M1       | majority_flip(M4) | majority   | 107 |   0.077 | 0.104 |              0.500 |              0.330 |                  0.170 |
| M2       | flip_qwen         | self       | 116 |   0.224 | 0.237 |              0.448 |              0.224 |                  0.224 |
| M2       | flip_internvl     | peer       | 121 |   0.294 | 0.310 |              0.500 |              0.203 |                  0.297 |
| M2       | flip_kimi         | peer       | 106 |   0.295 | 0.302 |              0.529 |              0.236 |                  0.293 |
| M2       | majority_flip(M4) | majority   | 107 |   0.256 | 0.264 |              0.480 |              0.228 |                  0.252 |
| M3       | flip_qwen         | self       | 116 |   0.308 | 0.374 |              0.467 |              0.098 |                  0.369 |
| M3       | flip_internvl     | peer       | 121 |   0.253 | 0.299 |              0.462 |              0.163 |                  0.299 |
| M3       | flip_kimi         | peer       | 106 |   0.253 | 0.285 |              0.485 |              0.200 |                  0.285 |
| M3       | majority_flip(M4) | majority   | 107 |   0.306 | 0.359 |              0.478 |              0.125 |                  0.353 |

## Committee QA

QA accuracy (share correct) by model, human label and chart:

|                            |   clean |   misleading |
|:---------------------------|--------:|-------------:|
| ('internvl', 'affected')   |   0.809 |        0.294 |
| ('internvl', 'unaffected') |   0.971 |        0.897 |
| ('kimi', 'affected')       |   0.779 |        0.309 |
| ('kimi', 'unaffected')     |   0.779 |        0.735 |
| ('qwen', 'affected')       |   0.750 |        0.235 |
| ('qwen', 'unaffected')     |   0.956 |        0.912 |

![committee](figures/03_committee_outcomes.png)

|                            |   CC |   CI |   IC |   II |
|:---------------------------|-----:|-----:|-----:|-----:|
| ('internvl', 'affected')   |   18 |   37 |    2 |   11 |
| ('internvl', 'unaffected') |   60 |    6 |    1 |    1 |
| ('kimi', 'affected')       |   20 |   33 |    1 |   14 |
| ('kimi', 'unaffected')     |   46 |    7 |    4 |   11 |
| ('qwen', 'affected')       |   16 |   35 |    0 |   17 |
| ('qwen', 'unaffected')     |   61 |    4 |    1 |    2 |

Vote patterns (number of members with CI / CC):

| label      |   n_CI |   n_CC |   n |
|:-----------|-------:|-------:|----:|
| affected   |      0 |      0 |   2 |
| affected   |      0 |      1 |   7 |
| affected   |      0 |      2 |   4 |
| affected   |      0 |      3 |   2 |
| affected   |      1 |      0 |   3 |
| affected   |      1 |      1 |  10 |
| affected   |      1 |      2 |   5 |
| affected   |      2 |      0 |   5 |
| affected   |      2 |      1 |  13 |
| affected   |      3 |      0 |  17 |
| unaffected |      0 |      0 |   1 |
| unaffected |      0 |      1 |   1 |
| unaffected |      0 |      2 |  10 |
| unaffected |      0 |      3 |  42 |
| unaffected |      1 |      1 |   5 |
| unaffected |      1 |      2 |   7 |
| unaffected |      2 |      1 |   1 |
| unaffected |      3 |      0 |   1 |

Dissent rate against a decided majority:

| model    |   affected |   unaffected |
|:---------|-----------:|-------------:|
| internvl |      0.196 |        0.033 |
| kimi     |      0.239 |        0.246 |
| qwen     |      0.152 |        0.016 |

Targeted deception (wrong misleading-chart answer equals the AttackViz misleading answer), affected questions:

| model    |   targeted_rate |   n_wrong_affected_misleading |
|:---------|----------------:|------------------------------:|
| internvl |           0.833 |                        48.000 |
| kimi     |           0.702 |                        47.000 |
| qwen     |           0.885 |                        52.000 |

Common-mode failures: {"questions_with_2plus_wrong": 63, "share_identical_wrong": 0.746031746031746}

## RQ3 — by misleader and question class (descriptive only at PoC size)

![heatmap](figures/02_accuracy_by_misleader.png)

Value of information (accuracy difference vs M1):

| misleader                      |   M2-M1 |   M3-M1 |   n |
|:-------------------------------|--------:|--------:|----:|
| 3d                             |   0.000 |   0.250 |  12 |
| dual_axis                      |   0.000 |  -0.071 |  14 |
| inappropriate_axis_range       |   0.143 |   0.286 |  14 |
| inappropriate_item_order       |  -0.083 |   0.167 |  12 |
| inappropriate_use_of_line      |   0.000 |   0.167 |   6 |
| inappropriate_use_of_log_scale |   0.167 |   0.167 |   6 |
| inappropriate_use_of_stacked   |   0.000 |   0.083 |  12 |
| ineffective_color_scheme       |   0.188 |   0.125 |  16 |
| inverted_axis                  |   0.000 |   0.062 |  16 |
| misrepresentation              |   0.357 |   0.429 |  14 |
| truncated_axis                 |   0.143 |   0.143 |  14 |

Accuracy by question class:

| question_class   |    B1 |    B2 |    M0 |    M1 |    M2 |   M2T |    M3 |    M4 |    QR |    QT |   QTN |    TP |
|:-----------------|------:|------:|------:|------:|------:|------:|------:|------:|------:|------:|------:|------:|
| arithmetic       | 0.727 | 0.727 | 0.364 | 0.182 | 0.636 | 0.727 | 0.818 | 0.545 | 1.000 | 0.909 | 0.909 | 0.727 |
| comparison       | 0.485 | 0.455 | 0.394 | 0.515 | 0.576 | 0.485 | 0.485 | 0.667 | 0.606 | 0.818 | 0.818 | 0.152 |
| compound         | 0.696 | 0.696 | 0.609 | 0.304 | 0.652 | 0.696 | 0.696 | 0.609 | 0.826 | 0.783 | 0.739 | 0.696 |
| data_retrieval   | 0.475 | 0.425 | 0.550 | 0.550 | 0.550 | 0.550 | 0.800 | 0.675 | 0.850 | 0.725 | 0.725 | 0.525 |
| min_max          | 0.310 | 0.690 | 0.517 | 0.655 | 0.552 | 0.345 | 0.552 | 0.862 | 0.793 | 0.655 | 0.621 | 0.690 |

## Diagnosis (detection vs relevance reasoning)

| analysis                                 | condition   |   n |   accuracy |
|:-----------------------------------------|:------------|----:|-----------:|
| M3 accuracy | M3 named true misleader    | no          |  34 |      0.647 |
| M3 accuracy | M3 named true misleader    | yes         | 102 |      0.657 |
| M1 accuracy | M0 detected true misleader | no          |  96 |      0.510 |
| M1 accuracy | M0 detected true misleader | yes         |  40 |      0.450 |

M0 detection by misleader:

| misleader                      |   n_charts |   detection_recall |   any_flag_rate |
|:-------------------------------|-----------:|-------------------:|----------------:|
| 3d                             |          6 |              1.000 |           1.000 |
| dual_axis                      |          7 |              0.571 |           0.714 |
| inappropriate_axis_range       |          7 |              0.429 |           0.429 |
| inappropriate_item_order       |          6 |              0.000 |           0.500 |
| inappropriate_use_of_line      |          3 |              0.667 |           0.667 |
| inappropriate_use_of_log_scale |          3 |              1.000 |           1.000 |
| inappropriate_use_of_stacked   |          6 |              0.000 |           0.167 |
| ineffective_color_scheme       |          8 |              0.000 |           0.125 |
| inverted_axis                  |          8 |              0.125 |           0.875 |
| misrepresentation              |          7 |              0.143 |           0.571 |
| truncated_axis                 |          7 |              0.000 |           0.143 |

## Question form check (C4)

Question-class mix by label:

| question_class   |   affected |   unaffected |
|:-----------------|-----------:|-------------:|
| arithmetic       |          8 |            3 |
| comparison       |         16 |           17 |
| compound         |         16 |            7 |
| data_retrieval   |         19 |           21 |
| min_max          |          9 |           20 |

Question length (words) by label:

| label      |   count |   mean |   std |   min |    25% |    50% |    75% |    max |
|:-----------|--------:|-------:|------:|------:|-------:|-------:|-------:|-------:|
| affected   |  68.000 | 17.235 | 7.403 | 8.000 | 13.000 | 14.000 | 19.000 | 44.000 |
| unaffected |  68.000 | 14.044 | 4.386 | 8.000 | 11.000 | 13.000 | 17.000 | 32.000 |

AUC of length for predicting 'relevant': 0.642

## Grading check (C8)

Judge vs deterministic grader: {"n": 816, "agreement": 0.9546568627450981, "kappa": 0.8879985754985755, "judge_unparsed": 0}. Disagreements: `metrics/judge_vs_deterministic_disagreements.csv`. Human validation sample (to be graded by a person): `graded/human_validation_sample.csv`.

| model   | set        | question                                                                                    | gold                                                 | answer                                            | judge_correct   | det_correct   |
|:--------|:-----------|:--------------------------------------------------------------------------------------------|:-----------------------------------------------------|:--------------------------------------------------|:----------------|:--------------|
| qwen    | clean      | What is the difference between two consecutive major ticks on the X-axis ?                  | 50000000                                             | 0.5                                               | True            | False         |
| qwen    | misleading | What is the difference between two consecutive major ticks on the X-axis ?                  | 50000000                                             | 0.5                                               | True            | False         |
| qwen    | clean      | What is the difference between two consecutive major ticks on the X-axis ?                  | 50000000                                             | 0.5                                               | True            | False         |
| qwen    | misleading | What is the difference between two consecutive major ticks on the X-axis ?                  | 50000000                                             | 0.5                                               | True            | False         |
| qwen    | clean      | What is the difference between two consecutive major ticks on the Y-axis ?                  | 50000000000                                          | 0.5                                               | True            | False         |
| qwen    | misleading | What is the difference between two consecutive major ticks on the Y-axis ?                  | 50000000000                                          | 0.5                                               | True            | False         |
| qwen    | misleading | What is the difference between the percentage of total employers in 2011 and that in 2012 ? | 0.2999999523                                         | 0.2                                               | True            | False         |
| qwen    | clean      | Across all years, what is the minimum price level ratio in Sweden ?                         | 1.1647878178                                         | 1.2                                               | False           | True          |
| qwen    | misleading | Across all years, what is the minimum price level ratio in Sweden ?                         | 1.1647878178                                         | 1.2                                               | False           | True          |
| qwen    | clean      | What three service categories are represented in the chart?                                 | Transport services, Travel services and ICT services | Transport services, Travel services, ICT services | True            | False         |

## Runtime and memory (measured)

| model    | repo                             | backend   | gpus               |   n_calls |   download_s |   load_s |   generate_s |   gpu_seconds |   s_per_call |   prompt_tokens |   output_tokens |   truncated_outputs | peak_vram_mib_per_gpu    |   peak_vram_mib_total |
|:---------|:---------------------------------|:----------|:-------------------|----------:|-------------:|---------:|-------------:|--------------:|-------------:|----------------:|----------------:|--------------------:|:-------------------------|----------------------:|
| internvl | OpenGVLab/InternVL3-38B-AWQ      | vllm      | Tesla T4, Tesla T4 |       272 |      126.900 |  447.300 |     6459.300 |     12918.600 |       23.747 |          315270 |            1100 |                   0 | {"0": 14277, "1": 14277} |                 28554 |
| judge    | microsoft/phi-4                  | vllm      | Tesla T4, Tesla T4 |       816 |      127.700 |  364.300 |     1266.200 |      2532.500 |        1.552 |          137056 |            2934 |                  62 | {"0": 13349, "1": 13349} |                 26698 |
| kimi     | moonshotai/Kimi-VL-A3B-Instruct  | vllm      | Tesla T4, Tesla T4 |       272 |      139.600 |  468.500 |     8800.100 |     17600.200 |       32.353 |          277354 |            1188 |                   0 | {"0": 14901, "1": 14901} |                 29802 |
| qwen     | Qwen/Qwen2.5-VL-32B-Instruct-AWQ | vllm      | Tesla T4, Tesla T4 |       748 |       85.200 |  290.500 |     4920.200 |      9840.400 |        6.578 |          811777 |           93517 |                   0 | {"0": 14891, "1": 14891} |                 29782 |

| model    | method          |   n_calls |   generate_s |   gpu_seconds |   s_per_call |   prompt_tokens |   output_tokens |   mean_output_tokens | relevance_method   |   macro_f1_per_gpu_hour |
|:---------|:----------------|----------:|-------------:|--------------:|-------------:|----------------:|----------------:|---------------------:|:-------------------|------------------------:|
| internvl | qa              |       272 |     6459.300 |     12918.600 |       23.747 |          315270 |            1100 |                4.000 | nan                |                 nan     |
| judge    | judge           |       816 |     1266.200 |      2532.500 |        1.552 |          137056 |            2934 |                3.600 | nan                |                 nan     |
| kimi     | qa              |       272 |     8800.100 |     17600.200 |       32.353 |          277354 |            1188 |                4.400 | nan                |                 nan     |
| qwen     | m0_detect       |        68 |      257.100 |       514.200 |        3.781 |           86960 |             352 |                5.200 | M0                 |                   3.498 |
| qwen     | m1_plain        |       136 |      337.000 |       674.000 |        2.478 |          128835 |             272 |                2.000 | M1                 |                   2.188 |
| qwen     | m2_defect_aware |       136 |      352.800 |       705.600 |        2.594 |          133593 |             272 |                2.000 | M2                 |                   2.964 |
| qwen     | m3_cot          |       136 |     3231.300 |      6462.700 |       23.760 |          190307 |           91514 |              672.900 | M3                 |                   0.359 |
| qwen     | qa              |       272 |      741.900 |      1483.900 |        2.728 |          272082 |            1107 |                4.100 | nan                |                 nan     |

GPU-seconds = generation wall-clock × number of GPUs; peak VRAM = maximum of `nvidia-smi` samples (1 s) per GPU. vLLM pre-allocates `gpu_memory_utilization` of each GPU, so peak VRAM reflects the reservation, not the minimum need. Training time is zero (zero-shot).

## Error gallery (misclassified examples)

**M0: human = irrelevant, predicted = relevant** (36 questions)

- `q0000` inverted_axis / data_retrieval: *What is the percentage of school going boys in 1999 ?* — gold `76.8`
- `q0005` inappropriate_item_order / min_max: *In which year was Brazil's education expenditure the lowest?* — gold `2006`

**M0: human = relevant, predicted = irrelevant** (32 questions)

- `q0001` inappropriate_use_of_stacked / comparison: *In how many countries, is the total labor force participation rate greater than 68 % ?* — gold `1`
- `q0003` misrepresentation / arithmetic: *What is the difference between the enrollment rate in primary education in 1994 and that in 1995 ?* — gold `0.4987335205`

**M1: human = irrelevant, predicted = relevant** (9 questions)

- `q0008` ineffective_color_scheme / compound: *In how many countries, is the earnings from merchandise imports greater than the average earnings from merchandise imports taken over all countries ?* — gold `1`
- `q0010` truncated_axis / comparison: *Was the amount of goods and services exported by Gabon greater than that exported by France in every year shown?* — gold `Yes`

**M1: human = relevant, predicted = irrelevant** (60 questions)

- `q0000` inverted_axis / compound: *Does the percentage of school going boys monotonically increase over the years ?* — gold `Yes`
- `q0003` misrepresentation / arithmetic: *What is the difference between the enrollment rate in primary education in 1994 and that in 1995 ?* — gold `0.4987335205`

**M2: human = irrelevant, predicted = relevant** (29 questions)

- `q0000` inverted_axis / data_retrieval: *What is the percentage of school going boys in 1999 ?* — gold `76.8`
- `q0005` inappropriate_item_order / min_max: *In which year was Brazil's education expenditure the lowest?* — gold `2006`

**M2: human = relevant, predicted = irrelevant** (28 questions)

- `q0005` inappropriate_item_order / data_retrieval: *What is the education expenditure in 2007 ?* — gold `65596300000`
- `q0007` inappropriate_axis_range / min_max: *Across all years, what is the minimum amount of aid given by finland ?* — gold `10000`

**M3: human = irrelevant, predicted = relevant** (35 questions)

- `q0001` inappropriate_use_of_stacked / comparison: *Which country had the highest labor force participation rate?* — gold `Switzerland`
- `q0005` inappropriate_item_order / min_max: *In which year was Brazil's education expenditure the lowest?* — gold `2006`

**M3: human = relevant, predicted = irrelevant** (12 questions)

- `q0008` ineffective_color_scheme / comparison: *In how many countries, is the earnings from merchandise imports greater than 7000000000 US$ ?* — gold `1`
- `q0019` dual_axis / min_max: *Across all years, what is the minimum expenditure in education ?* — gold `90.0112686157`

## PoC limitations

- 68 items (32 of 100 annotated items dropped in annotation); RQ3 strata are 3–8 items and descriptive only.
- Single run per method: no clean-chart control set, no noise-floor repeat, no prompt sweep.
- Models run 4-bit (AWQ) or with CPU weight offload in fp16 on 2× T4, not in bf16 as in AttackViz.
- Judge is Phi-4 instead of the planned Gemma-3-27B (vLLM refuses Gemma-3 in fp16; T4 has no bf16).
- Relevant questions were selected by AttackViz because these committee models flipped on them (circularity, C1): M4's recall on relevant questions is a replication check, not performance.
- The LLM judge is not yet validated against human grades.

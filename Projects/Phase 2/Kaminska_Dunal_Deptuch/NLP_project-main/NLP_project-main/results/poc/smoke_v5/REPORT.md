# PoC results — run `smoke`

## Setup

- Data: `data/poc_qa/poc_qa.csv` (sha256 `9842b7370502d973…`), 2 items / 4 questions (1 relevant + 1 irrelevant per item), test split.
- Git commit: `e47383f1a5e3b870de74ebd177d73e6cb19964d7-dirty`; seed 0; bootstrap 10000 item resamples; greedy decoding (temperature 0).
- Calls: {"qwen": 22, "internvl": 8, "kimi": 8, "judge": 16}; run status: {"qwen": [22, 22, true], "internvl": [8, 8, true], "kimi": [0, 8, false], "judge": [16, 16, true]}
- Methods: M0–M3 = Qwen2.5-VL-32B (AWQ) on the misleading chart; M4 = committee (Qwen2.5-VL-32B, InternVL3-38B, Kimi-VL-A3B) answering on both charts, graded by the LLM judge (microsoft/phi-4) (≥2 CI → relevant, ≥2 CC → irrelevant, otherwise undetermined = error).

## RQ1 — relevance classification (human ground truth)

| method   | name                         |   n |   macro_f1 | macro_f1_ci   |   accuracy | accuracy_ci   |   mcc |   pair_accuracy | pair_accuracy_ci   |   predicted_relevant_rate |   coverage |   parse_error_rate |   macro_f1_covered_only |
|:---------|:-----------------------------|----:|-----------:|:--------------|-----------:|:--------------|------:|----------------:|:-------------------|--------------------------:|-----------:|-------------------:|------------------------:|
| M0       | M0 detection-only            |   4 |      0.500 | [0.33, 0.50]  |      0.500 | [0.50, 0.50]  | 0.000 |           0.000 | [0.00, 0.00]       |                     0.500 |      1.000 |              0.000 |                   0.500 |
| M1       | M1 plain (EX1)               |   4 |      0.500 | [0.33, 0.50]  |      0.500 | [0.50, 0.50]  | 0.000 |           0.000 | [0.00, 0.00]       |                     0.500 |      1.000 |              0.000 |                   0.500 |
| M2       | M2 defect-aware (EX2)        |   4 |      0.733 | [0.33, 1.00]  |      0.750 | [0.50, 1.00]  | 0.577 |           0.500 | [0.00, 1.00]       |                     0.250 |      1.000 |              0.000 |                   0.733 |
| M3       | M3 self-reflective CoT (EX3) |   4 |      0.733 | [0.33, 1.00]  |      0.750 | [0.50, 1.00]  | 0.577 |           0.500 | [0.00, 1.00]       |                     0.750 |      1.000 |              0.000 |                   0.733 |
| M4       | M4 committee vote            |   4 |      0.833 | [0.50, 1.00]  |      0.750 | [0.50, 1.00]  | 0.671 |           0.500 | [0.00, 1.00]       |                     0.250 |      0.750 |              0.000 |                   1.000 |
| TP       | type-prior baseline          |   4 |      0.500 | [0.33, 0.50]  |      0.500 | [0.50, 0.50]  | 0.000 |           0.000 | [0.00, 0.00]       |                     0.500 |      1.000 |              0.000 |                   0.500 |

TP = type-prior baseline (majority label of the question class, leave-one-item-out; C4).

![macro-F1](figures/01_macro_f1.png)

### Confusion matrices

|                      |   irrelevant |   relevant |   undetermined |
|:---------------------|-------------:|-----------:|---------------:|
| ('M0', 'irrelevant') |            1 |          1 |              0 |
| ('M0', 'relevant')   |            1 |          1 |              0 |
| ('M1', 'irrelevant') |            1 |          1 |              0 |
| ('M1', 'relevant')   |            1 |          1 |              0 |
| ('M2', 'irrelevant') |            2 |          0 |              0 |
| ('M2', 'relevant')   |            1 |          1 |              0 |
| ('M3', 'irrelevant') |            1 |          1 |              0 |
| ('M3', 'relevant')   |            0 |          2 |              0 |
| ('M4', 'irrelevant') |            2 |          0 |              0 |
| ('M4', 'relevant')   |            0 |          1 |              1 |
| ('TP', 'irrelevant') |            1 |          1 |              0 |
| ('TP', 'relevant')   |            1 |          1 |              0 |

### Item-level outcomes (both questions of an item)

| method   |   both right |   only irrelevant right |   only relevant right |
|:---------|-------------:|------------------------:|----------------------:|
| M0       |            0 |                       1 |                     1 |
| M1       |            0 |                       1 |                     1 |
| M2       |            1 |                       1 |                     0 |
| M3       |            1 |                       0 |                     1 |
| M4       |            1 |                       1 |                     0 |

### McNemar tests (exact, Holm-corrected)

| contrast   |   a_only_correct |   b_only_correct |   acc_a |   acc_b |   p_value |   p_holm | significant_0.05   |
|:-----------|-----------------:|-----------------:|--------:|--------:|----------:|---------:|:-------------------|
| M1 vs M0   |                0 |                0 |   0.500 |   0.500 |     1.000 |    1.000 | False              |
| M2 vs M1   |                1 |                0 |   0.750 |   0.500 |     1.000 |    1.000 | False              |
| M3 vs M1   |                2 |                1 |   0.750 |   0.500 |     1.000 |    1.000 | False              |
| M3 vs M4   |                1 |                1 |   0.750 |   0.750 |     1.000 |    1.000 | False              |

### Method agreement (Cohen's κ)

| a   | b   |   kappa |   raw_agreement |
|:----|:----|--------:|----------------:|
| M0  | M1  |   1.000 |           1.000 |
| M0  | M2  |   0.500 |           0.750 |
| M0  | M3  |  -0.500 |           0.250 |
| M0  | M4  |   0.200 |           0.500 |
| M1  | M2  |   0.500 |           0.750 |
| M1  | M3  |  -0.500 |           0.250 |
| M1  | M4  |   0.200 |           0.500 |
| M2  | M3  |   0.200 |           0.500 |
| M2  | M4  |   0.556 |           0.750 |
| M3  | M4  |   0.273 |           0.500 |

Questions no method classifies correctly (hard core): 0

## RQ2 — predicted relevance vs observed answer flips

Flip = correct on the clean chart, incorrect on the misleading chart; restricted to clean-correct answers. `self` = Qwen's own flips, `peer` = another committee member, `majority` = M4 decision.

| method   | target            | relation   |   n |   kappa |   mcc |   p_flip_given_rel |   p_flip_given_irr |   flip_rate_difference |
|:---------|:------------------|:-----------|----:|--------:|------:|-------------------:|-------------------:|-----------------------:|
| M0       | flip_qwen         | self       |   4 |   0.000 | 0.000 |              0.500 |              0.500 |                  0.000 |
| M0       | flip_internvl     | peer       |   4 |   0.500 | 0.577 |              0.500 |              0.000 |                  0.500 |
| M0       | majority_flip(M4) | majority   |   3 |   0.400 | 0.500 |              0.500 |              0.000 |                  0.500 |
| M1       | flip_qwen         | self       |   4 |   0.000 | 0.000 |              0.500 |              0.500 |                  0.000 |
| M1       | flip_internvl     | peer       |   4 |   0.500 | 0.577 |              0.500 |              0.000 |                  0.500 |
| M1       | majority_flip(M4) | majority   |   3 |   0.400 | 0.500 |              0.500 |              0.000 |                  0.500 |
| M2       | flip_qwen         | self       |   4 |   0.500 | 0.577 |              1.000 |              0.333 |                  0.667 |
| M2       | flip_internvl     | peer       |   4 |   1.000 | 1.000 |              1.000 |              0.000 |                  1.000 |
| M2       | majority_flip(M4) | majority   |   3 |   1.000 | 1.000 |              1.000 |              0.000 |                  1.000 |
| M3       | flip_qwen         | self       |   4 |   0.500 | 0.577 |              0.667 |              0.000 |                  0.667 |
| M3       | flip_internvl     | peer       |   4 |   0.200 | 0.333 |              0.333 |              0.000 |                  0.333 |
| M3       | majority_flip(M4) | majority   |   3 |   0.400 | 0.500 |              0.500 |              0.000 |                  0.500 |

## Committee QA

QA accuracy (share correct) by model, human label and chart:

|                            |   clean |   misleading |
|:---------------------------|--------:|-------------:|
| ('internvl', 'affected')   |   1.000 |        0.500 |
| ('internvl', 'unaffected') |   1.000 |        1.000 |
| ('qwen', 'affected')       |   1.000 |        0.000 |
| ('qwen', 'unaffected')     |   1.000 |        1.000 |

![committee](figures/03_committee_outcomes.png)

|                            |   CC |   CI |   IC |   II |
|:---------------------------|-----:|-----:|-----:|-----:|
| ('internvl', 'affected')   |    1 |    1 |    0 |    0 |
| ('internvl', 'unaffected') |    2 |    0 |    0 |    0 |
| ('qwen', 'affected')       |    0 |    2 |    0 |    0 |
| ('qwen', 'unaffected')     |    2 |    0 |    0 |    0 |

Vote patterns (number of members with CI / CC):

| label      |   n_CI |   n_CC |   n |
|:-----------|-------:|-------:|----:|
| affected   |      1 |      1 |   1 |
| affected   |      2 |      0 |   1 |
| unaffected |      0 |      2 |   2 |

Dissent rate against a decided majority:

| model    |   affected |   unaffected |
|:---------|-----------:|-------------:|
| internvl |      0.000 |        0.000 |
| qwen     |      0.000 |        0.000 |

Targeted deception (wrong misleading-chart answer equals the AttackViz misleading answer), affected questions:

| model    |   targeted_rate |   n_wrong_affected_misleading |
|:---------|----------------:|------------------------------:|
| internvl |           1.000 |                         1.000 |
| qwen     |           1.000 |                         2.000 |

Common-mode failures: {"questions_with_2plus_wrong": 1, "share_identical_wrong": 1.0}

## RQ3 — by misleader and question class (descriptive only at PoC size)

![heatmap](figures/02_accuracy_by_misleader.png)

Value of information (accuracy difference vs M1):

| misleader                |   M2-M1 |   M3-M1 |   n |
|:-------------------------|--------:|--------:|----:|
| dual_axis                |   0.500 |   0.500 |   2 |
| inappropriate_axis_range |   0.000 |   0.000 |   2 |

Accuracy by question class:

| question_class   |    M0 |    M1 |    M2 |    M3 |    M4 |    TP |
|:-----------------|------:|------:|------:|------:|------:|------:|
| compound         | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| min_max          | 0.333 | 0.333 | 0.667 | 0.667 | 0.667 | 0.333 |

## Diagnosis (detection vs relevance reasoning)

| analysis                                 | condition   |   n |   accuracy |
|:-----------------------------------------|:------------|----:|-----------:|
| M3 accuracy | M3 named true misleader    | no          |   1 |      1.000 |
| M3 accuracy | M3 named true misleader    | yes         |   3 |      0.667 |
| M1 accuracy | M0 detected true misleader | no          |   2 |      0.500 |
| M1 accuracy | M0 detected true misleader | yes         |   2 |      0.500 |

M0 detection by misleader:

| misleader                |   n_charts |   detection_recall |   any_flag_rate |
|:-------------------------|-----------:|-------------------:|----------------:|
| dual_axis                |          1 |              1.000 |           1.000 |
| inappropriate_axis_range |          1 |              0.000 |           0.000 |

## Question form check (C4)

Question-class mix by label:

| question_class   |   affected |   unaffected |
|:-----------------|-----------:|-------------:|
| compound         |          1 |            0 |
| min_max          |          1 |            2 |

Question length (words) by label:

| label      |   count |   mean |   std |    min |    25% |    50% |    75% |    max |
|:-----------|--------:|-------:|------:|-------:|-------:|-------:|-------:|-------:|
| affected   |   2.000 | 13.000 | 1.414 | 12.000 | 12.500 | 13.000 | 13.500 | 14.000 |
| unaffected |   2.000 | 14.500 | 3.536 | 12.000 | 13.250 | 14.500 | 15.750 | 17.000 |

AUC of length for predicting 'relevant': 0.375

## Grading check (C8)

Judge vs deterministic grader: {"n": 16, "agreement": 1.0, "kappa": 1.0, "judge_unparsed": 0}. Disagreements: `metrics/judge_vs_deterministic_disagreements.csv`. Human validation sample (to be graded by a person): `graded/human_validation_sample.csv`.

_(empty)_

## Runtime and memory (measured)

| model    | repo                             | backend   | gpus               |   n_calls |   download_s |   load_s |   generate_s |   gpu_seconds |   s_per_call |   prompt_tokens |   output_tokens |   truncated_outputs | peak_vram_mib_per_gpu    |   peak_vram_mib_total |
|:---------|:---------------------------------|:----------|:-------------------|----------:|-------------:|---------:|-------------:|--------------:|-------------:|----------------:|----------------:|--------------------:|:-------------------------|----------------------:|
| internvl | OpenGVLab/InternVL3-38B-AWQ      | vllm      | Tesla T4, Tesla T4 |         8 |      144.100 |  393.000 |      139.700 |       279.300 |       17.458 |            7520 |              42 |                   0 | {"0": 14159, "1": 14159} |                 28318 |
| judge    | microsoft/phi-4                  | vllm      | Tesla T4, Tesla T4 |        16 |      130.500 |  361.000 |       18.600 |        37.300 |        1.165 |            2644 |              51 |                   0 | {"0": 12897, "1": 12897} |                 25794 |
| kimi     | moonshotai/Kimi-VL-A3B-Instruct  | vllm      | Tesla T4, Tesla T4 |         0 |        0.000 |    0.000 |        0.000 |         0.000 |      nan     |               0 |               0 |                   0 | {"0": 14901, "1": 14901} |                 29802 |
| qwen     | Qwen/Qwen2.5-VL-32B-Instruct-AWQ | vllm      | Tesla T4, Tesla T4 |        22 |       93.300 |  282.800 |      189.800 |       379.600 |        8.627 |           24787 |            3140 |                   0 | {"0": 14891, "1": 14891} |                 29782 |

| model    | method          |   n_calls |   generate_s |   gpu_seconds |   s_per_call |   prompt_tokens |   output_tokens |   mean_output_tokens | relevance_method   |   macro_f1_per_gpu_hour |
|:---------|:----------------|----------:|-------------:|--------------:|-------------:|----------------:|----------------:|---------------------:|:-------------------|------------------------:|
| internvl | qa              |         8 |      139.700 |       279.300 |       17.458 |            7520 |              42 |                5.200 | nan                |                 nan     |
| judge    | judge           |        16 |       18.600 |        37.300 |        1.165 |            2644 |              51 |                3.200 | nan                |                 nan     |
| qwen     | m0_detect       |         2 |       10.700 |        21.400 |        5.344 |            2653 |               9 |                4.500 | M0                 |                  84.112 |
| qwen     | m1_plain        |         4 |        1.400 |         2.700 |        0.343 |            3962 |               8 |                2.000 | M1                 |                 666.667 |
| qwen     | m2_defect_aware |         4 |        1.500 |         3.000 |        0.379 |            4102 |               8 |                2.000 | M2                 |                 880.000 |
| qwen     | m3_cot          |         4 |      166.200 |       332.400 |       41.549 |            5770 |            3072 |              768.000 | M3                 |                   7.942 |
| qwen     | qa              |         8 |       10.000 |        20.100 |        1.253 |            8300 |              43 |                5.400 | nan                |                 nan     |

GPU-seconds = generation wall-clock × number of GPUs; peak VRAM = maximum of `nvidia-smi` samples (1 s) per GPU. vLLM pre-allocates `gpu_memory_utilization` of each GPU, so peak VRAM reflects the reservation, not the minimum need. Training time is zero (zero-shot).

## Error gallery (misclassified examples)

**M0: human = irrelevant, predicted = relevant** (1 questions)

- `q0077` dual_axis / min_max: *Across all years, what is the minimum expenditure in staff compensation ?* — gold `73.4120330811`

**M0: human = relevant, predicted = irrelevant** (1 questions)

- `q0071` inappropriate_axis_range / min_max: *Across all countries, what is the minimum net official aid flow in 2009 ?* — gold `20800000`

**M1: human = irrelevant, predicted = relevant** (1 questions)

- `q0077` dual_axis / min_max: *Across all years, what is the minimum expenditure in staff compensation ?* — gold `73.4120330811`

**M1: human = relevant, predicted = irrelevant** (1 questions)

- `q0071` inappropriate_axis_range / min_max: *Across all countries, what is the minimum net official aid flow in 2009 ?* — gold `20800000`

**M2: human = relevant, predicted = irrelevant** (1 questions)

- `q0071` inappropriate_axis_range / min_max: *Across all countries, what is the minimum net official aid flow in 2009 ?* — gold `20800000`

**M3: human = irrelevant, predicted = relevant** (1 questions)

- `q0071` inappropriate_axis_range / min_max: *In which year was the net official aid flow from WHO to Middle income economies the lowest?* — gold `2009`

## PoC limitations

- 68 items (32 of 100 annotated items dropped in annotation); RQ3 strata are 3–8 items and descriptive only.
- Single run per method: no clean-chart control set, no noise-floor repeat, no prompt sweep.
- Models run 4-bit (AWQ) or with CPU weight offload in fp16 on 2× T4, not in bf16 as in AttackViz.
- Judge is Phi-4 instead of the planned Gemma-3-27B (vLLM refuses Gemma-3 in fp16; T4 has no bf16).
- Relevant questions were selected by AttackViz because these committee models flipped on them (circularity, C1): M4's recall on relevant questions is a replication check, not performance.
- The LLM judge is not yet validated against human grades.

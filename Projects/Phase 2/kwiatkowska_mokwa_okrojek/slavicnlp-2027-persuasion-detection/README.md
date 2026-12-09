# Persuasion techniques in Slavic languages (SlavicNLP 2027)

Sentence-level **detection** (ST1, binary) and **classification of 25 persuasion techniques** (ST2, multi-label) in Bulgarian, Polish and Russian, with English and Arabic as auxiliary training data. NLP course project, Phase 2.

## Setup

Python ≥ 3.13.

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Data (not included)

This repository contains source code, notebooks, configuration files, and documentation only. **No datasets, processed data splits, model checkpoints or experiment results are distributed or stored in the repository.**

The paths below describe the expected local directory structure; these directories are not part of the repository. Download the original datasets from their respective sources and prepare the processed files as described below.

```
data_raw/SEMEVAL-2021-task6/      training_set_task1.txt, dev_set_task1.txt, test_set_task1.txt
data_raw/ARAIEVAL-2023-task1B/    task1B_train.jsonl, task1B_dev.jsonl, task1B_test.jsonl
data/{AR,BG,EN,PL,RU}/{train,valid,test}.csv
```

| Language | Source | Into `data/` by |
|---|---|---|
| BG, PL, RU | SlavicNLP 2027 shared-task data: https://github.com/SlavicNLP/SlavicPersuasionTechniques (folder `data/`), linked from the task page https://slavicnlp.github.io/persuasion-classification.html | copied unchanged: `data/{BG,PL,RU}/{train,valid,test}.csv` (`train_sample.csv` is not used) |
| EN | SemEval-2021 Task 6, Task 1: https://propaganda.math.unipd.it/semeval2021task6/ | `notebooks/01_data_preparation.ipynb` |
| AR | ArAIEval 2023, Task 1B: https://github.com/araieval/wanlp2023_araieval/tree/main/task1 | `notebooks/01_data_preparation.ipynb` |

Expected rows (train / valid / test): BG 3300 / 825 / 493, PL 2809 / 703 / 460, RU 1250 / 313 / 498,
EN 687 / 63 / 200, AR 2427 / 259 / 503.


## Repository layout

```
notebooks/            01 data preparation, 02 EDA, 03–05 + 07–08 analysis (E1–E5, cost), 06 LOLO, 09 D2D,
                      10 main results; index and experiment registry in notebooks/README.md
scripts/              training and evaluation code, SLURM jobs (run_*.sh), debate.py (D2D)
```

The following directories are created locally during data preparation and experiments and are not tracked by Git:

- `data_raw/`, `data/` — downloaded and processed datasets.
- `results/`  — model evaluation outputs, D2D results.


## Reproduce one result (CPU, about 1 minute)

TF-IDF + logistic regression detector (ST1), trained on BG+PL+RU and evaluated on their test splits. It needs `data/`
(see Data above).

```bash
cd scripts
PYTHONPATH=.. python run_lr_baselines.py --features tfidf --tasks detection --seeds 42 --results_dir ../results_check
grep '"Joint Model (BG, PL, RU) -> (BG, PL, RU)",Test,Overall,Macro-F1' ../results_check/detection_tfidf/seed_42/evaluations.csv
```

On Windows PowerShell, set the path first with `$env:PYTHONPATH=".."` and leave out the `PYTHONPATH=..` prefix.

Expected: **Macro-F1 = 0.7111**. The model is deterministic, so you should get exactly this value.


## Main experiment (GPU)

Fine-tuned XLM-R V2 with Asymmetric Loss for ST2, 3 seeds (about 30 min per seed on one RTX PRO 6000):

```bash
cd scripts
PYTHONPATH=.. python run_class_ASL.py --seeds 42 43 44
```

On the SLURM cluster, `sbatch run_class_ASL.sh` runs the same job. All jobs, settings and expected outputs are listed in [`notebooks/README.md`](notebooks/README.md) and [`RUNBOOK.md`](RUNBOOK.md). The analysis notebooks in [`notebooks/`](notebooks/README.md) (03–05, 07, 08, 10) produce every number in the report from `results/`. The headline numbers are in `10_main_results`.


## LOLO: unseen languages (E6)

Fine-tuned `xlm-roberta-base` for **ST2** (25 persuasion techniques) evaluated on a held-out Slavic language (`BG`, `PL`, `RU`) excluded from training and validation across 4 setups (`Core`, `Core + EN`, `Core + AR`, `Core + EN + AR` — 12 runs, seed `42`, 5 epochs, `lr=1e-5`, `batch_size=16`, `max_length=160`, smoothed/capped positive class weights and label masking for missing EN/AR techniques; single threshold tuned on source Slavic validation by Macro-F1).

Run in Kaggle (with GPU and dataset/scripts mounted) via [`notebooks/06-lolo-xlm-r.ipynb`](notebooks/06-lolo-xlm-r.ipynb). Outputs are written locally to `/kaggle/working/results/lolo_xlm_finetune/` (`ST2_LOLO_final_summary.csv`, per-model folders with `validation_results.csv`, `test_results.csv`, and `metadata.json`).



## Agent system (Debate-to-Detect)

An exploratory Debate-to-Detect implementation for ST1 binary detection is available in `scripts/debate.py`, with the evaluation notebook in `notebooks/09-1-d2d-lite.ipynb`.

### Run

1. Prepare the BG, PL and RU test data (see [Data](#data-and-experiment-outputs-not-included)).
2. Open the notebook in Kaggle or Jupyter.
3. Set `REPO_ROOT`, `DATA_ROOT` and `OUTPUT_ROOT` to your local paths.
4. Select the model in the configuration cell and run the notebook.

Requires a CUDA-enabled GPU and the notebook dependencies. Model weights are downloaded from Hugging Face.

All predictions, metrics and inference caches are generated locally under `OUTPUT_ROOT`. **No data or experiment results are included in this repository.**
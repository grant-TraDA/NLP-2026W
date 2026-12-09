# DD-NLP: Disinformation Detection

This repository contains the reproducible Phase 2 proof of concept (PoC), cross-dataset exploratory data analysis (EDA), and multi-class baseline suite for the **Disinformation Detection** project (aligned with the Slavic NLP 2027 shared task across English, Polish, and surprise Slavic languages).

All experiments follow the protocol from the Phase 2 report ([`docs/phase_2_report.pdf`](docs/phase_2_report.pdf)):
- **Positive class:** `Disinformation` (`1`), **Negative class:** `Credible information` (`0`);
- **Primary metric:** positive-class $F_1$ (always reported alongside macro $F_1$, weighted $F_1$, positive precision, positive recall, accuracy, ROC AUC, and confusion matrices);
- **Strict feature isolation:** only raw article text enters the classifiers—no URL, publisher, publication date, topic, intent category, or fact-check explanation is used as a feature.

## Requirements & Data Setup

- [uv](https://docs.astral.sh/uv/) 0.13 or newer
- Python 3.12 (`uv` installs it automatically if needed)
- Benchmark CSV files placed locally under gitignored `data/` (dataset redistribution rights—especially CC BY-NC-ND 4.0—are separate from our MIT code licence, so raw corpora are not committed to this repository). Obtain the official CSV splits from the upstream repositories below (if full article texts are not distributed publicly in an upstream repository due to copyright, obtain them from the dataset authors or course materials):
  - **MALINT (required)** — [`ArkadiusDS/MALINT`](https://github.com/ArkadiusDS/MALINT) (data: CC BY 4.0; code: MIT). Copy `train.csv`, `valid.csv`, and `test.csv` (located under `<repo>/data/MALINT/` in the upstream repo) into:
    ```text
    data/MALINT/MALINT/
    |-- train.csv
    |-- valid.csv
    `-- test.csv
    ```
  - **MultiDis (optional, for EN→EN cross-dataset EDA & transfer)** — [`ArkadiusDS/PCoT`](https://github.com/ArkadiusDS/PCoT) (data: CC BY-NC-ND 4.0; code: MIT). Copy `test.csv` and `full_dataset.csv` (located under `<repo>/data/MultiDis/` in the upstream repo) into:
    ```text
    data/MultiDis/
    |-- test.csv
    `-- full_dataset.csv
    ```
  - **MIPD (optional, for zero-shot EN→PL EDA & transfer)** — [`ArkadiusDS/MIPD`](https://github.com/ArkadiusDS/MIPD) (data: CC BY-NC-ND 4.0). Copy `train.csv`, `validation.csv`, and `test.csv` (located under `<repo>/data/disinformation/` in the upstream repo) into:
    ```text
    data/MIPD/disinformation/
    |-- train.csv
    |-- validation.csv
    `-- test.csv
    ```

> **Path & silent-skip warning:** Because upstream repositories nest CSVs inside a `<repo>/data/` subfolder, cloning directly into `data/MALINT` puts files at `data/MALINT/data/MALINT/` and will raise `FileNotFoundError`. Likewise, if `data/MultiDis/` (including `full_dataset.csv`) or `data/MIPD/disinformation/` is missing or misplaced, `src.run_eda` and `src.run_baselines` **silently skip** those optional corpora and overwrite `outputs/` with MALINT-only results. Instead of copying files, you may pass custom directories directly via CLI flags:
> - `src.run_poc`: `--data-dir <path/to/MALINT>`
> - `src.run_eda` and `src.run_baselines`: `--malint-dir <path> --multidis-dir <path> --mipd-dir <path>`

## Quick Start: Reproduce the Classical PoC (CPU, <10s)

From the repository root, a stranger can reproduce the frozen MALINT `TF-IDF + Logistic Regression` result (`0.8651` positive-class $F_1$ on the 500-item test set) in one command on CPU without installing PyTorch/CUDA (the `--no-project` flag is required so `uv` does not sync the full `pyproject.toml`/`uv.lock` environment):

```bash
uv run --no-project --python 3.12 --with-requirements requirements.txt python -m src.run_poc
```

This validates split disjointness (`0` exact ID or normalised-text overlaps), fits TF-IDF (50,000 unigrams/bigrams) and balanced Logistic Regression (`seed=42`) strictly on `train.csv` (`770` articles), evaluates `valid.csv` (`330`) and `test.csv` (`500`) at a fixed `0.5` threshold, measures wall-clock latency and peak process memory (`PeakRssMonitor`), and writes:

```text
outputs/poc_malint/
|-- config.json
|-- confusion_matrix_test.csv
|-- confusion_matrix_validation.csv
|-- metrics.json
|-- model.joblib
|-- predictions_test.csv
`-- predictions_validation.csv
```

Prediction CSVs record only article IDs, gold labels, predicted labels, and probabilities (never article text).

## Full Phase 2 Suite: EDA, Notebook, and Multi-Class Baselines (`XLM-R` + Classical)

Synchronise the locked Python 3.12 project environment (including `matplotlib`, `nbformat`, `torch`, and `transformers`):

```bash
uv sync --locked
```

1. **Run three-dataset EDA (`MALINT`, `MultiDis`, `MIPD`) and regenerate plots + Jupyter notebook:**
   ```bash
   uv run --locked python -m src.run_eda
   uv run --locked python -m src.build_eda_notebook
   ```
   Generates `outputs/eda/eda_summary.json`, `outputs/eda/cross_dataset_comparison.csv`, `diagrams/eda_overview.{pdf,png}`, and [`notebooks/eda_phase2.ipynb`](notebooks/eda_phase2.ipynb).

2. **Run 3-seed Classical (`Majority`, `Stratified Random`, `TF-IDF + LR`) and Fine-Tuned Multilingual Encoder (`FacebookAI/xlm-roberta-base`) baselines across `MALINT`, raw & leakage-free `MultiDis`, and zero-shot Polish `MIPD`:**
   ```bash
   uv run --locked python -m src.run_baselines --epochs 4
   ```
   Writes 3-seed aggregated means, standard deviations, the seed-42 paired bootstrap 95% confidence interval (`2,000` resamples on MALINT test), confusion matrices, and measured CPU RSS / GPU VRAM timings to `outputs/baselines/metrics_summary.json`.

   > **Hardware, download, and platform notes for `src.run_baselines`:**
   > - Runs both the classical and 3-seed `xlm-roberta-base` suites together (there is no `--skip-xlmr` flag).
   > - Downloads `FacebookAI/xlm-roberta-base` (~1.1 GB) from Hugging Face Hub on first run; pass `--encoder-model <local_path>` to use a local checkpoint offline.
   > - **Recommended hardware:** Linux with an NVIDIA CUDA GPU ($\ge 8$ GB VRAM; measured 6,113 MB peak VRAM and ~6.5 min total for 3 seeds on an RTX 3060). Without CUDA, the script falls back automatically to full-precision CPU/FP32 without errors, which takes several hours.
   > - **Windows / macOS note:** `uv.lock` resolves PyTorch CUDA wheels on Linux (`sys_platform == 'linux'`) and standard CPU-only PyTorch wheels on Windows and macOS; running `src.run_baselines` via `uv sync --locked` on Windows/macOS will therefore use CPU/FP32 unless a CUDA-enabled PyTorch wheel is installed separately.

3. **Run automated unit tests:**
   ```bash
   uv run --locked python -m unittest discover -s tests -v
   ```

## Repository Structure

```text
.
|-- diagrams/               # Pipeline and EDA publication figures (.mmd, .svg, .png, .pdf)
|-- docs/                   # Phase 1 & Phase 2 LaTeX report (`phase_2_report.tex`) and plans
|-- notebooks/              # Validated Phase 2 EDA Jupyter notebook (`eda_phase2.ipynb`)
|-- outputs/
|   |-- poc_malint/         # Frozen single-command PoC metrics and confusion matrices
|   |-- eda/                # Cross-dataset EDA summary JSON, comparison CSV, and plots
|   `-- baselines/          # 3-seed Classical + XLM-RoBERTa metrics and transfer results
|-- src/
|   |-- run_poc.py          # Standalone classical TF-IDF + Logistic Regression PoC
|   |-- run_eda.py          # Multi-dataset EDA, duplicate/leakage, and lexical shortcut audit
|   |-- build_eda_notebook.py # Reproducible generator for `notebooks/eda_phase2.ipynb`
|   `-- run_baselines.py    # 3-seed Classical and XLM-RoBERTa training & transfer evaluation
`-- tests/                  # Unit tests for split validation, metrics, EDA, and windowing
```

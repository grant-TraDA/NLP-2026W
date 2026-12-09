# Polish vs. English: measuring the LLM performance gap on matched NLP tasks

NLP course project, Warsaw University of Technology.
Team: Piotr Czarnecki, Emil Łasocha, Patryk Sukiennik, Michał Szewczak. Supervisor: Michał Gromadzki.

We translate 500-item samples of three English benchmarks (BoolQ, MMLU, GSM8K) into Polish with
MADLAD-400-7B and compare how well small open LLMs answer the same items in English and in Polish.

This README explains exactly how to reproduce every result in the repository: what runs on your own
computer, what runs on Kaggle, what to set up on Hugging Face, what each notebook needs as input,
and what it writes as output.

---

## 1. Overview: what runs where

| # | Notebook (in `src/pl_en_gap/`) | Where | Needs | Produces | Time |
|---|---|---|---|---|---|
| A | `translate_set_boolq.ipynb` | Kaggle, GPU | HF token | `boolq_pl_mt.jsonl` + logs | ~90 min |
| B | `translate_set_mmlu.ipynb` | Kaggle, GPU | HF token | `mmlu_pl_mt.jsonl` + logs | ~50 min |
| C | `translate_set_g8msk.ipynb` | Kaggle, GPU | HF token | `g8msk_translated.json` | longer than A (whole test split) |
| 1 | `eda_boolq.ipynb` | your computer, CPU | the committed translations | `boolq_pl_final.jsonl`, `results/eda/boolq/` | ~2 min |
| 2 | `eda_mmlu.ipynb` | your computer, CPU | the committed translations | `mmlu_pl_final.jsonl`, `results/eda/mmlu/` | ~1 min |
| 3 | `eda_g8msk.ipynb` | your computer, CPU | the committed translations | `gsm8k_pl_final.jsonl`, `results/eda/g8msk/` | ~1 min |
| 4 | `tfidf_boolq.ipynb` | your computer, CPU | `boolq_pl_final.jsonl` | `results/baselines.json` and more | ~1 min |
| 5 | `boolq-Bielik_Qwen3_eval.ipynb` | Kaggle, GPU | `boolq_pl_final.jsonl`, HF token, Bielik access | `results/metrics/boolq_Bielik_Qwen3/` | ~5 min + model download |

**To reproduce the results, run steps 1 → 5 in this order.** Steps A–C (machine translation) are
**not needed** and are explained in Section 7. The translations they produced are committed in
`data/translations/` and are the reference data of the project (see Section 7 for why).

---

## 2. Repository layout

```
pl-en-gap/
├── pyproject.toml, uv.lock, .python-version   Python 3.12 environment (managed with uv)
├── data/translations/
│   ├── boolq_pl_mt.jsonl        machine translation of BoolQ (committed, from A)
│   ├── mmlu_pl_mt.jsonl         machine translation of MMLU (committed, from B)
│   ├── g8msk_translated.json    machine translation of GSM8K, 500 items (committed, from C)
│   ├── boolq_pl_final.jsonl     final BoolQ data      = machine translation + fixes (from step 1)
│   ├── mmlu_pl_final.jsonl      final MMLU data       = machine translation + fixes (from step 2)
│   └── gsm8k_pl_final.jsonl     final GSM8K data      = machine translation + fixes (from step 3)
├── logs/
│   ├── kaggle-t4-boolq.json, kaggle-t4-mmlu.json             machine, packages, model and dataset revisions of A and B
│   ├── translation_log_boolq.csv, translation_log_mmlu.csv   time and truncations per chunk of A and B
│   └── boolq_manual_fixes.csv, mmlu_manual_fixes.csv, gsm8k_manual_fixes.csv
│                                 every manual correction: id, field, reason, old text, new text
├── results/
│   ├── eda/boolq/, eda/mmlu/, eda/g8msk/   EDA plots, tables and summary.json (steps 1–3)
│   ├── eda/leakage_boolq.json              BoolQ train vs. our sample (step 4)
│   ├── baselines.json                      TF-IDF baseline results (step 4)
│   ├── baselines/tfidf_boolq_predictions.csv
│   ├── runtime.csv                         CPU time and memory of the baseline (step 4)
│   └── metrics/boolq_Bielik_Qwen3/         LLM results on BoolQ (step 5)
└── src/pl_en_gap/                          all notebooks
```

---

## 3. One-time setup

### 3.1 Your computer (steps 1–4)

Works on Windows, macOS, Linux and WSL. No GPU is needed.

1. Install **git** and **uv** (https://docs.astral.sh/uv/getting-started/installation/).
2. Clone the repository and create the environment:
   ```bash
   git clone https://github.com/M-SZEWCZAK/-Polish-vs.-English-measuring-the-LLM-performance-gap-on-matched-NLP-tasks.git
   cd ./-Polish-vs.-English-measuring-the-LLM-performance-gap-on-matched-NLP-tasks/pl-en-gap
   uv sync
   ```
   `uv sync` installs Python 3.12 and the exact package versions from `uv.lock` into `pl-en-gap/.venv`,
   including `ipykernel` for running notebooks.
3. Open the notebooks in one of two ways:
   - **VS Code** (what we use): install the *Python* and *Jupyter* extensions (on WSL: install them
     "in WSL"), open the `pl-en-gap` folder, open a notebook, click **Select Kernel → Python
     Environments → .venv**.
   - **JupyterLab in the browser**: `uv run --with jupyter jupyter lab` from the `pl-en-gap` folder.
4. The notebooks find the project folder by themselves (the folder with `pyproject.toml`), so
   all paths work no matter where the repository is cloned.
5. Internet access is needed: steps 1–4 download public datasets from Hugging Face
   (`google/boolq`, `facebook/belebele`). No Hugging Face login is needed for this; the warning
   *"You are sending unauthenticated requests to the HF Hub"* can be ignored.

### 3.2 Hugging Face (steps 5 and A–C)

1. Create an account at https://huggingface.co.
2. Create a token: **Settings → Access Tokens → Create new token → type: Read**. Copy it
   (it starts with `hf_`).
3. **Bielik is a gated model.** Open https://huggingface.co/speakleash/Bielik-1.5B-v3.0-Instruct
   while logged in and accept the conditions ("Agree and access repository"). Access is given to
   the account, so the token from point 2 must belong to the same account. Without this, step 5
   fails with `GatedRepoError ... 403`.
   Qwen3 (`Qwen/Qwen3-1.7B`), MADLAD (`google/madlad400-7b-mt`) and the datasets need no approval.

### 3.3 Kaggle (steps 5 and A–C)

1. Create an account at https://www.kaggle.com and **verify your phone number**
   (Settings → Phone verification). Without it, GPU and internet are not available in notebooks.
2. Import a notebook: **Create → New Notebook → File → Import Notebook**, and upload the `.ipynb`
   file from `src/pl_en_gap/`.
3. In the right-hand panel of the notebook (**Settings**):
   - **Accelerator → GPU T4 x2**
   - **Internet → On**
4. Add the Hugging Face token as a secret: **Add-ons → Secrets → Add Secret**,
   label `HF_TOKEN`, value = your token. Then make sure the switch next to it is **on** for this notebook.
   The notebooks read it with `UserSecretsClient().get_secret("HF_TOKEN")`.
5. To give a notebook an input file: **Add Input** (right panel) **→ Upload → New Dataset**,
   drag the file in, give the dataset any name, click **Create**. The file then appears under
   `/kaggle/input/<dataset-name>/`. The notebooks search `/kaggle/input/` for the file name, so the
   dataset name does not matter.
6. To run: **Run All** in the interactive session and keep the browser tab open, **or**
   **Save Version → Save & Run All (Commit)**, which runs in the background (it may first wait
   in a queue). Kaggle sessions stop after a long time without activity, so for the long
   translation notebooks (A–C) use *Save & Run All*.
7. To get the results: files are written to `/kaggle/working/`. Download them from the right
   panel (**Output** in the interactive session), or, after *Save & Run All*, from the notebook
   page → **Output** tab.

---

## 4. Reproducing the results, step by step

Run everything in this order. "Run All" means: restart the kernel and run all cells from top to
bottom (VS Code: **Restart** then **Run All**).

### Step 1: BoolQ EDA and final BoolQ data (your computer)

- **Run:** `src/pl_en_gap/eda_boolq.ipynb`, Run All.
- **Reads:** `data/translations/boolq_pl_mt.jsonl`, `logs/boolq_manual_fixes.csv`;
  downloads `google/boolq` (train, for the leakage check) and `facebook/belebele` (comparison).
- **Writes:**
  - `data/translations/boolq_pl_final.jsonl`: the BoolQ data used by all later steps
  - `results/eda/boolq/`: `labels.png`, `lengths.png`, `leakage.png`,
    `comparison_belebele.png`, `lengths.csv`, `length_ratio_outliers.csv`,
    `near_duplicates_within_sample.csv`, `leakage_vs_train.csv`, `comparison_belebele.csv`,
    `summary.json`
- **Check:** the last code cell prints `6 manual fixes applied -> boolq_pl_final.jsonl`.

### Step 2: MMLU EDA and final MMLU data (your computer)

- **Run:** `src/pl_en_gap/eda_mmlu.ipynb`, Run All.
- **Reads:** `data/translations/mmlu_pl_mt.jsonl`, `logs/mmlu_manual_fixes.csv`;
  downloads `facebook/belebele`.
- **Writes:** `data/translations/mmlu_pl_final.jsonl` and `results/eda/mmlu/`
  (`labels.png`, `lengths.png`, `comparison_belebele.png`, `lengths.csv`,
  `length_ratio_outliers.csv`, `near_duplicates_within_sample.csv`, `comparison_belebele.csv`,
  `summary.json`).
- **Check:** the last code cell prints
  `46 items with label options fixed, 5 manual fixes applied -> mmlu_pl_final.jsonl`.

### Step 3: GSM8K EDA and final GSM8K data (your computer)

- **Run:** `src/pl_en_gap/eda_g8msk.ipynb`, Run All.
- **Reads:** `data/translations/g8msk_translated.json`, `logs/gsm8k_manual_fixes.csv`;
  downloads `facebook/belebele`.
- **Writes:** `data/translations/gsm8k_pl_final.jsonl` and `results/eda/g8msk/`
  (`labels.png`, `lengths.png`, `comparison_belebele.png`, `lengths.csv`,
  `length_ratio_outliers.csv`, `numbers_check.csv`, `text_after_question_mark.csv`,
  `near_duplicates_within_sample.csv`, `comparison_belebele.csv`, `summary.json`).
- **Check:** the last code cell prints
  `14 questions cut after the last '?', 19 manual fixes applied -> gsm8k_pl_final.jsonl`.

### Step 4: TF-IDF baseline on BoolQ (your computer)

- **Before running:** in the Settings cell, set `MACHINE = "<your name>"`. This label is written to
  `results/runtime.csv`; a rerun replaces the earlier row with the same machine label.
- **Run:** `src/pl_en_gap/tfidf_boolq.ipynb`, Run All.
- **Reads:** `data/translations/boolq_pl_final.jsonl` (from step 1); downloads `google/boolq` train
  at the pinned revision `35b264d03638db9f4ce671b711558bf7ff0f80d5`.
- **Writes:**
  - `results/baselines.json`: accuracy EN/PL with 95% CIs, gap, McNemar p, yes-rates,
    vocabulary coverage, results without shared passages
  - `results/baselines/tfidf_boolq_predictions.csv`: per-item predictions
  - `results/eda/leakage_boolq.json`: BoolQ train vs. our 500 items
  - `results/runtime.csv`: training time and peak RAM
- **Check:** the "Summary" cell prints the numbers in Section 5.

### Step 5: LLM evaluation on BoolQ (Kaggle)

1. On Kaggle, import `src/pl_en_gap/boolq-Bielik_Qwen3_eval.ipynb` and set it up as in
   Section 3.3: **GPU T4 x2**, **Internet On**, secret **`HF_TOKEN`** switched on. You also need
   **Bielik access** (Section 3.2, point 3).
2. **Add Input → Upload → New Dataset** with the file
   `data/translations/boolq_pl_final.jsonl` from your computer (created in step 1).
3. **Run All** (or *Save Version → Save & Run All*). The notebook:
   - checks the data (prints `500 0.62`)
   - runs a quick test on 8 items per model and language
   - evaluates Qwen3-1.7B and Bielik-1.5B-v3.0-Instruct on all 500 items in English and Polish:
     zero-shot, greedy decoding, fp16, batch 8, at most 10 new tokens
   - computes accuracy, gap, 95% bootstrap CIs (10,000 resamples, seed 42) and McNemar's test
4. **Download** these 5 files from `/kaggle/working/` (Output panel) and put them in
   `results/metrics/boolq_Bielik_Qwen3/` in the repository, replacing the old ones:

   | Kaggle output | Content |
   |---|---|
   | `predictions.csv` | one row per model × language × item: raw output, parsed answer, correct or not |
   | `accuracy.csv` | accuracy, share of valid answers, share of "true" answers |
   | `accuracy_gap.csv` | accuracy EN, PL and the gap |
   | `accuracy_stats.csv` | accuracies and gap with 95% CIs, McNemar p |
   | `runtime_llm.csv` | seconds and peak GPU memory per model and language |

---

## 5. Expected results

After steps 1–5 you should get exactly these numbers (runtime and memory can differ, see Section 6).

**BoolQ sample (step 1):** 500 items, 310 true / 190 false, so the majority level is 0.62.

**TF-IDF + logistic regression (step 4)**, trained on BoolQ train (English), tested on our 500 items:

| | Accuracy | 95% CI |
|---|---|---|
| English | 0.696 | [0.656, 0.736] |
| Polish | 0.576 | [0.532, 0.620] |
| Gap EN − PL | +0.120 | [0.076, 0.164], McNemar p = 1.84e-07 |

Other values:
- vocabulary coverage: EN 93.5%, PL 18.2%
- leakage: 0 exact question matches, 140 shared passages, 143 near duplicates
- items whose passage is not in BoolQ train (n = 360): EN 0.653, PL 0.569

**LLMs on BoolQ (step 5)**, `accuracy_stats.csv`:

| Model | Acc EN [95% CI] | Acc PL [95% CI] | Gap EN − PL [95% CI] | McNemar p |
|---|---|---|---|---|
| Qwen3-1.7B | 0.718 [0.678, 0.758] | 0.656 [0.614, 0.698] | +0.062 [0.006, 0.118] | 0.0389 |
| Bielik-1.5B-v3.0-Instruct | 0.692 [0.652, 0.732] | 0.754 [0.716, 0.792] | −0.062 [−0.112, −0.014] | 0.0167 |

Share of "true" answers (`accuracy.csv`): Qwen EN 0.818, PL 0.436; Bielik EN 0.372, PL 0.648.
Bielik gave one answer that is neither true nor false (Polish, `boolq-02199`), so its PL valid share is 0.998.

---

## 6. What can differ when you rerun

- **Runtime and memory** (`runtime.csv`, `runtime_llm.csv`) depend on the machine and on the load
  of the shared Kaggle GPUs. In our two runs of step 5, the times differed by up to ~15%
  (e.g. Qwen PL 44.8 s and 50.3 s); peak GPU memory was the same.
- **LLM answers (step 5)** are deterministic on the same GPU type (greedy decoding): our two runs
  on a Tesla T4 gave identical predictions on every unchanged item. On a different GPU type,
  fp16 rounding can flip a few answers.
- **Steps 1–4** are fully deterministic and give exactly the numbers above.

---

## 7. Machine translation (optional: steps A–C)

The Polish data was produced once on Kaggle and **committed**. We do not regenerate it, because
4-bit inference on a GPU is not fully deterministic: a new run can give slightly different Polish
sentences, and then the model results would change too. To check the results, start from the committed
files (Section 4). Steps A–C document how they were made.

**If you do rerun a translation notebook**, the new text will differ in places from the committed
file. The manual corrections in `logs/*_manual_fixes.csv` are tied to the exact committed text, so
the EDA notebooks stop with
`AssertionError: <id> <field>: text differs from 'old' in the fixes file`. This is intended: the
manual corrections must be checked again for a new translation.

All three use MADLAD-400-7B (`google/madlad400-7b-mt`) loaded in 4-bit NF4 with float16 compute
(bitsandbytes), greedy decoding, batch size 4, target prefix `<2pl>`. Peak GPU memory is
~13–14 GB, so they need a T4 (16 GB). Setup on Kaggle: Section 3.3 (GPU T4 x2, Internet On,
`HF_TOKEN`). They need no input files: the datasets are downloaded from Hugging Face. The first run
downloads ~30 GB of model weights.

All three save their progress every chunk. If a session stops, run the notebook again: items that are
already in the output file are skipped.

### A. `translate_set_boolq.ipynb`

- Sample: `google/boolq`, validation split, 500 items, `random.Random(42)`, ids `boolq-<row>`
  (row number in the validation split).
- Unit: sentence; max 256 input / 128 output tokens.
- Outputs in `/kaggle/working/` → where they are committed:

  | Kaggle output | Committed as |
  |---|---|
  | `boolq_pl_mt.jsonl` | `data/translations/boolq_pl_mt.jsonl` |
  | `translation_log.csv` | `logs/translation_log_boolq.csv` |
  | `kaggle-t4.json` | `logs/kaggle-t4-boolq.json` |

- Our run: 87.8 min, 10.5 s per item, 17 of 2,470 segments truncated.

### B. `translate_set_mmlu.ipynb`

- Sample: `cais/mmlu`, config `all`, test split, 500 items, `random.Random(42)`.
- Long texts are cut into sentence-based units of at most 100 tokens; the output limit is
  2 × input + 16 tokens (max 384), and unfinished outputs are retried. Options without a
  two-letter word (numbers, formulas) are copied unchanged.
- Outputs in `/kaggle/working/` → where they are committed:

  | Kaggle output | Committed as |
  |---|---|
  | `mmlu_pl_mt_v2.jsonl` | `data/translations/mmlu_pl_mt.jsonl` |
  | `translation_log_v2.csv` | `logs/translation_log_mmlu.csv` |
  | `kaggle-t4.json` | `logs/kaggle-t4-mmlu.json` |

- Our run: ~47 min, 0 truncated outputs.

### C. `translate_set_g8msk.ipynb`

- Translates the **whole** `openai/gsm8k` (config `main`) test split, 1,319 items, into
  `/kaggle/working/gsm8k_test_pl.jsonl`.
- Unit: the question sentence by sentence and the solution line by line. `<<...>>` calculator
  tags are masked, and the final answer after `####` is copied unchanged. Max 256 input / 128
  output tokens.
- Our 500-item sample was drawn from this file with seed 2137 and committed as
  `data/translations/g8msk_translated.json`. The ids `gsm8k_0 … gsm8k_499` are the line numbers in
  that file. No settings log was saved for this run.

---

## 8. How the final data is made (steps 1–3)

The final files are always rebuilt by code from the committed machine translation plus logged
corrections. Nobody edits a data file by hand.

| Dataset | Automatic corrections (in code) | Manual corrections (`logs/*_manual_fixes.csv`) |
|---|---|---|
| BoolQ | none | 6 rows: questions replaced by a title or a statement, dropped series titles, added text, a word repeated in a loop |
| MMLU | 46 items whose options are only True/False or Wrong/Not wrong get a fixed Polish mapping | 5 rows: mmlu-02286 (a mistranslated number and wrong noun in the options) |
| GSM8K | 14 questions: text added after the final "?" is removed | 19 rows: converted units (miles → km, pounds → kg), invented sentences, changed meaning |

Each manual correction row holds the item id, the field, the reason, the old text and the new text.
The code checks that the old text is still there before replacing it. All later steps read only the
`*_pl_final.jsonl` files.

# Code of the Phase 2 submission

## Reproduce one result on a CPU in about 5 minutes
This recomputes **Table 6** of the Phase 2 report (relevance results on the misleading charts, AttackViz test split,
PoC: 68 items, 136 questions) from the raw model outputs stored in the repository: it regrades the committee answers,
refits the baselines, recomputes every metric and bootstrap interval (seed 0) and checks the result against the
committed file. No GPU, no account and no download beyond the Python packages.

Tested on: Apple M1 (8 cores), 8 GB RAM, macOS, Python 3.11.7. The script takes 7--20 s (the first run in a new environment is the slowest) and at
most about 0.3 GB of RAM; installing the packages took 23 s from a warm pip cache and takes a few minutes without one;
about 1 GB of disk.
```bash
git clone https://github.com/kaminskaz/NLP_project.git
cd NLP_project
git checkout phase2-submission                       # annotated tag of the Phase 2 submission
python3.11 -m venv .venv && source .venv/bin/activate # Windows: .venv\Scripts\activate
pip install -r code/poc_pipeline/requirements-cpu.txt # pinned versions
cd code/poc_pipeline
python reproduce_table6.py
```
Expected output (the last line must say `yes`, exit code 0; the time in brackets varies):
```
Table 6: relevance on the misleading charts, AttackViz test split, PoC (68 items, 136 questions)
method                  macro-F1 [95% CI]       acc.    MCC   pair
M0 detection-only       0.50 [0.49, 0.50]       0.50   0.00   0.00
M1 plain                0.41 [0.35, 0.47]       0.49  -0.02   0.07
M2 defect-aware         0.58 [0.51, 0.65]       0.58   0.16   0.26
M3 structured CoT       0.64 [0.57, 0.72]       0.65   0.33   0.37
M4 committee            0.76 [0.69, 0.82]       0.69   0.54   0.44
M2-T (no image)         0.45 [0.38, 0.52]       0.53   0.09   0.13
B1 always relevant      0.33 [0.33, 0.33]       0.50   0.00   0.00
TP type prior           0.50 [0.42, 0.58]       0.51   0.03   0.21
B2 metadata LR          0.56 [0.48, 0.63]       0.56   0.12   0.26
Q-rule                  0.78 [0.71, 0.85]       0.79   0.59   0.60
Q-text LR               0.76 [0.68, 0.82]       0.76   0.52   0.56
Q-text LR, normalised   0.74 [0.67, 0.81]       0.74   0.49   0.53
identical to results/poc/full_regrade/metrics/rq1_summary.csv: yes  (6.9 s)
```
The script works on a temporary copy, so the repository is not modified. To recompute *every* table and number of the
report, see [A. Results reproduction](#a-results-reproduction-cpu-about-1-minute-after-installation) below.

## Data
| what | where | licence |
|---|---|---|
| AttackViz, Hugging Face dataset `INSAIT-Institute/AttackViz`, revision `b0bd9db9e385c9366233b5a68a70ec1921d86a77` (test split for the PoC; validation for the reserve) | downloaded by `code/attackviz_hf/run_hf.py` and `code/poc_pipeline/phase2_extra/audit_original_charts.py`; not needed for the CPU reproduction | dataset GPLv3, code Apache 2.0 |
| selected items, original and misleading chart images, selection and manifest files | `data/hf_out_labeled/subset/` (committed) | GPLv3 (derived from AttackViz / PlotQA) |
| frozen PoC item file: 68 items, 136 questions with human relevance labels and gold answers (read-only) | `data/poc_qa/poc_qa.csv` (committed) | GPLv3, with attribution to AttackViz and PlotQA |
| annotators' exports and the original-chart audit sheet | `data/annotation_results/`, `annotation/original_chart_audit_review.csv` (committed) | GPLv3 |
| raw model outputs, prompts, requests, timing and memory logs, metrics | `results/poc/full/` (read-only), `results/poc/full_regrade/`, `results/phase2_extra/` (committed) | GPLv3 |
| EDA outputs | `data/eda_phase2/`, copy in `documentation/REPORT/eda/` (committed) | GPLv3 |

The charts are rendered from PlotQA data tables of public aggregate statistics and contain no personal data.

## Run the experiments on Kaggle (2× Tesla T4)
The GPU runs use a Kaggle notebook with 2× NVIDIA Tesla T4 (15 GB each; no bfloat16, no FlashAttention), 4 virtual
CPUs and 31 GB RAM (as logged), vLLM 0.34.0. Commands, requirements and troubleshooting are in
[B. Experimental reproduction](#b-experimental-reproduction-kaggle-2-tesla-t4) below; in short:
```bash
pip install kaggle==2.2.5 huggingface_hub==2.5.0 pyarrow==26.0.1   # plus a Kaggle API token in ~/.kaggle/
cd code/poc_pipeline
./run_poc.sh rerun            # PoC: M0-M3, committee QA on both charts, judge
./run_phase2_extra.sh         # controls on original charts, M2-T, M2-wrong, repeated committee QA
```
Measured times (Table 8 of the report): PoC session 6.7 h wall time (34 min to download and load the four models,
6.0 h of generation, 11.9 GPU-hours); second session 5.2 h (9.4 GPU-hours).

| model | role | load (s) | generation (h) | Hugging Face repository @ commit |
|---|---|---|---|---|
| Qwen2.5-VL-32B-Instruct (AWQ) | M0-M3, committee | 376 | 1.37 | `Qwen/Qwen2.5-VL-32B-Instruct-AWQ` @ `66c370b74a18e7b1e871c97918f032ed3578dfef` |
| InternVL3-38B (AWQ) | committee | 574 | 1.79 | `OpenGVLab/InternVL3-38B-AWQ` @ `beec2dad850e9d9eaf7b15c1aae3847afc29afcc` |
| Kimi-VL-A3B-Instruct (float16, partly CPU-offloaded) | committee | 608 | 2.44 | `moonshotai/Kimi-VL-A3B-Instruct` @ `398eede0903cd983a2bfa0cc634e9ac1d843f375` |
| Phi-4 (float16) | text-only judge (sensitivity check) | 492 | 0.35 | `microsoft/phi-4` @ `2db69c1c3e91a05d2c64a3185acfbaf36f744e25` |

Times are from the PoC session (`results/poc/full_regrade/logs`); Qwen's generation time is the sum of M0, M1, M2, M3 and
QA (0.07 + 0.09 + 0.10 + 0.90 + 0.21 h).

# AttackViz (Hugging Face) – EDA report + 1000/100 subset

## Run
```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python run_hf.py --out hf_out
```
The first run downloads `INSAIT-Institute/AttackViz` (test split). Then open `hf_out/report.html` in a browser.

Labelled pairs only, one question per chart, top up from val then train:
```bash
python run_hf.py --out hf_out_labeled --pool labeled --max-per-chart 1 --fill-splits val,train
```

Options: `--n-total 1000 --n-poc 100` (defaults), `--pool labeled` (no controls), `--max-per-chart N` (0 = no cap), `--fill-splits val,train`,
`--allow-reduced` (allow stacked bars with fewer values), `--seed 1`, `--no-images`,
`--mock` (offline test from the GitHub JSONs; set `ATTACKVIZ_DATA=<chartAttack>/data`).

## Output (`hf_out/`)
- `report.html`: the full EDA report, all numbers computed from the HF data
- `subset/selection.csv`: 1000 questions; `split` = poc (first 100) | reserve
- `subset/manifest_{all,poc,reserve}.csv/.jsonl`: one row per image (clean + misleading)
- `subset/images/q0000_clean.png`, `q0000_misleading.png`, …
- `tables/*.csv`, `figures/*.png`, `summary.json`

## Files
`run_hf.py` (entry point) · `hf_report_html.py` (report) · `hf_attackviz.py` (HF loader, pairing, applicability) ·
`selection.py` (balanced nested selection) · `load_attackviz.py` (schema helpers) · `hf_select.py` (mock loader)

## Annotation: adding "unaffected" questions to the PoC

```bash
# 1. build the pack from your labelled run (3 annotators, 10 items shared by all for agreement)
python annot_make_pack.py --run hf_out_labeled --out annotation_pack --batches 3 --overlap 10

# 2. optional (NOT used for the benchmark: no LLM wrote or suggested questions; reconcile.py checks this):
#    let an LLM draft candidates, then rebuild the pack with them
pip install anthropic            # or openai
python annot_llm_draft.py --pack annotation_pack --provider anthropic --model <model> --limit 5   # trial
python annot_llm_draft.py --pack annotation_pack --provider anthropic --model <model>
python annot_make_pack.py --run hf_out_labeled --out annotation_pack --batches 3 --overlap 10 --drafts annotation_pack/llm_drafts.jsonl

# 3. send annotation_pack/batch_1.html, batch_2.html, ... (one per annotator) + GUIDELINES.md
#    annotators open the file in a browser, work, click Export, and send back the .json

# 4. put the returned .json files in returned/ and merge
python annot_merge.py --pack annotation_pack --exports returned --out poc_qa
# exactly one unaffected question per item:
python annot_merge.py --pack annotation_pack --exports returned --out poc_qa --per-item 1
```
`poc_qa/poc_qa.jsonl` / `.csv`: one row per (chart pair, question), `label` = affected | unaffected.
`poc_qa/overlap_review.csv`: shared items side by side, and answer conflicts to resolve.
`poc_qa/flagged_questions.csv`: AttackViz "affected" questions annotators flagged for removal, with reasons and notes.

Flagged questions stay in `poc_qa` (columns `flagged`, `n_flags`, `n_seen`, `flag_reasons`, `flag_notes`) unless you drop them:
```bash
python annot_merge.py --pack annotation_pack --exports returned --out poc_qa --per-item 1 --drop-flagged
# only drop questions flagged by at least 2 annotators (useful on shared items):
python annot_merge.py --pack annotation_pack --exports returned --out poc_qa --per-item 1 --drop-flagged --min-flags 2
```

## PoC pipeline and Phase 2 revision (`poc_pipeline/`)

Everything in the Phase 2 report comes from stored outputs in this repository, through scripts. There are two levels:
**(A) results reproduction on a CPU** (minutes, no GPU, no account) and **(B) experimental reproduction on Kaggle**
(2× T4 GPUs, hours).

| stored outputs | what |
|---|---|
| `data/poc_qa/poc_qa.csv`, `data/hf_out_labeled/subset/` | frozen PoC item file (68 items, 136 questions), selection file, chart images |
| `data/annotation_results/` | the annotators' exports |
| `results/poc/full/` | the PoC run (prompts at tag `poc-prompts-v1`), graded by the Phi-4 judge — **read-only** |
| `results/poc/full_regrade/` | the same raw outputs graded with the deterministic rubric (primary) |
| `results/phase2_extra/` | chart audit, reconciliation, M2-wrong mapping and `run/` (controls, M2-T, M2-wrong, repeated committee run; prompts at `poc-prompts-v2`) |
| `documentation/REPORT/generated/` | every results table (`tab_*.tex`) and number (`results_macros.tex`) used by the report |

### A. Results reproduction (CPU, about 1 minute after installation)
Requirements: Python 3.11 (tested with 3.11.7 on macOS arm64), about 1 GB of disk. All commands from the repository root.
```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r code/poc_pipeline/requirements-cpu.txt
pytest -q code/poc_pipeline/tests                        # parsers, grader rubric, metric properties

cd code/poc_pipeline
python grade.py   --run-dir ../../results/poc/full_regrade          # deterministic rubric (primary grader)
python analyze.py --run-dir ../../results/poc/full_regrade \
                  --extra-run ../../results/phase2_extra/run \
                  --audit ../../results/phase2_extra/original_chart_audit.csv
python phase2_extra/analyze_extra.py                                 # controls, M2-T, M2-wrong, repeated run
python export_latex.py                                               # -> documentation/REPORT/generated/
python phase2_extra/check_abbrev.py                                  # abbreviations vs Appendix A (both directions)
cd ../..
git status --short results documentation/REPORT/generated            # empty output = reproduced byte for byte
```
Expected Table 6 values (macro-F1 [95% CI] / pair accuracy): M0 0.50 [0.49, 0.50] / 0.00; M1 0.41 [0.35, 0.47] / 0.07;
M2 0.58 [0.51, 0.65] / 0.26; M3 0.64 [0.57, 0.72] / 0.37; M4 0.76 [0.69, 0.82] / 0.44; B1 0.33 / 0.00;
TP 0.50 [0.42, 0.58] / 0.21; B2 0.56 [0.48, 0.63] / 0.26;
M2-T 0.45 [0.38, 0.52] / 0.13; Q-rule 0.78 [0.71, 0.85] / 0.60; Q-text LR 0.76 [0.68, 0.82] / 0.56;
Q-text LR, normalised 0.74 [0.67, 0.81] / 0.53.
The bootstrap, permutation test and cross-validation folds are seeded (seed 0 in `config.yaml`).
Wall-clock CPU times (B2 fitting, analysis) are measured once with `analyze.py ... --record-timing`, which writes
`metrics/cpu_timing.json`; a plain rerun leaves that file unchanged.

EDA numbers, tables and figures of Section 3.1 and Appendix F come from `code/attackviz_hf/eda_phase2.py`
(`cd code/attackviz_hf && python eda_phase2.py --data ../../data --out ../../data/eda_phase2`; the report reads a copy in
`documentation/REPORT/eda/`, identical to `data/eda_phase2/`).

Optional, need internet (they read the AttackViz release from Hugging Face, pinned revision): `phase2_extra/audit_original_charts.py`
(chart-specification audit) and `phase2_extra/build_extra.py` (control requests). `phase2_extra/reconcile.py` recomputes the
100 → 68 item accounting, reserve provenance and question origins offline.
The original judge-graded run `results/poc/full/` is never rewritten; the report reads its metrics only for the grading
sensitivity table.

### B. Experimental reproduction (Kaggle, 2× Tesla T4)
Requirements: a Kaggle account with phone verification (GPU + internet), an API token in `~/.kaggle/`, and GPU quota
(PoC about 7 h, extra runs about 5.2 h; Table 8 of the report). No Hugging Face token is needed. Additionally:
```bash
pip install kaggle==2.2.5 huggingface_hub==2.5.0 pyarrow==26.0.1
```
Pinned: AttackViz revision `b0bd9db9e385c9366233b5a68a70ec1921d86a77`; model commits and every generation setting in
`code/poc_pipeline/config.yaml`; prompts at tags `poc-prompts-v1` (PoC) and `poc-prompts-v2` (M2-T); vLLM 0.34.0 on Kaggle.
```bash
cd code/poc_pipeline
./run_poc.sh mock                  # local end-to-end test with fake model outputs (no GPU)
./run_poc.sh rerun                 # PoC: M0-M3, committee QA, judge -> results/poc/rerun/ (~6.7 h)
./run_phase2_extra.sh mock         # local test of the extra runs
./run_phase2_extra.sh              # controls, M2-T, M2-wrong, repeated committee QA -> results/phase2_extra/run/
```
Each script packages code, items and images into a private Kaggle dataset (`<user>/attackviz-poc-bundle`), pushes a
private GPU notebook, polls it, downloads the outputs and runs the analysis. Use a new run id so that stored runs are not
overwritten. Greedy decoding on the same GPU type and library versions should give the same outputs, but vLLM does not
guarantee bit-identical generations; compare `metrics/rq1_summary.csv` with the stored run.

### Files
| file | role |
|---|---|
| `config.yaml`, `prompts/`, `misleaders.py` | everything that influences a model output |
| `build_requests.py` | `poc_qa.csv` → one request per model call |
| `infer.py` | runs one model with vLLM (or `--backend mock`); resumable; logs time, tokens, VRAM and CPU RAM |
| `run_all.py` | runs all models one after another; `manifest.json` with commit, hashes and seed |
| `grade.py` | parses outputs; grades QA answers (`--grader deterministic` default, or `judge`); M0–M4 predictions |
| `analyze.py` | metrics, bootstrap CIs, B1/TP/B2 and question-form (Q-rule, Q-text LR) baselines, paired bootstrap + permutation contrasts (Holm), RQ2 κ, diagnostics, cost |
| `export_latex.py` | all report tables and numbers → `documentation/REPORT/generated/` |
| `reproduce_table6.py` | one-command CPU check: recomputes Table 6 in a temporary copy and compares it with the stored file |
| `phase2_extra/` | chart audit, reconciliation, extra-run requests and analysis, abbreviation check |
| `kaggle/`, `run_poc.sh`, `run_phase2_extra.sh` | Kaggle packaging and orchestration |
| `judge_check.csv` | 20 hand-labelled grading cases used by the smoke run |

### Troubleshooting
- **`git status` shows changed files after step A**: check `python --version` (3.11) and that the pinned versions are
  installed (`pip freeze`); other pandas/scikit-learn versions can change the last digit of a CI.
- **NumPy ABI errors (`_ARRAY_API not found`)**: a global conda/Anaconda Python is being used; activate `.venv`.
- **`cpu_timing.json` missing**: run `analyze.py` once with `--record-timing`.
- **Kaggle push fails with 403 / no GPU**: verify the phone number in Kaggle settings and check the weekly GPU quota.
- **Kaggle notebook stays `QUEUED`**: GPU sessions wait for a free T4; the script keeps polling.

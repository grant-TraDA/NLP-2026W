# Looped Transformers: Improving Reasoning Through Iterative Computation

Research project repository for the **Natural Language Processing (NLP)** course at Warsaw University of Technology (2026W).

We investigate whether **iterative computation in latent representation space** (*Looped / Recurrent-Depth Transformers*) improves mathematical and scientific reasoning under a fixed parameter budget. We compare two natively trained recurrent-depth models (**Ouro-2.6B**, **Huginn-3.5B**) and a smaller dense baseline (**Qwen3-1.7B**) against a standard dense Transformer (**Qwen3-4B**) retrofitted with a **training-free mid-stack looping wrapper** (*Naive*, *Damped Euler*, and *Uniform State Averaging* updates).

- **Report & SOTA Analysis:** [`SOTA/main.tex`](SOTA/main.tex)
- **Phase 2 GPU Run Audit & Limits:** [`results/2026-12-07-run-summary.md`](results/2026-12-07-run-summary.md)
- **Exploratory Data Analysis:** [`notebooks/eda.ipynb`](notebooks/eda.ipynb) (outputs in [`results/eda/`](results/eda/))
- **Licence:** [GNU General Public License v3.0 (GPL-3.0)](LICENSE)

---

## Team & Roles

| Team Member | Workstream | Responsibilities |
|---|---|---|
| **Rafał Pyzowski** | Theory, SOTA Analysis & EDA | Literature review, method taxonomy, failure-mode audit, SOTA report sections, EDA notebook and report section |
| **Kuba Drażan** | Looping Wrapper & Models | Training-free looping wrapper for `Qwen3-4B`, unified loaders for `Ouro-2.6B` and `Huginn-3.5B`, KV-cache bypass, halting criteria, Phase 2 multi-model suite |
| **Antoni Adaszkiewicz** | Evaluation & Benchmarks | Benchmark evaluation (`GSM8K`, `MATH-500`, `ARC-Challenge`), FLOPs/latency/VRAM instrumentation, plotting & interpretation scripts |

---

## Quickstart: Reproduce One Reported Result From Scratch

Follow these four steps to reproduce our paired **`Qwen3-4B` GSM8K ($N=30$, 16-bit BF16, `damped_euler`)** result (or run a CPU-only smoke test / EDA reproduction if you do not have an NVIDIA GPU).

### 1. Clone and create a virtual environment

```bash
git clone https://github.com/adaszkiewicza/nlp-looped-transformers.git
cd nlp-looped-transformers

# Linux / macOS
python3 -m venv .venv
source .venv/bin/activate

# Windows (PowerShell)
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 2. Install PyTorch (GPU vs. CPU) and dependencies

> **Windows GPU note:** Plain `pip install torch` from PyPI installs the **CPU-only** build (`torch+cpu`), causing `--device cuda` to fail with `CUDA is unavailable to PyTorch`. Install the CUDA wheel first, matching your driver's CUDA version reported by `nvidia-smi`.

```bash
# Option A — Exact Phase 2 GPU lockfile (NVIDIA GPU, CUDA 12.6+, Python 3.12)
pip install -r requirements-lock.txt

# Option B — Flexible install (CUDA 12.8+ / HPC / newer drivers)
# Install the matching PyTorch CUDA wheel first (e.g., cu126 or cu128), then install requirements.txt:
# pip install --upgrade --force-reinstall torch --index-url https://download.pytorch.org/whl/cu128
# pip install -r requirements.txt

# Option C — CPU-only machine (for unit tests, EDA, and Qwen3-0.6B smoke runs)
# pip install torch --index-url https://download.pytorch.org/whl/cpu
# pip install -r requirements.txt
```

Verify PyTorch and CUDA detection:

```bash
python -c "import torch; print('torch:', torch.__version__, '| CUDA:', torch.cuda.is_available(), '| device:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
```

### 3. Run offline unit tests (< 10 s, CPU-only, no downloads)

```bash
pytest tests/test_eval_poc.py
python tests/test_qwen_wrapper.py
python scripts/poc_demo.py --quick-mock --loops 1 2 4 8
```

Expected: `78 passed` in `test_eval_poc.py` and all synthetic wrapper assertions passing in `test_qwen_wrapper.py` (verifying `K=1` bit-exact equivalence, `DynamicCache` length invariance for `K>1`, `damped_euler`, `uniform_avg`, and halting).

### 4. Reproduce a reported Phase 2 result

#### Option A — GPU (reproduces [`results/night1-20261207-195359/gsm8k.json`](results/night1-20261207-195359/gsm8k.json), ~7 min on RTX 3060 12 GB)

```bash
# 1. Run paired K=1 vs K=2 evaluation on GSM8K test (30 questions, seed=42, pinned revisions, BF16)
python scripts/eval_poc.py \
  --benchmark gsm8k \
  --device cuda \
  --mode damped_euler \
  --model-revision 1cfa9a7208912126459214e8b04321603b3df60c \
  --dataset-revision 740312add88f781978c0658806c59bc2815b9866 \
  --output-json results/gsm8k_repro.json

# 2. Generate the 4 diagnostic plots and Markdown interpretation
python scripts/plot_poc.py results/gsm8k_repro.json
```

**Expected console output & artifacts (RTX 3060 12 GB, BF16):**
- `K=1`: **28/30 correct (93.3%)**, `0` extraction failures, `0` truncated, `1.635` mean estimated TFLOPs, `~6.81s` median latency, `~7734 MiB` peak VRAM
- `K=2`: **28/30 correct (93.3%)**, `0` extraction failures, `0` truncated, `1.724` mean estimated TFLOPs, `~6.90s` median latency, `~7738 MiB` peak VRAM
- Paired flips: `Wrong -> right: 1  |  Right -> wrong: 1`
- Saved files:
  - `results/gsm8k_repro.json` (full per-question prompts, completions, FLOPs, latency, VRAM, package & HF revisions)
  - `results/gsm8k_repro_interpretation.md`
  - `results/gsm8k_repro_plots/{answer_scores,paired_correctness,generation_latency,output_length_latency}.png`

*(Small numeric differences of ±1 question or minor latency shifts are possible across different GPU architectures/CUDA kernels due to BF16 matmul nondeterminism; exact FLOP counts and dataset IDs are strictly deterministic.)*

#### Option B — CPU-only (no GPU required, ~1–2 min)

```bash
# 1. Reproduce the full Exploratory Data Analysis (tokenizer only, no model weights)
python -m nbconvert --to notebook --execute --inplace notebooks/eda.ipynb
# Outputs: results/eda/eda_summary.json, 3 PNG figures, and 11 LaTeX tables in results/eda/latex/

# 2. End-to-end 3-question smoke test on CPU with Qwen3-0.6B (FP32) + K=1 unwrapped check
python scripts/eval_poc.py \
  --benchmark gsm8k \
  --device cpu \
  --model-id Qwen/Qwen3-0.6B \
  --smoke \
  --output-json results/gsm8k_poc_cpu_smoke.json
python scripts/plot_poc.py results/gsm8k_poc_cpu_smoke.json
```

Expected: `"status": "complete"` and `"unwrapped_k1_matches": 3` in `results/gsm8k_poc_cpu_smoke.json`.

---

## Reproducing All Phase 2 Experiments

### A. Paired 3-Benchmark Evaluation (`scripts/eval_poc.py`)

`scripts/eval_poc.py` runs paired `K=1` vs. `K=2` (`preset_block="middle"`, layers `[15, 18]`, `mode="damped_euler"`, `prefill_only=True`, 16-bit BF16 on CUDA by default; pass `--load-in-4bit` for 4-bit NF4 or `--mode naive|uniform_avg` for ablations).

```bash
# 3-question smoke test + unwrapped K=1 verification
python scripts/eval_poc.py --benchmark gsm8k --device cuda --smoke

# Paired 30-question evaluation (seed=42) on each benchmark
python scripts/eval_poc.py --benchmark arc-challenge --device cuda --output-json results/arc_challenge_poc.json
python scripts/eval_poc.py --benchmark gsm8k --device cuda --output-json results/gsm8k_poc.json
python scripts/eval_poc.py --benchmark math500 --device cuda --output-json results/math500_poc.json

# Generate plots & interpretation for each completed report
python scripts/plot_poc.py results/arc_challenge_poc.json
python scripts/plot_poc.py results/gsm8k_poc.json
python scripts/plot_poc.py results/math500_poc.json

# Optional: full test splits for ARC-Challenge (1,172) and MATH-500 (500)
python scripts/eval_poc.py --benchmark arc-challenge --device cuda --full
python scripts/eval_poc.py --benchmark math500 --device cuda --full
```

On Windows PowerShell, [`run_eval.ps1`](run_eval.ps1) runs all three 30-question benchmarks sequentially and saves both JSON reports and console logs under `results/night1-<timestamp>/`.

### B. Unified Phase 2 Multi-Model Suite (`scripts/run_phase2_suite.py`)

Reproduces Stages 1–4B on GSM8K in 16-bit `bfloat16` (auto-checkpointed and resumable):

| Stage | Flag | Experiment | Sample Size | Output JSON |
|---|---|---|---:|---|
| **1** | `--stages 1` | `Qwen3-4B` prefill representation & layer-window diagnostics (`early`/`middle`/`late` × `naive`/`damped_euler`/`uniform_avg` × `K∈{1,2,4,8}`) | 200 | `results/phase2_stage1_diagnostics_bf16.json` |
| **2** | `--stages 2` | `Qwen3-4B` paired GSM8K generation across 9 loop/window/mode configs | 150 | `results/phase2_stage2_qwen3_4b_bf16.json` |
| **3** | `--stages 3` | `Qwen3-1.7B` dense non-looped baseline on the exact same 150 questions | 150 | `results/phase2_stage3_qwen3_1_7b_bf16.json` |
| **4A** | `--stages 4a` | `Ouro-2.6B` native whole-stack loop (`T∈{1,2,4}` + Q-Exit `0.5`, 4-shot CoT) | 100 | `results/phase2_stage4a_ouro_2_6b_bf16.json` |
| **4B** | `--stages 4b` | `Huginn-3.5B` native recurrent-depth (`r∈{1,4,8,16,32}`, 4-shot CoT) | 100 | `results/phase2_stage4b_huginn_3_5b_bf16.json` |

```bash
# Fast end-to-end smoke test of all stages (2 questions per stage, ~10 min on RTX 3060)
python scripts/run_phase2_suite.py --smoke

# Full suite (stages can be run together or individually; auto-resumes from checkpoints)
python scripts/run_phase2_suite.py --stages 1 2 3 4a 4b

# Start fresh without resuming existing JSON checkpoints
python scripts/run_phase2_suite.py --stages 2 --no-resume
```

### C. Runtime Estimator & Interactive Demo

```bash
# Measure BF16 tokens/s and VRAM on your GPU and project full-dataset runtimes
python scripts/estimate_runtime.py --samples 5 --loops 1 2

# Interactive PoC demo comparing K=1,2,4 (supports --load-in-4bit or --quick-mock on CPU)
python scripts/poc_demo.py --models qwen3 --loops 1 2 4
```

---

## Repository Structure

```text
nlp-looped-transformers/
├── LICENSE                            # GNU General Public License v3.0 (GPL-3.0)
├── README.md                          # Reproducibility guide, configuration, and Phase 2 results
├── requirements.txt                   # Top-level Python dependencies (inference, evaluation, plotting, EDA)
├── requirements-lock.txt              # Exact pinned transitive dependency versions from Phase 2 GPU runs
├── run_eval.ps1                       # PowerShell batch runner for 3-benchmark paired eval_poc.py
├── SOTA/                              # Course report (LaTeX), bibliography, and compiled PDF
│   ├── main.tex                       # Main report source (SOTA, work plan, Data Statement, Appendices A–C)
│   ├── eda.tex                        # Exploratory Data Analysis section (Phase 2, criterion 2.2)
│   ├── experiments.tex                # Looping method, setup, measured runtime/memory, results & conclusions
│   ├── reference.bib                  # Verified bibliography (< 1/3 preprints)
│   └── main.pdf                       # Compiled PDF report
├── notebooks/
│   └── eda.ipynb                      # Reproducible EDA notebook (criterion 2.2; CPU-only)
├── src/                               # Core library: configs, loop wrappers, loaders, FLOPs & metrics
│   ├── config.py                      # LoopConfig (models, layer blocks, stabilization modes, halting)
│   ├── models/
│   │   ├── __init__.py                # Unified API: load_looped_model(), reconfigure_loop(), unwrap_qwen_loop()
│   │   ├── qwen_loop.py               # Training-free mid-stack loop wrapper for Qwen3 with DynamicCache bypass
│   │   ├── ouro_loader.py             # Loader & transformers v5 compatibility adapter for ByteDance/Ouro-2.6B
│   │   └── huginn_loader.py           # Loader & BF16 memory adapter for tomg-group-umd/huginn-0125
│   └── utils/
│       ├── flops.py                   # Analytical causal-matmul FLOPs estimator (prefill + KV-cached decode)
│       ├── math500.py                 # Math-Verify (0.9.0) equivalence grading for MATH-500
│       └── metrics_tracker.py         # Per-step latency, peak VRAM, effective depth D_eff, and Δx_k tracker
├── scripts/
│   ├── eval_poc.py                    # Paired K=1 vs K=2 evaluator for GSM8K, ARC-Challenge, and MATH-500
│   ├── plot_poc.py                    # Generates 4 PNG diagnostic plots + interpretation Markdown per JSON
│   ├── run_phase2_suite.py            # Unified Phase 2 suite (Stages 1–4B: Qwen3-4B/1.7B, Ouro-2.6B, Huginn-3.5B)
│   ├── poc_demo.py                    # Quick PoC comparison script (real HF models or --quick-mock on CPU)
│   └── estimate_runtime.py            # Hardware speed & VRAM profiler for full-dataset runtime projection
├── tests/
│   ├── test_eval_poc.py               # 78 pytest unit tests (answer parsers, grading, FLOPs, truncation, plots)
│   └── test_qwen_wrapper.py           # Synthetic-model unit tests (K=1 equivalence, KV-cache, Euler, halting)
└── results/                           # Checked-in raw JSON predictions, EDA outputs, plots, and audit summary
    ├── 2026-12-07-run-summary.md      # Detailed audit of all Phase 2 GPU runs and methodological caveats
    ├── eda/                           # eda_summary.json, 3 PNG figures, and 11 LaTeX tables
    ├── night1-20261207-195359/        # Paired BF16 eval_poc.py reports (gsm8k, arc-challenge, math500)
    └── phase2_stage*.json             # Complete raw predictions & summaries for Stages 1, 2, 3, 4A, and 4B
```

---

## Models, Architectures & Looping Mechanism

All evaluated checkpoints are publicly available on Hugging Face without gated authentication:

| Model | Hugging Face ID | Pinned Revision (SHA) | Params | Licence | Architecture & Loop Controls | Peak VRAM (`BF16`) |
|---|---|---|---:|---|---|---:|
| **Qwen3-4B** | `Qwen/Qwen3-4B` | `1cfa9a720891` | 4.0B | Apache-2.0 | Standard 36-layer dense Transformer + training-free block wrapper (`W=4`: `[3,6]`, `[15,18]`, `[28,31]`; `K∈{1,2,4,8}`) | 7,722–7,864 MiB |
| **Qwen3-1.7B** | `Qwen/Qwen3-1.7B` | `70d244cc86cc` | 1.7B | Apache-2.0 | Standard 28-layer dense baseline (`K=1`) for accuracy-vs-TFLOPs Pareto comparison | 3,389 MiB |
| **Ouro-2.6B** | `ByteDance/Ouro-2.6B` | `1ed04250da1a` | 2.6B | Apache-2.0 | Native whole-stack LoopLM (`total_ut_steps` `T∈{1,2,3,4}`, Q-Exit `early_exit_threshold∈(0,1]`) | 5,444–6,414 MiB |
| **Huginn-3.5B** | `tomg-group-umd/huginn-0125` | `bb6621b65e90` | 3.5B | Apache-2.0 | Native recurrent-depth sandwich `(2, 4, 2)` (`num_steps` `r∈{1,4,8,16,32}`) | 7,085–7,093 MiB |

*(Full 40-character commit SHAs are stored inside every `results/*.json` report.)*

### Training-Free Mid-Stack Looping (`src/models/qwen_loop.py`)

For a contiguous layer block $g = L_b \circ \dots \circ L_a$ of width $W = b - a + 1$ (default `middle`: $a=15, b=18, W=4$) iterated $K$ times ($k = 0, \dots, K-1$):

1. **Naive Looping:** $x_{k+1} = g(x_k)$
2. **Damped Euler (RK1 sub-stepping, default):** $x_{k+1} = \left(1 - \frac{1}{K}\right) x_k + \frac{1}{K} g(x_k)$
3. **Uniform State Averaging:** $\hat{x}_K = \frac{1}{K+1} \sum_{i=0}^{K} x_i$, where $x_{k+1} = g(x_k)$

- **KV-Cache Management (`Prefill-Only Bypass`):** During intermediate loop passes ($k < K-1$), wrapped layers execute with `use_cache=False` and `past_key_values=None` so `DynamicCache` is never polluted with duplicate keys/values; cache writing happens **only on the final pass**. With `prefill_only=True` (default), looping applies strictly during prompt prefill (`seq_len > 1`), leaving decode depth at $N=36$ and incurring zero KV-cache memory growth.
- **Adaptive Halting (optional):** Setting `halt_eps` ($\epsilon > 0$) stops looping early once the relative hidden-state update satisfies $\Delta x_k = \|x_{k+1} - x_k\|_2 / \|x_k\|_2 < \epsilon$.

---

## Datasets, Splits, Licences & Data Statement

All benchmarks are **English-language**, publicly released academic reasoning datasets downloaded automatically from Hugging Face `datasets`. **No model weights are trained or fine-tuned** in this repository; evaluation is performed exclusively on official **test** splits. No new data or personal data were collected.

| Dataset | Role | Hugging Face ID (`config`) | Pinned Revision (SHA) | Train / Val / Test | Licence |
|---|---|---|---|---|---|
| **GSM8K** | Evaluated (`test`) | `openai/gsm8k` (`main`) | `740312add88f` | 7,473 / — / **1,319** | MIT |
| **MATH-500** | Evaluated (`test`) | `HuggingFaceH4/MATH-500` (`default`) | `6e4ed1a2a79a` | — / — / **500** | MIT (upstream `prm800k` / `hendrycks/math`) |
| **ARC-Challenge** | Evaluated (`test`) | `allenai/ai2_arc` (`ARC-Challenge`) | `210d026faf99` | 1,119 / 299 / **1,172** | CC-BY-SA-4.0 |
| **ARC-Easy** | EDA comparison only | `allenai/ai2_arc` (`ARC-Easy`) | `210d026faf99` | 2,251 / 570 / 2,376 | CC-BY-SA-4.0 |
| **MATH (full)** | EDA comparison & leakage check | `EleutherAI/hendrycks_math` | `21a5633873b6` | 7,500 / — / 5,000 | MIT |

- **Deterministic subsampling:** Every subsampled evaluation uses Python's `random.Random(42)` (`SAMPLE_SEED = 42`). In `scripts/run_phase2_suite.py`, the first 30 GSM8K items match `eval_poc.py` identically, and items 31–200 are drawn deterministically with `random.Random(43)` from the remaining test pool. Every saved JSON records the exact `"examples"` list (IDs, questions, references) and commit SHA.
- **EDA & leakage audit:** [`notebooks/eda.ipynb`](notebooks/eda.ipynb) checks label/answer distributions, Qwen3 token lengths, within-split duplicates, train-vs-test TF-IDF/exact leakage, and 30-item PoC representativeness. Reproduce on CPU via `python -m nbconvert --to notebook --execute --inplace notebooks/eda.ipynb`.

---

## Hyperparameters, Prompts & Evaluation Metrics

- **Precision & Decoding:** All Phase 2 runs use 16-bit `bfloat16` on CUDA (no quantization; optional `--load-in-4bit` NF4 retained for low-VRAM fallback) and **greedy deterministic decoding** (`do_sample=False`, `num_beams=1`). Because decoding is deterministic, repeated runs on identical hardware produce identical outputs; statistical uncertainty is quantified across paired questions via **exact two-sided McNemar's test** and **paired bootstrap 95% confidence intervals** (10,000 resamples, `seed=42`).
- **Prompting & Token Caps:**
  - `Qwen3-4B` & `Qwen3-1.7B`: Zero-shot chat template with thinking mode disabled (`enable_thinking=False`) and explicit `Final answer:` formatting instruction. Output caps: **512** tokens (GSM8K), **128** tokens (ARC-Challenge), **1,024** tokens (MATH-500).
  - `Ouro-2.6B` & `Huginn-3.5B` (base models): Standardized 4-shot GSM8K CoT prompt (`Q: ... A: ... Final answer: <number>`) with newline/question stop criteria. *(Note: the current runner caps native generations at 256 tokens, while the checked-in Stage 4A/4B reports include generations up to 384 tokens from an earlier cap; see [`results/2026-12-07-run-summary.md`](results/2026-12-07-run-summary.md).)*
- **Hyperparameter Sweep & Selection:** Evaluated layer windows `early [3,6]`, `middle [15,18]`, `late [28,31]`, modes `naive`, `damped_euler`, `uniform_avg`, and loop depths $K \in \{1,2,4,8\}$ (Qwen3-4B), $T \in \{1,2,4\}$ + Q-Exit $\tau=0.5$ (Ouro-2.6B), $r \in \{1,4,8,16,32\}$ (Huginn-3.5B). Best training-free Qwen3-4B configuration on Stage 2 GSM8K: `middle [15,18]`, `damped_euler`, $K=2$.
- **Metrics & Code Links:**
  - **End-to-End Accuracy, Parseable-Conditioned Accuracy, Format Deviations, Extraction Failures (`unparseable`), Truncated Generations:** [`scripts/eval_poc.py`](scripts/eval_poc.py) & [`src/utils/math500.py`](src/utils/math500.py) (`math-verify==0.9.0`).
  - **Analytical FLOPs (2 FLOPs/MAC; prefill + KV-cached decode separately):** [`src/utils/flops.py`](src/utils/flops.py) & [`scripts/run_phase2_suite.py`](scripts/run_phase2_suite.py).
  - **Effective Depth $D_{\text{eff}} = N + (K_{\text{actual}} - 1)W$, Latency, Peak VRAM, Convergence $\Delta x_k$:** [`src/utils/metrics_tracker.py`](src/utils/metrics_tracker.py).
  - **Prefill Representation Diagnostics (Logit Norm, KL Divergence, Top-1 Agreement, Cosine Similarity, Cumulative Shift, Roy–Vetterli Effective Rank):** [`scripts/run_phase2_suite.py`](scripts/run_phase2_suite.py).

---

## Reference Phase 2 Results, Runtime & Hardware

**Verified Execution Environment:**
- **Hardware:** NVIDIA GeForce RTX 3060 (12,288 MiB VRAM), CUDA `12.6`, Windows 11 (compatible with Linux/HPC Slurm nodes)
- **Software:** Python `3.12.4`, `torch 2.14.1+cu126`, `transformers 5.23.0`, `datasets 5.2.0`, `accelerate 1.16.0`, `huggingface-hub 2.4.0`, `math-verify 0.9.0`

### 1. Paired 3-Benchmark Evaluation (`eval_poc.py`, Qwen3-4B BF16, `damped_euler`, `N=30`, `seed=42`, Test Splits)

| Benchmark | Report File | `K=1` Acc | `K=2` Acc | Flips (`+`/`-`) | Unparseable (`K=1→K=2`) | Truncated (`K=1→K=2`) | Median Latency (`K=1→K=2`) | Est. TFLOPs (`K=1→K=2`) | Peak VRAM |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **GSM8K** | [`gsm8k.json`](results/night1-20261207-195359/gsm8k.json) | 28/30 (93.3%) | 28/30 (93.3%) | +1 / -1 | 0 → 0 | 0 → 0 | 6.81s → 6.90s | 1.635 → 1.724 | 7,738 MiB |
| **ARC-Challenge** | [`arc-challenge.json`](results/night1-20261207-195359/arc-challenge.json) | 21/30 (70.0%) | 20/30 (66.7%) | +1 / -2 | 5 → 7 | 4 → 6 | 4.84s → 5.21s | 1.338 → 1.464 | 7,722 MiB |
| **MATH-500** | [`math500.json`](results/night1-20261207-195359/math500.json) | 18/30 (60.0%) | 21/30 (70.0%) | +4 / -1 | 10 → 8 | 6 → 6 | 37.48s → 36.56s | 5.775 → 5.822 | 7,864 MiB |

*(As documented in [`results/2026-12-07-run-summary.md`](results/2026-12-07-run-summary.md), all five MATH-500 flips and both ARC regressions involved unparseable/truncated answers in one condition.)*

### 2. Phase 2 GSM8K Multi-Model Suite (`run_phase2_suite.py`, BF16, GSM8K Test Split)

| Stage & Model | Report File | Split Size | Best / Key Conditions | Accuracy (Parseable Acc) | Unparseable | Median Latency | Mean TFLOPs | Peak VRAM | Stage Wall-Clock |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|
| **Stage 1:** `Qwen3-4B` Prefill Diag | [`stage1`](results/phase2_stage1_diagnostics_bf16.json) | 200 | Middle `damped_euler` `K=8` vs `naive` `K=8` | Top-1 agree: **79.0%** vs **0.0%** (KL `0.87` vs `12.55`) | — | — | — | 7,790 MiB | 8m 17s |
| **Stage 2:** `Qwen3-4B` Looped | [`stage2`](results/phase2_stage2_qwen3_4b_bf16.json) | 150 | `middle K=1` baseline | 89.33% (89.93%) | 1 | 6.91s | 1.704 | 7,790 MiB | 2h 53m 37s *(all 9 configs)* |
| | | 150 | **`middle damped_euler K=2`** | **90.67%** (90.67%) *(+1.33pp, p=0.754)* | 0 | 6.74s | 1.747 | 7,743 MiB | |
| | | 150 | `middle damped_euler K=4` / `K=8` | 88.67% / 88.67% (89.26%) | 1 / 1 | 6.65s / 6.66s | 1.942 / 2.301 | 7,790 MiB | |
| | | 150 | `middle naive K=2` | 87.33% (89.12%) | 3 | 6.61s | 1.813 | 7,790 MiB | |
| | | 150 | `early [3,6] damped_euler K=2` | 0.67% (25.00%) *(p < 0.001)* | 146 | 6.51s | 1.703 | 7,746 MiB | |
| | | 150 | `late [28,31] damped_euler K=2` | 89.33% (89.93%) | 1 | 6.85s | 1.781 | 7,790 MiB | |
| **Stage 3:** `Qwen3-1.7B` Dense | [`stage3`](results/phase2_stage3_qwen3_1_7b_bf16.json) | 150 | Dense `K=1` baseline | 50.67% (52.78%) | 6 | 3.17s | 0.536 | 3,389 MiB | 8m 45s |
| **Stage 4A:** `Ouro-2.6B` Native | [`stage4a`](results/phase2_stage4a_ouro_2_6b_bf16.json) | 100 | `T=1` → `T=2` → **`T=4`** (4-shot CoT) | 33.0% → 74.0% → **89.0%** *(p < 0.001)* | 35 → 17 → 8 | 7.19s → 11.80s → 23.02s | 2.769 → 5.192 → 10.380 | 5,444–6,414 MiB | 2h 14m 06s *(4 configs)* |
| | | 100 | `T=4` + Q-Exit (`threshold=0.5`) | 88.00% (96.70%) | 9 | 23.09s | 10.343* | 6,414 MiB | |
| **Stage 4B:** `Huginn-3.5B` Native | [`stage4b`](results/phase2_stage4b_huginn_3_5b_bf16.json) | 100 | `r=1` → `r=8` → **`r=16`** → `r=32` (4-shot CoT, `use_cache=False`) | 0.0% → 16.0% → **29.0%** → 22.0% *(p < 0.001)* | 95 → 3 → 4 → 2 | 4.07s → 32.99s → 63.06s → 113.46s | 3.110 → 12.417 → 23.185 → 44.614 | 7,085–7,093 MiB* | 12.09h sum *(resumed across runs)* |

*\*Notes on Stage 4A Q-Exit & Stage 4B Huginn:* Ouro's tracker records the configured loop count `T=4` rather than realized per-token early-exit depth (so Q-Exit TFLOPs are an upper bound). Huginn ran with `use_cache=False` due to a remote-code KV-cache unpacking incompatibility in `transformers 5.23.0`; its steady-state BF16 peak VRAM was `7,085–7,093 MiB` for `r∈{4,8,16,32}` (the initial `r=1` checkpoint recorded `12,250 MiB` before the CPU BF16 cast fix was applied). See [`results/2026-12-07-run-summary.md`](results/2026-12-07-run-summary.md) for the full audit.

---

## Python API Usage

```python
from src.config import LoopConfig
from src.models import load_looped_model, reconfigure_loop

# 1. Load Qwen3-4B in 16-bit BF16 with Damped Euler looping over layers [15, 18]
cfg = LoopConfig(
    model_type="qwen3",
    num_loops=2,
    layer_start=15,
    layer_end=18,
    mode="damped_euler",
    prefill_only=True,
    load_in_4bit=False,
    torch_dtype="bfloat16",
    device_map="cuda:0",
)
bundle = load_looped_model(cfg)
model, tokenizer, tracker = bundle.model, bundle.tokenizer, bundle.tracker

# 2. Generate while tracking latency, peak VRAM, effective depth, and Δx_k
with tracker.track_step():
    inputs = tokenizer("Question: What is 15 * 14? Answer:", return_tensors="pt").to(model.device)
    outputs = model.generate(**inputs, max_new_tokens=64, do_sample=False)

print(tokenizer.decode(outputs[0], skip_special_tokens=True))
print("Last step stats:", tracker.get_last_stats())

# 3. Reconfigure K, layer block, or stabilization mode in-place (no weight reload)
reconfigure_loop(bundle, num_loops=4, preset_block="late", mode="uniform_avg")
```

---

## Reproducibility Checklist Mapping

Every item from the course Reproducibility Checklist maps to concrete artifacts in this repository:

| Checklist Item | Where It Is Documented / Stored |
|---|---|
| Model & algorithm description + parameter counts | [Models, Architectures & Looping Mechanism](#models-architectures--looping-mechanism) & [`src/models/`](src/models/) |
| Downloadable code & dependencies | [`requirements.txt`](requirements.txt), [`requirements-lock.txt`](requirements-lock.txt) + exact package versions logged inside every `results/*.json` |
| Computing infrastructure, runtime & memory | [Reference Phase 2 Results, Runtime & Hardware](#reference-phase-2-results-runtime--hardware) & `results/*.json` (`device`, `cuda_version`, `peak_vram_mib`, `elapsed_sec`) |
| Datasets, splits, licences, language & preprocessing | [Datasets, Splits, Licences & Data Statement](#datasets-splits-licences--data-statement) & [`notebooks/eda.ipynb`](notebooks/eda.ipynb) |
| Hyperparameters, prompt templates & decoding settings | [Hyperparameters, Prompts & Evaluation Metrics](#hyperparameters-prompts--evaluation-metrics) & `results/*.json` (`prompt_template`, `generation`, `model`) |
| Evaluation metrics & code links | [`scripts/eval_poc.py`](scripts/eval_poc.py), [`src/utils/math500.py`](src/utils/math500.py), [`src/utils/flops.py`](src/utils/flops.py), [`src/utils/metrics_tracker.py`](src/utils/metrics_tracker.py) |
| Random seeds & statistical tests | `SAMPLE_SEED=42`, exact question IDs saved in `"examples"`, paired exact McNemar $p$-values & bootstrap 95% CIs in [`scripts/run_phase2_suite.py`](scripts/run_phase2_suite.py) |
| Expected results & audit trail | Tables above, [`results/2026-12-07-run-summary.md`](results/2026-12-07-run-summary.md), and raw per-item JSONs in [`results/`](results/) |
| Automated verification tests | `pytest tests/test_eval_poc.py` (78 tests) & `python tests/test_qwen_wrapper.py` |
| Licence | [`LICENSE`](LICENSE) (GNU General Public License v3.0) |

# RAG framework comparison, Phase 2 (Czemko, Móżdżyńska, Piórkowska)

Proof of concept, exploratory data analysis and report for the comparison of RAG frameworks
(Haystack, RAGFlow) on Qasper and HotpotQA.

```
poc_pipeline/   data_loader.py, pipeline.py, evaluations.py, run_poc.py   (Haystack BM25 RAG + LLM)
eda.py          exploratory data analysis for Qasper and HotpotQA -> eda_outputs/
project-proposal.tex, czemko_mozdzynska_piorkowska.pdf   the report
```

## Setup

Tested with Python 3.12 on Linux and Windows. Run everything from this folder.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

The first run downloads Qasper from Hugging Face (`allenai/qasper`, a few hundred MB) and caches it.
Timings in the report were taken after this download, so the first run will be slower.

## 1. Reproduce the PoC number (needs a Hugging Face token)

The generator is `Qwen/Qwen3.5-9B` through the Hugging Face serverless Inference API, so you need a token with
inference permission (https://huggingface.co/settings/tokens) and enough API credit. Never commit the token.

```bash
export HF_TOKEN=hf_xxx             # Windows PowerShell: $env:HF_TOKEN="hf_xxx"
cd poc_pipeline
python run_poc.py
```

It uses 50 Qasper validation questions (seed 42), BM25 over the pooled index of all 281 papers, and the top 5
chunks. It prints the mean token F1, the paper hit rate, the mean reply time, the setup time and the RAM figures,
and writes `poc_pipeline/poc_predictions.json` (reply, gold answers, token F1, reply time and paper hit for each question).

Best value (reported in the PoC section of the report): `Mean Token F1: 0.2011` and `Hit Rate: 0.4800`
(24 of 50 questions). When re-running the code the F1 can differ slightly because the LLM model introduces a non-deterministic element to the pipeline. Along the source code there are two summary files: `poc_summary_02011.json` and `poc_predicitons_02011.json`. They provide the results output directly by the program and provide a basis for exact reproducibility of some of the metrics.
Since the hit rate does not depend on the LLM its value will stay exactly the same on a re-run. The exact runtime numbers are also subject to change and depend on your machine and network: the report's values (about 0.9 s per question including network, 11.5 s setup, peak process RAM about 233 MB) come from a laptop with an Intel i7-8550U and 16 GB RAM. The LLM runs remotely, so these are client-side time and memory only.

A local alternative to the API is Ollama with `OllamaChatGenerator` (see the comment in `pipeline.py`).

## 2. Reproduce the EDA

```bash
python eda.py                      # writes eda_outputs/*.csv and the three eda_*_w4.png figures
```

Downloads Qasper, HotpotQA and two tokenizers (`Qwen/Qwen2.5-7B-Instruct`, `BAAI/bge-small-en-v1.5`) from
Hugging Face on the first run. No GPU is needed. Optionally pass `--qasper_dev_json qasper-dev-v0.1.json` to use the
official validation file instead of the Hugging Face copy, and `--output_dir` to change the output folder.

## Troubleshooting

- `ModuleNotFoundError: haystack_integrations`: install `huggingface-api-haystack` (it is in `requirements.txt`).
  Install `haystack-ai`, not `haystack`, which is a different package.
- API errors or empty replies: check that `HF_TOKEN` is set in the same shell and has credit.
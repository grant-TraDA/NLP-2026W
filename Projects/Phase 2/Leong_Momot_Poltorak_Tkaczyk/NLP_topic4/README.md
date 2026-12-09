# NLP topic 4: reporting compliance in ACL/EACL papers

Audit of reporting compliance in long ACL (2023–2026) and EACL (2023, 2024, 2026) papers, with a human-coded reference and automated assessment.

The [automated experiment guide](POC/experiments/README.md) describes the classical S1 and prompted LLM S2 baselines, pilot settings and the planned RQ4 comparison on the same 50 held-out papers for L, D, E and H. The [status page](POC/experiments/STATUS.md) summarizes current findings.

The [annotation and preparation guide](POC/README.md) covers the rater workflow and the full 60-paper sample.

## Choose a workflow

| Goal | Start here | What you need |
|---|---|---|
| Reproduce the Phase 2 result from PDFs | [S1 PoC](#reproduce-the-phase-2-poc-result) | Python, Poppler and the Git checkout with its history. The commands fetch the development inputs. |
| Inspect saved results or run a model | [Development experiments](#development-experiments) | Saved S2 and S4 runs can be replayed in Jupyter. Live inference uses a local model or an OpenAI API key, depending on the notebook. |
| Explore the sample or complete ratings | [EDA and human annotation](#eda-and-human-annotation) | The EDA has a cached structural table. Raters use masked assessment PDFs and their assigned workbooks. |
| Evaluate systems against human judgments | [Held-out evaluation](#held-out-evaluation) | The 50-paper evaluation manifest, masked page caches, frozen system settings and adjudicated references. |

## Reproduce the Phase 2 PoC result

Run these commands from the root of the Git checkout with Python 3.11+ and Poppler (`pdftotext`) on `PATH`. The first run downloads the ten development PDFs and may download Docling model files. The preparation step masks checklist pages, extracts text with Docling and saves BM25 evidence candidates. The S1 history runner verifies the page-cache digests and reruns the classifier from the pinned source revision.

```bash
python -m pip install -r POC/requirements.txt -r POC/experiments/requirements-lb.txt
python POC/collection/download_sample.py --roles development development_H
python POC/scripts/prepare_documents.py --cache-root POC/experiments/runs/poc-docling-cache
python POC/experiments/evaluation/s1/history.py recompute 09-docling --cache POC/experiments/runs/poc-docling-cache --output POC/experiments/runs/poc-s1-09
```

**Expected result.** S1 processes all 10 development papers. For L (Limitations), it predicts **6 `COMPLETE` and 4 `PARTIAL`**. D, E and H each receive 10 `UNCLEAR` predictions. Compare `s1_criterion_counts` in `POC/experiments/runs/poc-s1-09/raw/summary.json` with the [recorded run summary](POC/experiments/results/s1-docling-pilot.json). These are predictions on the development sample. Use a fresh `--output` directory when rerunning the classifier.

## Development experiments

Use a Python 3.11+ Jupyter kernel to open the notebooks below. For live runs that use the standard notebook cache, run `python POC/scripts/prepare_documents.py` after downloading the development PDFs. This writes masked PDFs and `pages.json` files to `POC/data/assessment/`. The PoC command above puts its cache in a separate run directory.

| Method | Notebook and run mode |
|---|---|
| S1 · classical rules | [Rules and evidence](POC/experiments/notebooks/S1_rule_based.ipynb) walks through the predictions. The [S1 history](POC/experiments/evaluation/s1/README.md#files-and-reproduction) has archive replay and recomputation commands. |
| S2 · full-text LLM | [Seeded S2](POC/experiments/notebooks/S2_seeded_experiments.ipynb) opens in replay mode. The [S2 guide](POC/experiments/README_S2.md#single-call-baseline) explains how to run it with a local Chat Completions server. [S2 with quotations](POC/experiments/notebooks/S2_luna_evidence_batch.ipynb) runs the separate OpenAI Batch experiment. |
| S3 · retrieval plus rubric | [Grounded decisions](POC/experiments/notebooks/S3_evidence_grounded.ipynb) traces retrieval and evidence IDs. [S3 GPT comparison](POC/experiments/notebooks/S3_gpt_comparison.ipynb) opens in preview mode. The [retrieval setup](POC/experiments/README.md#reproduce-the-pilot) covers the optional MiniLM assets for hybrid retrieval. |
| S4 · full-document rubric | [S4 paired comparison](POC/experiments/notebooks/S4_full_paper_rubric.ipynb) opens in replay mode. Live mode can download the pinned Qwen and llama.cpp assets. The [S4 guide](POC/experiments/README.md#s4-full-paper-pilot) documents the download and platform requirements. |

Replay displays saved outputs. Preview constructs requests without sending them. Live OpenAI modes use `OPENAI_API_KEY` or the notebook's private prompt and consume API quota.

### Run S2 and S3-BM25 on one paper

After the PoC preparation above, start a local Chat Completions server with a model that can fit a full paper in context. Replace `YOUR_LOCAL_MODEL_ID` with the identifier the server exposes. The commands use the same PDF cache for both methods.

```bash
python POC/experiments/run.py --method s2 --method s3-bm25 \
  --paper-id 2023.acl-long.489 --cache-root POC/experiments/runs/poc-docling-cache \
  --llm-url http://127.0.0.1:8080/v1/chat/completions --llm-model YOUR_LOCAL_MODEL_ID \
  --output POC/experiments/runs/dev-s2-s3-one-paper
```

Read `summary.json` for execution counts and errors, and `papers/2023.acl-long.489.json` for labels and S3 evidence locators. Both are in the chosen output directory. For BM25 rankings without a model server, use `--method s3-bm25 --retrieval-only` with the same paper and cache and a fresh output directory. The [standalone run guide](POC/experiments/README.md#standalone-runs) covers all CLI methods.

## EDA and human annotation

- **EDA.** Run `python -m pip install -r POC/requirements-eda.txt` and open [POC/EDA.ipynb](POC/EDA.ipynb). The notebook reads the [cached structural statistics](POC/results/eda_structure.csv). Download the corresponding source PDFs if regenerating them.
- **Annotation.** Follow the [POC guide](POC/README.md#start-here) for the team instructions, assignments, masked PDFs and rating workbooks. The [rubric and codebook](POC/rubric/codebook.md) define the criterion labels and locators. The guide also gives separate commands for preparing the pilot and validating its ratings.

## Held-out evaluation

The [RQ4 plan](POC/experiments/README.md#rq4-experiment-plan) uses the same 50 held-out papers for L, D, E and H. Freeze the settings on development data, then use the [held-out runner and scorer instructions](POC/experiments/README.md#running-and-scoring-the-held-out-comparison) with the separate evaluation manifest, masked cache and a reference JSONL file tied to that cache. The scorer reports metrics by sample role and criterion. Adjudicated references, pooled scoring and the H4 bootstrap are pending for the full comparison.

## Repository map

| Path | Contents |
|---|---|
| [`POC/collection/`](POC/collection/) | Fixed-sample downloader and scripts for drawing and logging the corpus. |
| [`POC/data/manifest.csv`](POC/data/manifest.csv), [`manifest_eval.csv`](POC/data/manifest_eval.csv) | 10 development papers and 50 held-out papers with IDs, roles and source metadata. |
| [`POC/rubric/`](POC/rubric/), [`POC/annotation/`](POC/annotation/) | Criterion definitions, historical requirements, rater assignments, workbooks and adjudication. |
| [`POC/scripts/`](POC/scripts/), [`POC/results/`](POC/results/) | PDF preparation, annotation validation, corpus statistics and agreement summaries. |
| [`POC/experiments/`](POC/experiments/), [`POC/experiments/results/`](POC/experiments/results/) | Runners, notebooks, scoring code and tracked development summaries. |
| [`POC/experiments/evaluation/s1/`](POC/experiments/evaluation/s1/) | S1 history, pinned inputs, archived predictions and comparison tables. |

Downloaded PDFs in `POC/data/originals/`, generated caches in `POC/data/assessment/` and fresh outputs in `POC/experiments/runs/` are local. Use the tracked summaries and archives when sharing results.

Held-out (main, supplement) originals are unmasked: do not open them before rating.

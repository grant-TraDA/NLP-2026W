# Current results

## Phase II results (2026-12-01)

The current results are in [`outputs/phase2/`](outputs/phase2/).
They use 120 course questions (60 answerable, 30 partial, 30 unanswerable),
with 40 validation and 80 test items. [`benchmark.json`](outputs/phase2/benchmark.json)
records the final IDs, labels and splits. The older results described below
and the top-level output files are historical; they are not this release.

The release includes B1, B2, B2 verbalized confidence, G0–G3, support judgments
for B2 seeds 0–2 across BM25/ColPali/Nemotron, primary and proxy metrics,
GeneralQPP transfer, EDA, and runtime measurements. Generation used local
Qwen2.5-3B-Instruct in bf16 on Dune's AMD GPU, not 4-bit quantization.

Support judgments are **automated and not yet validated against human labels**.
The dataset validator reports one unresolved quote mismatch (WK040,
lecture04 page 62) and 118 warnings. EDA also flags WK014/WK022 as a
near-duplicate pair across validation/test. These limitations remain part of
the results; see [`status.json`](outputs/phase2/status.json).

The public export contains scores, labels, answer metadata and aggregate
reports. It excludes PDFs, retrieved passages, answer text, reader-extracted
answers, annotation quotes, and the human-validation page. The full finalized
annotated dataset and raw run artifacts remain local. The metadata-only answer
files in this export cannot replace raw answers as pipeline inputs.
`python scripts/export_phase2_results.py` rebuilds the export from those local
artifacts; `manifest.json` records SHA-256 checksums of the exported files.

## Historical Phase I results (ViDoRe fallback)

The 215 queries below belong to ViDoRe, not the current 120-question course
benchmark. These tables preserve the original Phase I run and its metrics.

### Phase I numbers

Achieved by following the procedure from the [README](README.md#reproducing-the-committed-results).

Retrieval sanity check, top-5 over 215 English queries (127 of which have a
fully relevant page anywhere in the corpus). **Not a proposal metric**: it only
shows the retrievers work. This phase runs **BM25 only** -- it is the primary
textual configuration, it rebuilds on CPU in a minute, and it is the one
configuration in which all three arms exist; the two cached page runs stay as
the secondary configuration.

| retriever | hit@5 | mrr@5 | hit@5 full, of eligible |
| --------- | ----- | ----- | ----------------------- |
| bm25      | 0.893 | 0.739 | 0.772                   |
| colpali   | 0.967 | 0.879 | 0.858                   |
| nemotron  | 0.986 | 0.924 | 0.937                   |

Historical raw generation outputs over the shared ViDoRe BM25 top-5.
The row count includes abstentions; it is not the number of answered questions:

| arm          | output rows | abstentions | notes                                                                                              |
| ------------ | ------- | ----------- | -------------------------------------------------------------------------------------------------- |
| B1 classical | 215     | 0           | Ungated B1 baseline: 215 answered, full coverage (`B1_TAU = None`).                       |
| B2 plain RAG | 215     | 18          | 196 rows carry citations; 2 cite a passage number that was not in their prompt. Mean 3.65 s/query. |

The raw B1 baseline emits a sentence for every query. Evaluation separately
calibrates a threshold on the **retrieval top score**. `B1_TAU = None` disables
filtering when generating the raw rows; evaluation applies its calibrated
threshold afterward. Phase II likewise
calibrates its B1 top-score gate on the answered validation pool at targets
0.9, 0.8 and 0.7; see [the replay instructions](reproduction/README.md).

### The unified protocol: B1, B2 and G1 on one split

`python scripts/run_protocol.py` runs the decision protocol of proposal
section 4 over all three arms at once: one shared BM25 top-5 run, a
class-stratified calibration third and test two thirds at seed 42, thresholds
set so coverage matches B2's on the calibration split, 1,000-sample paired
bootstrap, Bonferroni over three arms. Full output in
`outputs/protocol_bm25.json`.

**Risk here is a proxy, not the proposal's primary metric.** ViDoRe grades
page relevance, not answer support, so "unsupported" means *no fully relevant
unit among the five retrieved*. The entailment judgment needs the 120
annotated items. Read every row below as a protocol rehearsal.

On the 143-item test split:

| arm                  | coverage | risk  | risk at matched coverage | AURC  | AUROC |
| -------------------- | -------- | ----- | ------------------------ | ----- | ----- |
| B2 plain RAG         | 0.902    | 0.527 | 0.527                    | --    | --    |
| B1 top score         | 0.972    | 0.576 | 0.581                    | 0.574 | 0.489 |
| G1 rank average      | 0.944    | 0.563 | 0.550                    | 0.529 | 0.582 |
| G1 relative gap only | 0.937    | 0.560 | 0.543                    | 0.451 | 0.649 |

Gate minus B2 at matched coverage: B1 +0.054 [+0.017, +0.094] (detectable),
G1 +0.024 [-0.016, +0.063], gap only +0.016 [-0.027, +0.067]. No gate beats
plain RAG's own refusals; B1's raw top score is detectably worse than them.

Three findings that survived both a 40/80 and a 72/143 split, k=5 and k=10,
and all three retrievers:

* **The component ordering is stable**: relative gap (AUROC 0.60-0.65) >
  equal-weight rank average (0.53-0.58) > raw top score (0.43-0.49). G1 as
  specified is *worse than its own best component*.
* **One of its three statistics is degenerate.** At k=5, 211 of 215 queries
  have all five scores above half the top score, so `n_above_half_top` feeds
  the average almost pure noise. At k=10 it reaches AUROC 0.464.
* **Single-split point estimates are not trustworthy at this size.** G1's
  AUROC moved from 0.448 to 0.582 on changing the split alone. Report the
  pooled risk-coverage curve, or cross-fit; one split is not enough.

How much data the threshold needs, measured rather than assumed (test two
thirds fixed, calibration redrawn 400 times):

| n_cal                     | tau (5-95%) | realized test coverage | coverage miss, median / p90 |
| ------------------------- | ----------- | ---------------------- | --------------------------- |
| 10                        | 0.200-0.402 | 0.678-1.000 (32 pp)    | 4 / 17 pp                   |
| 20                        | 0.200-0.367 | 0.804-1.000 (20 pp)    | 3 / 10 pp                   |
| 40                        | 0.208-0.342 | 0.853-1.000 (15 pp)    | 2 / 5 pp                    |
| 60                        | 0.222-0.317 | 0.895-1.000 (10 pp)    | 2 / 3 pp                    |
| 72, the calibration third | 0.278-0.345 | 0.825-0.972 (15 pp)    | 3 / 7 pp                    |

The last row redraws the whole split, because a size equal to the pool admits
one draw; it therefore includes the test split's own noise, which is what a
reader lives with. The proposal's 40 of 120 is the same one-third ratio, so
the split here scales its protocol rather than departing from it.

Two protocol consequences for week 5, both from the table above:

1. **Matching coverage to B2's measured value inherits B2's sampling noise.**
   B2 refuses 5.6 per cent of the calibration third and 9.8 per cent of the
   test two thirds -- same corpus, same model, pure sample size. Match to a
   fixed target instead.
2. **Report the risk-coverage curve as the primary comparison.** It needs no
   threshold at all, so no calibration split, and it sidesteps the power
   problem the proposal already concedes for an 80-item test.

### Tested environment

Python 3.11.2, Windows 11, CPU-only for everything above. Package versions:

```
pypdf==6.3.0
pyarrow==16.1.0
numpy==1.26.4
rank-bm25==0.2.2
torch==2.5.1+cu121
transformers==4.57.0
accelerate==1.11.0
huggingface-hub==0.35.3
```

`bitsandbytes` was unnecessary and therefore not installed.

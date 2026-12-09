## Context

The cached pilot covers original paper pages and embedded appendices. The repository has fixed manifests for the 10 development and 50 held-out papers. Applicability, evidence coverage, and experiment-level completeness are distinct decisions.

## Goals / Non-Goals

**Goals** include a reproducible pilot, a classical baseline with explicable matches, a lexical control for hybrid retrieval, and an unchanged generic-question condition. Real-paper classification quality requires frozen reference labels. The current input scope is the masked PDF cache.

## Decisions

- **S1 uses document structure and detail-specific evidence patterns.** Recognise numbered and singular limitation headings, look for a limitation of the current work, distinguish search from final settings, and expose attribution and instruction signals. Report conservative criterion decisions where exhaustive object coverage cannot be established.
- **S3 compares plain BM25 with hybrid retrieval.** Both conditions use the same passages and detail queries. Hybrid uses cosine similarity with a pinned MiniLM sentence encoder, reciprocal rank fusion, and immediate context within the same passage. Retrieve separately for each detail to preserve coverage. The BM25 and hybrid branches use the same rubric and output schema. The lexical control isolates the addition of semantic ranking.
- **S2 sees the full masked input and one generic question per criterion.** S3 receives the explicit rubric and retrieved passages. Use the same configured local model and generation limits for all LLM conditions. Log failed requests and invalid outputs without fabricating predictions.
- **Run by manifest.** Validate unique IDs, prevent known pilot papers from being designated as held out, and retain every sample role in the outputs. The pilot has no fixed size in the code. Require matching frozen labels for future real-paper performance claims.
- **Use controlled cases with known outcomes.** Check heading and content independently, search and no-search distinctions, and an evidence retrieval case with a lexical distractor. Keep controlled outcomes separate from unlabeled paper diagnostics.

## Risks / Trade-offs

- Heuristic PDF section boundaries can fail, and the cache excludes external materials. Keep source locators, input hashes, and the scope visible.
- MiniLM was trained for sentence similarity. Its value for the rubric is an empirical question. Retain BM25 and compare both using equal cutoffs. Cross-encoder reranking and GROBID can be tested after the initial diagnostics identify a need.
- LLM inference depends on local model availability. Retrieval and rule-based runs are independently executable.

## Literature review and evaluation design

The [methodology review](methodology-review.md) records precedents for S1 and S3, the limits of their published results, and the proposed comparisons for our corpus. S1 runs independently as a selective baseline. It retains positive detail cues when the criterion remains unresolved. S2 is the plain LLM condition. S3-BM25 is the primary grounded baseline and hybrid fusion is the retrieval ablation. S4 implements the full-paper rubric condition. Its comparison with S2 measures the combined effect of the rubric and evidence-output contract. Its comparison with S3-BM25 measures evidence selection and context size under the same rubric.

On frozen references, report evidence recall and classification separately. Use the same input scope and candidate pool across retrieval comparisons. Apply the pilot to debug and freeze the methods, then report main and enriched roles separately on the curated manifest.

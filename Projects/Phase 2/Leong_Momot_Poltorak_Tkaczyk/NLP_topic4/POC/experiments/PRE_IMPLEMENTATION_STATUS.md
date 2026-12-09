# Automated experiments before the pilot implementation

| Area | State at review | Source |
|---|---|---|
| Corpus | Ten prepared development papers. Seven were drawn from the venue-year sampling frame and three from an ACL 2023 D1=Yes frame. The final 60-paper list is being assembled. | [PoC manifest](../data/manifest.csv), [PoC README](../README.md) |
| Input preparation | Page-level PDF text, original page numbering, heuristic checklist masking, source PDF hashes, and corpus statistics exist. The cached scope is the paper and its embedded appendices. | [Preparation code](../scripts/prepare_documents.py), [preparation results](../results/preparation.json) |
| Existing retrieval | One BM25 query per criterion, at most three passages and one per page. These are navigation candidates, with no established retrieval recall. | [Preparation code](../scripts/prepare_documents.py) |
| Classical classifier (S1) | Heading and keyword rules were specified at a high level in the report. There was no implementation of a standalone classifier or experiment runner. | [Phase 2, Automated assessment](../../report/phase2.tex) |
| Plain LLM (S2) | A fixed LLM and one generic question per criterion were proposed. There were no recorded runs. | [Phase 2, Automated assessment](../../report/phase2.tex) |
| Evidence-grounded LLM (S3) | BM25 navigation was available. Rubric prompting, candidate-to-decision processing, controlled retrieval comparisons, and scoring were proposed. | [Phase 2](../../report/phase2.tex), [PoC summary](../results/summary.json) |
| Evidence about performance | The PoC records preparation and corpus statistics. The previous review checked specific heading and retrieval examples. There were no classifier performance numbers or held-out experiments. | [Pilot review](initial_evaluation_review.md), [PoC summary](../results/summary.json) |

This page records the starting point. The repository now has both manifests for the 10 development, 40 main, and 10 enriched papers. See the [current status](STATUS.md) for the implementation and run results.

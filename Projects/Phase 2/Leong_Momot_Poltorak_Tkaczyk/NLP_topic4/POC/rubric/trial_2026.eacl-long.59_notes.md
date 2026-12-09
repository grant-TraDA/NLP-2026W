# Trial evidence navigation: 2026.eacl-long.59

Status: **AI_ASSISTED_EVIDENCE / NOT HUMAN ANNOTATION**. Use codebook POC-0.1. No final content label is assigned here. These notes direct human inspection; they do not replace reading the assessment PDF. If a rater reads this before rating, record AI-assisted evidence use.

Paper: Ultra-Low-Dimensional Prompt Tuning via Random Projection. Source: [official paper](https://aclanthology.org/2026.eacl-long.59/). Inspected local input: `POC/data/assessment/2026.eacl-long.59/assessment.txt`, preserving original PDF pages. The source-mapping assistant previously inspected the separate checklist instrument. Consequently these notes are not a blinded automated-system evaluation. Checklist answers are not reproduced or used as content evidence.

## Page map and candidates

PDF page 1 is printed page 1284. Main text ends on PDF page 9, where references begin; references continue through page 13. Appendices start on page 14 and continue through page 20. Record page numbers explicitly.

| Criterion | Candidate locations and observations | Human decision still needed |
|---|---|---|
| L | Page 9, section 6: dedicated limitations discussion identifies untested larger model scales due to compute limits. | Check L-a and L-b separately; keep consequence field L-x descriptive. |
| D | Page 5, section 4.1: benchmark/component citations; page 7, section 4.2: reasoning datasets and Llama attribution. T5 attribution also appears on page 1; Bloomz citation appears on page 15. | Enumerate every central dataset/model and check references before marking all-object coverage. |
| E | Page 5, section 4.1: model and prompt/rank configurations. Page 14, A.2/A.3: training settings, validation checkpoint selection and reasoning-task decoding. Page 15, table 4: language-task split sizes. Page 16, B.3: additional model settings. | Distinguish reported configurations/checkpoint selection from an explicit hyperparameter-search procedure; verify each experiment family. |
| H | Sections 4.1–4.3 and appendices A/B describe benchmark-based computational evaluation; no new human study was identified in this assessment-text review. | Confirm applicability by reading the methods; search hits or their absence are insufficient. No participant-instruction link was identified. |

## Scope and unresolved checks

Save T1 judgments before consulting appendices: important E material is in T2, so a main-text-only decision may change after page 14. The paper links its implementation on page 1; that link alone does not make every repository file part of the evidence scope. A decisive external participant-instruction instrument was not identified, so there is currently no such download dependency to mark missing. If human review discovers one, log the link and access outcome; inaccessible decisive instructions lead to UNCLEAR rather than ABSENT.

The E row is deliberately an open question about coverage and search reporting. A list of tested ranks is not automatically a complete account of how all hyperparameters were selected. Similarly, citations visible for several datasets do not establish D completeness for the entire object list.

## Masking check

The extracted 20-page assessment text contains no embedded Responsible NLP Checklist heading. The separate declaration attachment stays outside the assessment bundle. This is a text-level check; the human coordinator should also inspect the assessment PDF and ensure no declaration excerpts have been added elsewhere.

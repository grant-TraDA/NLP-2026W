# `pilot_14` annotation provenance

These sheets (`annotation_sheet.csv`, `by_annotator/*.csv`, `adjudication.csv`) are a **non-blind, LLM-seeded, human-verified calibration set** used solely to refine rubric v2.0.0 during Phase 1/2.

- **Seed source:** Initial labels, evidence quotes, locations, and notes were pre-populated from `runs/2026-11-15_pilot_14_gemini-2.5-flash_rubric-v1.0.0/evaluations.csv` (which is why most `notes` entries in `m_iwaniuk` and `m_chodan` are 140-character prefixes of Gemini's `justification` field and why quotes match verbatim across paired sheets).
- **Human verification & adjudication:** Team members reviewed the parsed PDFs against these pre-populated sheets and recorded 5 label disagreements/corrections in `adjudication.csv` to refine rubric v2.0.0 boundary rules.
- **Limitations:** Because the sheets were seeded from LLM output rather than labelled independently from blank templates, `pilot_14` must **not** be used to report independent human inter-annotator agreement (Cohen's kappa) or unbiased evaluator validity. True blind, independent double annotation begins on `dev_70` and `test_140`.

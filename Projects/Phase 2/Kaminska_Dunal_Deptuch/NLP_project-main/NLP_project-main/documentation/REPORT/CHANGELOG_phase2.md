# Phase 2 revision: paragraph-by-paragraph change log

Source: `project-proposal.tex` (Phase 1) → `project-phase2-report.tex` (Phase 2).
Codes: **FB n** = item n of the supervisors' written review; **RR n** = "Required revisions" item; **FA n** = "Further actions" item; **Q n** = Q&A question n (numbering as in Appendix E, Q&A table); **REQ 2.x** = Phase 2 grading criterion. The same codes are in `% >>>` comments above each paragraph in the .tex.

## Main report

| # | Paragraph / element | Status | What changed | Feedback applied |
|---|---|---|---|---|
| 1 | Title | Revised | "Project Proposal" → "Phase 2 Report: Revised Proposal, Proof of Concept and EDA" | — (check that Phase 2 uses this template, see note at the end) |
| 2 | Author block | Kept | Supervisor Bartosz Maj; template credit line kept (mandatory) | FB 36 |
| 3 | Abstract | Revised | One dataset, human ground truth, five methods incl. detection-only, PoC mentioned | FB 25, 29, 30, 34 |
| 4 | Intro ¶1 (truncated-axis example) | Revised | Example now cited with Correll et al. 2020 | FB 16 |
| 5 | Intro ¶2 (goal + RQs) | Revised | RQ wording = fixed mid-term wording; RQ2 now "answer correctness" | FB 25, 14 |
| 6 | Hypotheses | Revised | H1 (question-aware > detection-only; absorbs old H2), H2 (predicted relevant → more flips), H3 (variation) | FB 34, FA 3 |
| 7 | Chart QA ¶ | Kept | Minor wording | FB 14, REQ 2.9 |
| 8 | Task-dependence ¶ (Bendeck, EncQA) | Revised | `\newcite` in running text; VLAT cited | FB 16, REQ 2.9 |
| 9 | Effects of misleading visualisations ¶ | Revised | Added Yang et al. 2021, Lauer & O'Brien 2020 | FB 16 |
| 10 | CHARTOM ¶ | Kept | — | FB 13 (reference cleaned in .bib) |
| 11 | Detecting flaws ¶ | Revised | Lo & Qu numbers tied to 27-chart Exp. 1 test set; Tonglet 2026a eval set placeholder | FB 4, 6 |
| 12 | Taxonomies ¶ | Kept | `\newcite` | REQ 2.9 |
| 13 | Benchmarks ¶ | Revised | Chen = test set; Mahbub 7/10 truncated; AttackViz drops per test split; states only AttackViz is used and why | FB 1, 2, 5 |
| 14 | **1.1 Revised state of the art** + Table `tab:sota-compact` | **New** | Compact comparable table in the body, dataset + split per number, PoC row, comparison point | REQ 2.5, FB 9, 10, 37, 40, RR 5 |
| 15 | Research gap ¶ | Revised | Gap = no paired affected/unaffected questions on the same chart; human-labelled pairs | FB 25, 32 |
| 16 | Concept + deliverables | Revised | Deliverable 2 now compares detection-only vs question-aware vs behavioural ensemble; Deliverable 1 marked TO COLLECT | FB 30, 34, RR 4 |
| 17 | Schedule pointer | Revised | Points to weekly plan | FB 28 |
| 18 | Approach intro ¶ | Revised | Labels fixed before runs; answer changes measured, never labels | FB 25, 33 |
| 19 | **Benchmark construction and ground truth** (item, label definition, guideline table, sources, annotators/size/schedule, agreement) | **New** | Full TO COLLECT specification | RR 1, FB 17, 18, 25, 32, 35, FA 1, Q 4, 6 |
| 20 | Experimental pipeline → **Methods** + Table `tab:methods` | Revised | Three prompting configs → five methods (M0 detection-only, M1–M3, M4 committee); control set; M2 false-annotation control | RR 4, 10, FB 27, 29, 30, 38, Q 1, 3, 11, 16, 18 |
| 21 | Figure 1 | Replaced | New design figure `images/pipeline_v2.png`, matches Table `tab:methods` | FB 27 |
| 22 | Evaluation metrics | Revised | Primary = macro-F1; pair accuracy; FPR; RQ2 = Cohen's κ; LLM judge validated vs humans; McNemar + Holm, bootstrap. **Removed:** General Accuracy (as relevance metric), Regression Rate, Deception Impact, Recovery Rate (undefined now that M1–M3 do not answer) | RR 3, FB 23, 24, 33, Q 5, 8, 15 |
| 23 | Datasets ¶ + Table `tab:dataset-status` | Revised | AttackViz only (HF, PlotQA); test-split class counts; TO COLLECT row; Misleading ChartQA & VisDeception kept as comparison rows with reasons | RR 6, FB 19, 20, 21, 22, REQ 2.2 |
| 24 | **2.1 EDA** (structure, applicability, selection, distributions, lengths, duplicates/leakage, comparison) | **New** | From the EDA work; numbers still to fill marked TBD | REQ 2.2, FB 21, 22, Q 7, 14, 17 |
| 25 | **3 Experiment plan** (models, baselines/method classes incl. B1/B2, settings table, sample size, what we measure) | **New** | Open-weight models named, closed model rejected with justification; B2 = question-only logistic regression (non-neural class) | REQ 2.3, RR 8, FB 26, Q 7, 9, 10, 13, 17 |
| 26 | **4 Proof of concept** + Table `tab:poc` | **New** | Structure and result table; values TBD | REQ 2.1 |
| 27 | **5 Runtime and memory** + Table `tab:runtime` | **New** | Measured per-run cost; training = none | REQ 2.7 |
| 28 | **6 Repository and reproduction** | **New** | README contents and exact commands | REQ 2.6 |
| 29 | **7 Limitations and next steps** | **New** | Circularity, positive-only labels, PlotQA only, negative result, DePlot as future work | Q 11, 12, 18, 19, FB 16 |
| 30 | Data statement | Revised | AttackViz only; personal data per source; derived data released under GPLv3; MCQA not redistributed | RR 6, FB 20, 31 |
| 31 | Contribution table | Revised | Phase 2 tasks and hours (TBD), total hours | REQ 2.8 |
| 32 | LLM-use declaration | Revised | Adds Phase 2 use of Claude; states what was checked by hand | FB 13, FA 4 |
| 33 | Bibliography call | Revised | `\nocite{*}` removed: only cited works are listed | FB 16, REQ 2.9 |

## Appendices

| File / part | Status | What changed | Feedback applied |
|---|---|---|---|
| `literature_review_appendix.tex` – abbreviations | Revised | Added α, C→W notation, CI, CoT, EDA, HF, HMI, IQR, κ, MCC, MPO, M0–M4, ω, PoC, TBD | FB 11 |
| – Table 1 row 1 (Chen) | Revised | Test set (~30%) | FB 2 |
| – row 2 (Mahbub) | Revised | Truncated 7/10, continuous encodings 9/10 | FB 1 |
| – row 3 (Tonglet 2026a) | Revised | Evaluation set placeholder | FB 4 |
| – row 4 (CHARTOM) | Revised | HMI, MAE spelled out | FB 11 |
| – row 5 (Lo & Qu) | Revised | Experiment 1 test set (27 charts) | FB 6 |
| – row 8 (Ortiz-Barajas) | Revised | Test splits named; 16 open + 3 closed models | FB 5, 8 |
| – new rows 19–22 (Hong, Correll, Yang, Lauer & O'Brien) | New | Key results TBD | FB 16, REQ 2.5 |
| – Work plan | Replaced | Weekly rows to 13 Jan 2027; old "Expected deliverables" paragraph removed | FB 28 |
| `phase2_appendix.tex` – D Prompt templates | New | Draft prompts M0–M3, QA, judge | REQ 2.3, 2.6 |
| – E Rebuttal | New | All review items 1–40 + FA2, FA4, and all 20 Q&A questions, each Fixed/Rejected/Deferred with location | REQ 2.4 |
| `literature_review_references_COMPLETE.bib` | Revised | Ortiz-Barajas DOI fixed (`v1/` missing); Bharti version field; new: Correll, Yang, Lauer & O'Brien, DePlot, Qwen2.5-VL, InternVL3, Kimi-VL, Gemma 3, Cohen, McNemar, Holm. Preprint-only: 5 of 31 (16%) | FB 12, 13, 16, REQ 2.9 |

## Changes beyond the earlier concept doc (please confirm)

- **B2 baseline** (logistic regression on question type + misleader type, grouped 5-fold CV) added so that 2.3 sees a non-neural method class and Q7 gets a question-only baseline. It costs no model runs; delete if unwanted.
- Answer-outcome notation changed from CC/CI/IC/II to **C→C, C→W, W→C, W→W**, because "CI" also means confidence interval.
- **amsmath not loaded** (it clashed with the author block in the test build); the one formula uses `\mathbf{1}`.

## Before submission

1. Fill every red `[TBD: …]` (92) and the 4 `\todo` notes. Search for "TBD" and "todo".
2. Verify: Tonglet 2026a evaluation set; AttackViz committee split for 63.4/84.3/53.0/13.2; Kimi-VL checkpoint used by AttackViz; HMI expansion; PlotQA data sources; metadata of all new .bib entries.
3. Confirm the Phase 2 template: the editorial tips name templates for Phase 1 and Phase 3 only (wrong template = −5 points).
4. Compile in Overleaf with the real `acl2015.sty` / `acl.bst` and check page count.

## PoC update (1 Dec 2026, after the full PoC run)

| Paragraph / element | Status | What changed |
|---|---|---|
| Preamble | New | `\poc{key}` / `\pocinput{...}` macros; numbers, tables and figures from `poc/` (written by `code/poc_pipeline/export_latex.py` from `results/poc/full`) |
| Abstract | Revised | PoC on 68 items / 136 questions with headline macro-F1 |
| SOTA table, last row | Filled | Macro-F1 M3 / M4; committee QA accuracy on relevant questions, clean and misleading chart |
| 3.1 Models + Table `tab:models` | Revised | 4-bit AWQ checkpoints (Kimi fp16 + CPU offload), Phi-4 judge instead of Gemma 3 (fp16 refused, T4 has no bf16); new refs Phi-4, AWQ, vLLM |
| Table `tab:settings` | Filled | Max tokens, image resolution, context lengths, seeds, vLLM 0.34.0 |
| 4 Proof of concept | Rewritten | Scope and deviations; RQ1 table + figure, McNemar table, detection vs relevance, RQ2 κ table, committee QA table, grading check incl. judge leniency and deterministic-grade sensitivity, question form, example item figure |
| 5 Runtime and memory | Rewritten | Measured table (load, generation, s/call, tokens, VRAM per model and method); hardware and library versions |
| 6 Repository | Rewritten | Real URL, branch, tag and commands |
| 7 Limitations | Revised | PoC deviations (smoke-run prompt check, 4-bit committee, no control set / repeat / B2–B3) |
| Appendix D prompts | Revised | Frozen prompts of tag `poc-prompts-v1` instead of drafts |
| Appendix G | New | PoC results by misleader and question type, M0 detection by misleader, two figures |
| Table `tab:guideline` caption | Fixed | `\protect\cite` (fragile command in a caption broke compilation) |


## Condensation and finalisation (2 Dec 2026)

| Where | Change | Note |
|---|---|---|
| Main text | Condensed | 14 → 9 pages; literature in one "Related work" paragraph; gap merged into concept; "What we measure" merged into settings; repeated points (control set, B3 wording leak, circularity, PoC deviations) kept once |
| Main → appendices F/G | Moved | `tab:eda-composition`, `tab:eda-rel-irr`, `tab:poc-mcnemar`, `fig:poc-example`; `fig:poc-f1` dropped (duplicates Table 6) |
| 10 Contribution | Filled | Tasks and hours from the team log and git history |
| Appendix B | Filled | HMI expansion; Tonglet eval set; Hong, Correll, Yang, Lauer rows; EncQA n = 2,250 |
| Appendix C | Rewritten | Week-by-week plan; 500 items by 21.12.2026 (dataset table aligned) |
| Appendix E | Verified | All blue changes checked; items 7, 8, 11, 12, 16–18, 20, 21, 25, 31, 35, Q1, Q14 corrected to match the condensed text; `\showchangesfalse` |

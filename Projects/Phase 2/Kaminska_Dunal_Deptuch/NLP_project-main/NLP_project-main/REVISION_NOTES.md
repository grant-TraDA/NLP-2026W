# Phase 2 revision notes

Branch `phase2-final`, tag `phase2-submission`. Every number below is copied from `documentation/REPORT/generated/results_macros.tex`
(written by `code/poc_pipeline/export_latex.py`); nothing here is typed by hand into the report.

## Headline results (AttackViz test split, PoC: 68 items, 136 questions, deterministic grader)

| method | macro-F1 [95% CI] |
|---|---|
| M3 defect-menu CoT (best single-model prompt) | 0.64 [0.57, 0.72] |
| M4 committee (sees the original chart) | 0.76 [0.69, 0.82] |
| B2 metadata logistic regression | 0.56 [0.48, 0.63] |
| Q-rule: relevant iff the question ends with PlotQA's detached " ?" | 0.78 [0.71, 0.85] |
| Q-text LR (character 1-4-grams of the question) | 0.76 [0.68, 0.82] |
| Q-text LR on normalised questions | 0.74 [0.67, 0.81] |
| M2-T: M2 prompt without the image | 0.45 [0.38, 0.52] |
| M2-wrong: M2 with a wrong misleader | 0.54 |

- The question form alone separates the PoC labels better than any prompt (Q-rule 0.78 > M4 0.76 > M3 0.64), and the
  normalised Q-text LR still reaches 0.74; 15% of irrelevant but 0% of relevant questions have text answers. The full
  annotation set is normalised before Phase 3 (deferred, Table 16 of the report).
- Prespecified family (Holm over six): all contrasts except M3-B2 significant; M1-M0 is significant but negative.
- Exploratory family (added at the revision, Holm over four): M3-M0 and M3-TP significant (M3 passes levels 1-2);
  M2-M0 (Holm p = 0.057) and M2-TP (0.085) not significant.
- M3 is above B2 but not significantly (Holm p = 0.069): no prompt passes success level 3. M2 beats M2-T.
- A repeated greedy committee run reproduced all 816 answers; rubric vs Phi-4 judge: 95.5% agreement, kappa = 0.89.

## Checks (4 December 2026)

- PDF: the main text (Sections 1-10, including the contribution table) ends on page 10; References start on page 11.
- No undefined references or citations, no `TODO`/`TBD`/`??` in the PDF.
- `phase2_extra/check_abbrev.py`: 0 abbreviations missing, 0 unused entries. `pytest`: 35 passed.
- Fresh clone of tag `phase2-submission` + new venv, following `code/README.md` only: `reproduce_table6.py` printed
  Table 6 and `identical ... yes` (exit 0); the full level-A commands left `git status` empty (byte-identical).
- Every rebuttal row resolves to a location in the PDF (table below).

## Still open for the team

- The repository is private (GitHub API returns 404): make it public or give the graders access before submission;
  push branch `phase2-final` and tag `phase2-submission`.
- Deferred items with owners and dates: Table 16 of the report (relevance agreement and adjudication, grader
  validation, human confirmation of the chart audit, phrasing normalisation, independent subset, model outside the
  committee, M1+menu ablation).
- Submission folder name: `Kaminska_Dunal_Deptuch`.

## Commit history note (4 December 2026)

Commit messages on `phase2-revision` and `phase2-final` (everything after `main`) were rewritten to remove
co-author trailers; authors, dates and file contents are unchanged, but the commit hashes changed. The run manifests
of `results/phase2_extra/run/` record the commit they were run from as `661757f` (with uncommitted changes); after the
rewrite this commit is `d9879af`, tag `poc-prompts-v2`, with an identical file tree. `main` and the PoC run manifests
(`bc9c292`) are unchanged.

## Rebuttal rows → PDF locations

Generated from the LaTeX .aux file of the final build (every cited label resolves).

### Review (Table 14)

| row | source in the feedback | cited locations (PDF page) | all resolve | content checked |
|---|---|---|---|---|
| 1 (RR5) | 1.1, p.~1; RR5, p.~5 | Table 10 (p. 16); Table 1 (p. 3) | yes | yes |
| 2 (RR5) | 1.1, pp.~1--2; RR5, p.~5 | Table 10 (p. 16); Table 1 (p. 3) | yes | yes |
| 3 (RR5) | 1.1, p.~2 | Table 1 (p. 3); Appendix B (p. 16) | yes | yes |
| 4 (RR5) | 1.1, p.~2; RR5, p.~5 | Table 10 (p. 16); Table 1 (p. 3) | yes | yes |
| 5 (RR5) | 1.1, p.~2; RR5, p.~5 | Table 10 (p. 16); Table 1 (p. 3) | yes | yes |
| 6 (RR5) | 1.1, p.~2; RR5, p.~5 | Table 10 (p. 16); Table 1 (p. 3) | yes | yes |
| 7 (RR5) | 1.1, p.~2; RR5, p.~5 | Table 12 (p. 19) | yes | yes |
| 8 (RR5) | 1.1, p.~2; RR5, p.~5 | Table 10 (p. 16) | yes | yes |
| 9, 10, 37 (RR5) | 1.1, p.~2; RR5, RR11, p.~5 | Table 1 (p. 3); Section 1.1 (p. 2) | yes | yes |
| 11 (RR9) | 1.4, p.~3; RR9, p.~5 | Appendix A (p. 14); Table 10 (p. 16); Section 2.2 (p. 3); Table 4 (p. 7); Section 1 (p. 1); Table 1 (p. 3); Section 4.1 (p. 6); Section 6 (p. 8) | yes | yes |
| 12 (RR9) | 1.4, p.~3; RR9, p.~5 | — | yes | yes |
| 13 (RR9) | 1.4, pp.~3--4; Formal, p.~6 | Section 10 (p. 10) | yes | yes |
| 14 | 1.4, p.~4 | — | yes | yes |
| 15 | 1.4, p.~4 | — | yes | yes |
| 16 | Literature, p.~7 | Section 1 (p. 1); Appendix B (p. 16) | yes | yes |
| 17 (RR1, FA1) | 1.2, p.~2; RR1, pp.~4--5; FA1, p.~5; Topic, p.~6 | Table 4 (p. 7); Section 2.1 (p. 2); Table 2 (p. 4) | yes | yes |
| 18 (RR1) | 1.2, p.~2; RR1, p.~5 | Section 2.1 (p. 2); Section 3.1 (p. 6); Table 13 (p. 21) | yes | yes |
| 19 (RR7) | 1.2, p.~2; 1.5, p.~4; RR7, p.~5 | Section 3 (p. 6); Section 9 (p. 10) | yes | yes |
| 20 (RR6) | 1.2, p.~2; 1.5, p.~4; RR6, p.~5 | Section 3 (p. 6); Section 9 (p. 10) | yes | yes |
| 21 (RR6) | 1.2, p.~2; RR6, p.~5 | Table 4 (p. 7); Table 17 (p. 30); Section 3.1 (p. 6) | yes | yes |
| 22 | 1.2, pp.~2--3 | Section 3.1 (p. 6) | yes | yes |
| 23 (RR3, FA3) | 1.3, p.~3; RR3, FA3, p.~5 | Section 2.3 (p. 4) | yes | yes |
| 24 (RR3) | 1.3, p.~3; RR3, p.~5 | Section 2.3 (p. 4) | yes | yes |
| 25 (RR2, FA1) | 1.3, p.~3; RR2, FA1, p.~5 | Section 2.1 (p. 2) | yes | yes |
| 26 (RR8) | 1.3, p.~3; RR8, p.~5 | Section 4.1 (p. 6); Section 6 (p. 8) | yes | yes |
| 27 | 1.3, p.~3 | Figure 1 (p. 5); Table 3 (p. 5) | yes | yes |
| 28 (RR8) | 1.3, p.~3; RR8, p.~5 | Table 13 (p. 21) | yes | yes |
| 29, 30, 38 (RR4, RR10) | 1.3, p.~3; expert note, p.~4; RR4, RR10, p.~5; Topic, p.~6 | Section 2.2 (p. 3); Table 3 (p. 5); Section 5 (p. 7); Section 2.3 (p. 4) | yes | yes |
| 31 (RR6) | 1.5, p.~4; RR6, p.~5 | Section 9 (p. 10) | yes | yes |
| 32 | RQ-a, p.~6 | Section 2.1 (p. 2) | yes | yes |
| 33 | RQ-b, p.~6 | Section 5 (p. 7); Table 31 (p. 37); Table 13 (p. 21); Table 30 (p. 37) | yes | yes |
| 34 | 1.3, p.~3 | Section 5 (p. 7); Section 2.3 (p. 4); Section 2.1 (p. 2); Section 2.2 (p. 3); Table 7 (p. 9) | yes | yes |
| 35 (FA1) | Additional evidence, p.~6; FA1, p.~5 | Section 2.1 (p. 2); Section 3.1 (p. 6); Table 24 (p. 33); Table 13 (p. 21) | yes | yes |
| 36 | Topic, p.~6 | — | yes | yes |
| 40 | Topic, p.~6 | Section 1.1 (p. 2); Table 1 (p. 3) | yes | yes |
| FA2 | FA2, p.~5 | Section 10 (p. 10); Table 1 (p. 3) | yes | yes |
| FA3 | FA3, p.~5 | Section 2.3 (p. 4); Section 4.3 (p. 7) | yes | yes |
| FA4 | FA4, p.~5 | Section 10 (p. 10) | yes | yes |

### Q&A (Table 15)

| row | decision | cited locations (PDF page) | all resolve | content checked |
|---|---|---|---|---|
| 1 | Fixed | Section 5 (p. 7); Table 7 (p. 9); Table 34 (p. 38) | yes | yes |
| 2 | Fixed | Table 38 (p. 39); Appendix G (p. 36) | yes | yes |
| 3 | Fixed | Section 2.3 (p. 4); Section 2.1 (p. 2) | yes | yes |
| 4 | Fixed | Section 3.1 (p. 6) | yes | yes |
| 5 | Fixed; earlier answer withdrawn | Section 2.3 (p. 4); Section 4.2 (p. 7); Table 6 (p. 9) | yes | yes |
| 6 | Rejected (superseded) | Section 2.1 (p. 2) | yes | yes |
| 7 | Fixed (baselines run); Deferred (phrasing normalisation of the full annotation set, 15--21 Dec) | Section 4.2 (p. 7); Table 6 (p. 9); Section 5 (p. 7); Section 8 (p. 9); Table 25 (p. 35); Section 2.1 (p. 2); Table 16 (p. 28) | yes | yes |
| 8 | Fixed | Section 2.3 (p. 4) | yes | yes |
| 9 | Fixed; earlier answer corrected | Section 4.1 (p. 6); Table 14 (p. 24) | yes | yes |
| 10 | Rejected (superseded) | Section 4.1 (p. 6) | yes | yes |
| 11 | Fixed (mitigated, not removed) | Section 8 (p. 9) | yes | yes |
| 12 | Rejected | Section 8 (p. 9) | yes | yes |
| 13 | Fixed | Section 5 (p. 7); Table 32 (p. 37) | yes | yes |
| 14 | Fixed; earlier answer corrected | Section 3.1 (p. 6) | yes | yes |
| 15 | Fixed | Table 35 (p. 38); Section 2.2 (p. 3); Section 2.3 (p. 4) | yes | yes |
| 16 | Fixed | Section 2.2 (p. 3); Table 7 (p. 9) | yes | yes |
| 17 | Fixed | Section 3.1 (p. 6); Section 4.3 (p. 7) | yes | yes |
| 18 | Fixed (mitigated, not removed) | Table 29 (p. 36); Section 2.3 (p. 4); Section 8 (p. 9) | yes | yes |
| 19 | Fixed | Section 2.3 (p. 4); Section 5 (p. 7); Section 8 (p. 9) | yes | yes |
| 20 | Fixed | Section 5 (p. 7) | yes | yes |

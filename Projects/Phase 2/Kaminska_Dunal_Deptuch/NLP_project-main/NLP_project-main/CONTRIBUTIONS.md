# Contributions and repository history

Maps each Phase 2 deliverable to its paths and commits (`git log`, branches `phase2-revision` and `phase2-final`, tag `phase2-submission`). Hours per author are
in Table 9 of the report (`documentation/REPORT/project-phase2-report.tex`, Section 10); this file does not change them.
Git authors `kaminskaz` and `Zofia Kamińska` are the same person; `DeptuchMateusz` is Mateusz Deptuch.
Work done outside git (annotation in the offline HTML tool, report writing on Overleaf, the presentation) shows up only
through the files it produced, committed by one team member.

| deliverable | paths | commits | git author |
|---|---|---|---|
| Phase 1 report and repository setup | `documentation/`, `README.md` | `cd3c23c`–`30a6070` (27–28 Oct) | Zofia Kamińska, Mateusz Deptuch |
| EDA, subset selection, annotation tool and merge | `code/attackviz_hf/`, `data/hf_out_labeled/subset/` | `e47383f` (30 Nov) | kaminskaz |
| Annotation exports (three annotators) and the frozen PoC item file | `data/annotation_results/`, `data/poc_qa/` | `e47383f` (30 Nov) | kaminskaz (annotation by all three authors) |
| PoC pipeline (M0–M4, judge, grading, analysis, Kaggle runner) | `code/poc_pipeline/` | `bc9c292` (1 Dec) | DeptuchMateusz |
| PoC GPU run and smoke runs | `results/poc/full/`, `results/poc/smoke*/` | `2c5f94b` (1 Dec) | DeptuchMateusz |
| Phase 2 report: PoC, runtime and reproduction sections | `documentation/REPORT/` | `9ecf615`, `efb8fe3` (1–2 Dec) | DeptuchMateusz |
| Phase 2 report: other sections, EDA tables, rebuttal | `documentation/REPORT/`, `documentation/REPORT/eda/` | `2a4c689`, `b2ffd66` (2 Dec) | kaminskaz |
| Repository cleanup | — | `0964f68`, `0504576` (2 Dec) | kaminskaz |
| EDA generator and full EDA outputs (report Section 3.1, Appendix F) | `code/attackviz_hf/eda_phase2.py`, `data/eda_phase2/` (copied to `documentation/REPORT/eda/`) | `eabf7fd` (2 Dec, on `main`; merged into `phase2-revision` in `5e6a264`) | kaminskaz |
| Revision: chart audit, reconciliation, deterministic regrade, baselines B1, B2, statistics, extra Kaggle runs | `code/poc_pipeline/`, `results/poc/full_regrade/`, `results/phase2_extra/` | `f90d418`–`5d2d7d1`, outputs of the second Kaggle session `45306a6`–`0b5f496` (2 Dec) | DeptuchMateusz (with Claude Code) |
| Revision: generated tables and numbers, report edits C1–C9, README | `code/poc_pipeline/export_latex.py`, `documentation/REPORT/`, `README.md`, `code/README.md` | `6453485`–HEAD (2 Dec) | DeptuchMateusz (with Claude Code) |
| Final revision: question-form baselines (Q-rule, Q-text LR), exploratory contrasts, per-model flip table, training cost, Figure 5, rebuttal Source column and deferred items, `reproduce_table6.py`, README sections | `code/poc_pipeline/`, `results/poc/full_regrade/`, `documentation/REPORT/`, `README.md`, `code/README.md` | `5d3dea4`–HEAD (4 Dec, branch `phase2-final`) | DeptuchMateusz (directing Claude Code); results and report checked by all three authors |

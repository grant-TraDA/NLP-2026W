# NLP_project — When Does a Bad Chart Actually Mislead?

Can a multimodal LLM tell *which* questions about a misleading chart are affected by its visual flaw?
We pair each AttackViz misleading chart with one question its flaw affects and one it does not (human-labelled),
and compare a question-blind flaw detector, three prompting strategies, a three-model committee and classical baselines.

## Repository map
| path | contents |
|---|---|
| `code/attackviz_hf/` | AttackViz download, EDA, balanced item selection, annotation tool and merging |
| `code/poc_pipeline/` | **proof of concept**: methods M0–M4, LLM judge, grading, metrics, Kaggle GPU runner |
| `data/hf_out_labeled/subset/` | selected items and chart images (original + misleading) |
| `data/poc_qa/poc_qa.csv` | the frozen, human-verified PoC set: 68 items, 136 questions |
| `results/poc/full/` | the PoC run as first reported (judge grading; read-only) |
| `results/poc/full_regrade/` | the same outputs graded deterministically (primary): metrics, figures, [`REPORT.md`](results/poc/full_regrade/REPORT.md) |
| `results/phase2_extra/` | chart audit, reconciliation, controls and repeated committee run |
| `documentation/REPORT/` | Phase 2 report (LaTeX); `generated/` holds every table and number, written by `export_latex.py` |
| `documentation/` | reports and literature |

## Proof of concept (PoC) and Phase 2 revision
**Start here: [`code/README.md` → Reproduce one result on a CPU in about 5 minutes](code/README.md#reproduce-one-result-on-a-cpu-in-about-5-minutes)**
(requirements, exact commands, expected output, runtime, hardware; also the Kaggle GPU runs and the data sources).
The Phase 2 submission is the annotated tag `phase2-submission`. In short, from the repository root:
```bash
git checkout phase2-submission
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r code/poc_pipeline/requirements-cpu.txt
cd code/poc_pipeline && python reproduce_table6.py      # recomputes Table 6 in under 30 s and checks it
```
Relevance results, AttackViz test split, PoC (68 items, 136 questions; deterministic grading; Table 6 of the report):

| method | macro-F1 [95% CI] | pair accuracy |
|---|---|---|
| M0 detection-only (question-blind) | 0.50 [0.49, 0.50] | 0.00 |
| M1 plain prompt | 0.41 [0.35, 0.47] | 0.07 |
| M2 defect-aware prompt | 0.58 [0.51, 0.65] | 0.26 |
| M3 structured defect-menu CoT prompt | 0.64 [0.57, 0.72] | 0.37 |
| M2-T: M2 prompt without the image (text only) | 0.45 [0.38, 0.52] | 0.13 |
| M4 committee vote (sees the original chart) | 0.76 [0.69, 0.82] | 0.44 |
| B2 metadata logistic regression | 0.56 [0.48, 0.63] | 0.26 |
| Q-rule: relevant iff the question ends with PlotQA's detached " ?" | 0.78 [0.71, 0.85] | 0.60 |
| Q-text LR: character n-grams of the question only | 0.76 [0.68, 0.82] | 0.56 |
| Q-text LR on normalised questions | 0.74 [0.67, 0.81] | 0.53 |

Controls (Table 7): on the original charts, where the target misleader is absent, M1–M3 still call 4%, 22% and 49% of questions relevant;
M2 with a wrong misleader (M2-wrong) reaches macro-F1 0.54. A repeated committee run reproduced all 816 answers.
The question-form baselines show that on the PoC the wording of a question alone predicts its label better than any
prompt, so the full annotation set will be normalised in phrasing before Phase 3.

## Data preparation (before the PoC)
EDA, item selection and annotation: see [`code/README.md`](code/README.md), sections *Run* and *Annotation*.

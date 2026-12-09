# From guidelines to practice: Do NLP papers follow reporting requirements?

NAACL team (Aguilar, Abbadessa, Bernard). NLP course, Warsaw University of
Technology, winter 2026/27. Supervisor: Filip Kucia.

We measure whether published NAACL papers contain the reporting elements that
ACL venues ask for: Limitations section, Ethics statement, code/data availability,
compute budget, Responsible NLP Checklist. We also study how this changes over time.
This repository contains the **proof of concept**: a rule-based baseline run
on a random sample of 120 real papers.

**→ Full explanation (pipeline, every rule, results, errors): [docs/POC.md](docs/POC.md)**

![Share of NAACL papers containing each reporting element](outputs/compliance_by_year.png)

## Run

```bash
pip install -r requirements.txt
python -m poc.run                  # 30 main-conference papers per edition, seed 42
python -m poc.run --findings       # + 30 Findings papers per edition (2022, 2024, 2025)
python -m poc.run --n 1000         # all papers (about 2,200 PDFs, about 4 GB)
python -m poc.run --n 50 --seed 7  # other sample size or seed

# Evaluation data workflow: prepare all papers, then draw the annotation sample
python -m poc.data_preparation.prepare  # download + extract all configured papers
python -m poc.data_preparation.split    # 150-paper annotation sample, 2 annotators each
python -m poc.data_preparation.make_workbook  # Excel with one sheet per annotator

# Exploratory Data Analysis
python -m poc.eda --papers eda/papers.csv --gold eda/gold.csv --splits eda/splits.csv --out outputs/eda
```

Python 3.10 or later. The first run downloads the Anthology metadata (pinned commit) and about 220 MB of
PDFs into `data/` (not versioned) and takes about 1.5 min. Later runs reuse the cache and take seconds.
Results are written to `outputs/`. `prepare` with no arguments prepares the full main-conference
population (about 2,200 PDFs, about 4 GB); the `poc.run` commands only prepare their sample.

## Key findings (n = 30 per edition)

- **Limitations section:** 2–5 papers out of 30 in 2021–2022, then 28–30 out of 30 in 2024–2025.
- **Ethics, code and compute:** no clear trend at this sample size (95% CI about ±17 points).
- **Responsible NLP Checklist:** found in none of the 120 published PDFs, so it is not measurable from the paper text.
- **Rule errors:** some errors need an understanding of context, for example dataset hours read as GPU hours, or the authors' code vs. a cited tool. This motivates the LLM judge in Phase 2.

## Repository

```
poc/            pipeline (anthology, rules, report, run)
poc/data_preparation/  config, download, extract, prepare.py (all papers), split.py (150-paper sample)
outputs/        results of the last run (CSV, chart, summary, error analysis)
annotation/     manual-annotation sample (150 papers, two annotators each)
docs/POC.md     detailed explanation of the PoC
docs/phase2_structure.md   proposed structure for Phase 2
data/           downloaded XML, PDFs, extracted text (git-ignored, re-created on run)
```

Papers come from the [ACL Anthology](https://aclanthology.org) (CC BY 4.0).

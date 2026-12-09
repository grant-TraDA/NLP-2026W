# Phase 2: proposed repository structure (deadline 2 Dec)

```
NPL/
├── poc/                       # current rule baseline (kept as the "rules" annotator)
├── compliance/                # Phase 2 package (poc/ code moves here progressively)
│   ├── data/
│   │   ├── anthology.py       # population + stratified sampling (from poc/)
│   │   ├── download.py
│   │   └── extract/           # base.py (Extractor protocol), pypdf.py, docling.py
│   ├── sections.py            # locate Limitations / Ethics / appendix / footnotes from Docling headings
│   ├── rubric/
│   │   ├── guidelines/        # archived CfP / author guidelines per edition (Wayback URLs + snapshot date + quote)
│   │   ├── naacl_2021.yaml    # one rubric per edition: items, status (required / recommended / absent), source
│   │   ├── naacl_2022.yaml
│   │   ├── naacl_2024.yaml
│   │   └── naacl_2025.yaml
│   ├── annotators/
│   │   ├── base.py            # Annotator.label(paper, item) -> {score 0/1/2, evidence, rationale}
│   │   ├── rules.py           # wraps poc/rules.py
│   │   └── llm_judge.py       # few-shot + CoT, JSON output, cached responses
│   ├── prompts/
│   │   ├── item_definitions.yaml   # codebook: one definition per item and per score level
│   │   ├── fewshot/               # 2-3 gold examples per item (taken from the dev split)
│   │   └── judge.jinja            # system + item definition + examples + relevant sections
│   ├── eval/
│   │   ├── metrics.py         # P/R/F1 (per item, macro; binary >=1 and 3-class), confusion matrices
│   │   ├── agreement.py       # Krippendorff alpha (ordinal): humans only vs humans + LLM (+ rules)
│   │   └── bootstrap.py       # CIs per year, before/after tests for H1, DiD-style contrast for H2
│   └── analysis/              # per-year/per-item rates, policy markers, comparison with ACL/EMNLP teams
├── annotation/
│   ├── sample_validation.csv  # ~150 papers, stratified by year x track (x long/short), fixed seed
│   ├── guidelines.md          # annotator manual (= codebook + edge cases: subsection, combined heading...)
│   ├── raw/{aguilar,abbadessa,bernard}.csv   # independent labels, >= 2 annotators per paper
│   └── adjudicated.csv        # consensus after discussion = gold
├── configs/                   # run configs (model, temperature 0, sample, seed)
├── scripts/                   # run_judge.py, run_eval.py, make_figures.py
├── tests/                     # unit tests for rules + sampling determinism + rubric loading
├── outputs/                   # CSV, figures, eval reports (versioned per run id)
├── notebooks/eda.ipynb        # EDA required for Phase 2
├── requirements.txt / README.md / Makefile
```

## Key decisions to make as a team
1. **Dimension 5 (Responsible NLP Checklist)** is not in the published PDFs. Options:
   (a) drop it, (b) measure "checklist items reflected in the paper" (e.g. risks
   discussed, licences cited, compute reported), (c) find another source (not available for NAACL).
2. **Validation split:** ~150 papers = ~37 per edition (main) or ~21 per year x track with Findings.
   Hold out ~20 papers as dev (few-shot + prompt tuning), evaluate on the other ~130.
3. **Unit of judgment:** one LLM call per (paper, item) with only the relevant
   sections (cheaper, more auditable) vs. one call per paper with all items.
4. **Metrics:** report the rule baseline and the LLM judge on the same gold set.
   Compute alpha (ordinal) for humans only, humans + LLM, and humans + rules, as in Thaepprasit et al. (2026).

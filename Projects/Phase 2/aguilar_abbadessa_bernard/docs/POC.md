# Proof of concept: rule-based baseline

**Project:** *From guidelines to practice: Do NLP papers follow reporting requirements?*
NLP course, Warsaw University of Technology, winter 2026/27.
**Team:** Aguilar, Abbadessa, Bernard (NAACL). **Supervisor:** Filip Kucia.

This page explains what the PoC does, how every score is decided, what it found
on real data, and where it fails. Run it with `python -m poc.run` (see the [README](../README.md)).

---

## 1. Research question

ACL-family venues keep adding reporting rules: a Limitations section, an Ethics
statement, code and data availability, compute reporting, the Responsible NLP
Checklist. We measure whether **published NAACL papers** actually follow them,
using the paper text rather than authors' self-reports.

Two hypotheses:

- **H1.** Compliance with a requirement increases after the venue introduces it.
  *Test:* compare editions before and after the introduction date of each requirement.
- **H2.** After 2022, compliance rises more for **newly introduced** requirements
  than for requirements whose rules did **not** change.
  *Why:* new rules and ChatGPT (Nov 2022) arrive at the same time, so a rise after
  2022 could come from either. If only the requirements that changed go up, the
  policy is the likely cause. If everything goes up together, a general shift of
  the field is more likely. This is a difference-in-differences argument.

> **Status.** The PoC measures whether each element is **present**. Turning
> presence into **compliance** needs the per-edition rubric (which requirement was
> mandatory, recommended or absent in each edition), built from archived author
> guidelines. That rubric is Phase 2 work, so H1 and H2 are not tested yet.

---

## 2. Data

### NAACL editions (checked on the ACL Anthology)

NAACL was **not held in 2020, 2023 or 2026**. In the 2020–2026 window, only
4 editions exist.

| Year | Main (long + short) | Findings |
|---|---:|---:|
| 2021 | 477 | – (no Findings volume) |
| 2022 | 442 | 209 |
| 2024 | 562 (487 + 75) | 296 |
| 2025 | 718 (637 + 81) | 475 |
| **Total** | **2,199** | **980** |

- "Main" = long and short papers. Demos, industry, SRW, tutorials and front matter are excluded.
- Earlier editions exist and can be added for a longer "before" period: 2016 (181 main papers), 2018 (330), 2019 (423).
- Source: Anthology XML files, **pinned to commit `bb81fba`** of `acl-org/acl-anthology`
  (`poc/data_preparation/config.py`), so the population cannot change under us.

### Sample

- **30 papers per edition** (main conference), drawn at random with **seed 42**.
- Stratified by edition. Inside an edition, the 30 are split proportionally
  between long and short papers (e.g. 2024: 26 long + 4 short).
- Each stratum has its own random generator, so adding Findings (`--findings`)
  does not change the main-conference sample.
- With n = 30, one paper = 3.3 points and the 95% confidence interval is about **±17 points**.

---

## 3. Pipeline

```mermaid
flowchart LR
    A[Anthology XML<br/>pinned commit] --> B[Population<br/>2,199 papers]
    B --> C[Stratified sample<br/>30 per edition, seed 42]
    C --> D[PDF download<br/>local cache]
    D --> E[Text extraction<br/>pypdf + hyperlinks]
    E --> F[5 rule detectors<br/>score 0/1/2 + evidence]
    F --> G[CSV, summary table,<br/>chart, suspect list]
```

| Step | File | What it does |
|---|---|---|
| Population, sample | `poc/anthology.py` | Reads the Anthology XML, lists papers, draws the stratified sample |
| Download | `poc/data_preparation/download.py` | Fetches PDFs from aclanthology.org into `data/pdfs/` (cached, 4 parallel requests, retries) |
| Extraction | `poc/data_preparation/extract.py` | `Extractor` interface; the `pypdf` implementation returns the text **and the PDF's hyperlink targets**; cached as JSON |
| Rules | `poc/rules.py` | Splits the text into body / references / appendix, then runs the 5 detectors |
| Outputs | `poc/report.py` | CSV, summary, chart, heuristic list of suspect papers |
| Entry point | `poc/run.py` | Command-line options `--n`, `--seed`, `--findings`, `--extractor` |
| Data preparation | `poc/data_preparation/prepare.py` | Downloads and extracts the full population; writes `data/prepared_manifest.csv` |
| Annotation split | `poc/data_preparation/split.py` | Draws the 150-paper sample from prepared papers and assigns two annotators |
| Annotation workbook | `poc/data_preparation/make_workbook.py` | Builds one Excel sheet per annotator with score and "perfect sentences" columns |

**Extraction details that matter for the rules:**

- Hyperlinks are read from PDF annotations. A link written as `\href{url}{here}`
  has no URL in the visible text, so it is invisible without this step.
- Invalid characters produced by some PDF fonts are removed before caching
  (they crashed one paper).
- `DoclingExtractor` is a stub. In Phase 2 it will replace pypdf to get real
  section boundaries instead of guessing headings line by line.

**Regions.** Before any rule runs, the text is cut at the last "References"
heading. The reference list ends at the first appendix heading ("A …",
"Appendix …"). Rules search **body + appendix only**, so a GitHub link in a
citation does not count as the authors' code.

---

## 4. Scoring rules

### Scale

The 0/1/2 scale comes from the Phase 1 report: **0 = absent**, **1 = partially
present** (brief or informal mention), **2 = present** (dedicated section or
explicit statement). Each detector returns a score and an **evidence string**:
the heading or sentence that triggered it. The evidence is saved in the CSV, so
every decision can be checked by hand.

### Where the rules come from

The dimensions, the scale and the idea of a rule baseline (section titles,
keywords, repository links) come from our Phase 1 report. Finding sections by
title follows Benotti & Blackburn (2022); counting code links follows Arvan et al.
(2022). The concrete criteria below (keywords, thresholds, what counts as
"partial") are **our own operationalisation**. They are not validated yet: they
will become the annotation guidelines for the manual validation sample.

### How a heading is recognised

A line is treated as a heading when:

- it is short (8 words or fewer), starts with a capital letter and has no sentence punctuation;
- it may start with a section number: `7`, `5.1`, `A`, `J.2`;
- the keyword (e.g. "Limitations") **starts** the heading or follows "and" / "&".
  So "Limitations and Future Work" counts, but "Probing the Limitations of LLMs" (a normal section title) does not.

### 1. Limitations section

| Score | Rule | Example that triggers it |
|---|---|---|
| 2 | Heading built on "Limitation(s)" | `Limitations`, `7 Limitations`, `Limitations and Future Work`, `J Limitations` |
| 1 | Heading mixing it with Conclusion / Discussion / Results | `Conclusion and Limitations` |
| 1 | Run-in paragraph title, or a self-critical sentence | `Limitations. Our method…`, "one limitation of our approach" |
| 0 | None of the above | |

### 2. Ethics / Broader Impact

| Score | Rule | Example |
|---|---|---|
| 2 | Heading with Ethic(s/al), Broader Impact, Societal Impact, Impact Statement, Potential Risks | `Ethics Statement`, `Ethical Considerations`, `D Potential Risks` |
| 1 | Run-in paragraph title, or mention of ethics approval | "approved by the IRB", "informed consent", "we do not foresee any ethical risks" |
| 0 | None | |

### 3. Code / data availability

| Score | Rule | Example |
|---|---|---|
| 2 | Repository link (GitHub, GitLab, Hugging Face, Zenodo, OSF, Bitbucket, Figshare, anonymous.4open.science…) **with a release statement** within ~350 characters before or 150 after | "Our code is available at https://github.com/…", "Code: https://…" |
| 2 | Hidden hyperlink to a repository (not a citation) **and** a release statement in the text | "Our code is available on GitHub¹" with the URL only in the link |
| 1 | Repository link without a release statement | a bare footnote URL, or a third-party tool such as `huggingface/transformers` |
| 1 | Release promise without a link | "code will be made publicly available" |
| 0 | None | |

### 4. Compute budget

Checked sentence by sentence.

| Score | Rule | Example |
|---|---|---|
| 2 | GPU/TPU-hours or FLOPs | "1344 GPU-hours on V100 GPUs" |
| 2 | A duration in the same sentence as hardware or training words | "takes about 30 hours on a single RTX 2080 GPU" |
| 2 | A dollar amount next to API / model / token words | "the API calls cost around $80" |
| 1 | Hardware without a duration, or vague compute wording | "we train on 8 RTX 3090 GPUs", "high computational cost" |
| 0 | None | |

### 5. Responsible NLP Checklist

| Score | Rule |
|---|---|
| 2 | At least 3 checklist items printed in the PDF ("A1. Did you describe…") |
| 1 | The checklist is only mentioned by name |
| 0 | None |

---

## 5. Results

![Share of NAACL papers containing each reporting element](../outputs/compliance_by_year.png)

**How to read the chart.** Each bar is the 30 sampled papers of one year
(100%). Dark blue = element clearly present (score 2); the percentage written in
the bar is this share. Light blue = only partly present (score 1). The top of the bar is
the share with the element present at least partly. The white space above means absent.
The dashed line marks ChatGPT's release.

**Raw counts** (papers out of 30: full / partial / absent):

| Dimension | 2021 | 2022 | 2024 | 2025 |
|---|---|---|---|---|
| Limitations | 2 / 0 / 28 | 5 / 1 / 24 | 28 / 0 / 2 | 30 / 0 / 0 |
| Ethics | 11 / 0 / 19 | 9 / 1 / 20 | 16 / 0 / 14 | 13 / 1 / 16 |
| Code / data | 19 / 7 / 4 | 24 / 3 / 3 | 20 / 6 / 4 | 22 / 5 / 3 |
| Compute | 7 / 9 / 14 | 4 / 18 / 8 | 9 / 11 / 10 | 5 / 16 / 9 |
| Checklist | 0 / 0 / 30 | 0 / 0 / 30 | 0 / 0 / 30 | 0 / 0 / 30 |

**What we see:**

1. **Limitations jumps from 2–5 to 28–30 papers out of 30.** Before 2024, the
   sections are voluntary. The two 2024 papers without one (`2024.naacl-long.203`,
   `.281`) were checked by hand: they really have no Limitations section.
2. **Ethics, Code and Compute show no clear trend.** The differences between years are within
   sampling noise. With a different seed during development, "Code 2025" moved from 53% to 73%.
3. **The Responsible NLP Checklist is in none of the 120 PDFs.** It is filled
   in at submission but not printed in published NAACL papers. The Anthology
   attaches checklists as separate files only for EMNLP 2025. This dimension
   cannot be measured from the paper text as defined in Phase 1.
4. **"Potential Risks" appendices appear from 2022.** They mirror checklist item A2,
   so the checklist leaves an indirect trace in the papers.

---

## 6. Error analysis

Each case was checked by hand against the full text
(details in [`outputs/error_examples.md`](../outputs/error_examples.md)).

| Paper | Dimension | Rule → human | What goes wrong |
|---|---|---|---|
| 2021.naacl-main.152 | Compute | 2 → 0 | "10 hours of audio" (dataset size) read as training time |
| 2024.naacl-long.269 | Compute | 2 → 1 | "LibriSpeech, 1,000 hours" cited in related work |
| 2021.naacl-main.276 | Limitations | 2 → 0 | "3.1 Advantages and Limitations" lists the method's advantages |
| 2024.naacl-long.421 | Code | 1 → 2 | The authors' repository appears only as a footnote URL, with no release sentence |
| 2021.naacl-main.304 | Code | 1 → 0 | Only third-party repositories (transformers, a SemEval dataset) |

The rules match words, but the right score depends on **whose** code or compute
is described and **why** it is mentioned. This is the case for an LLM judge with
item definitions, few-shot examples and step-by-step reasoning (Phase 2).

**Bugs found and fixed during development**, kept here for transparency:

- Hyphenated line breaks ("avail-able") hid release statements.
- Footnote markers glued to words ("1Code:", "1Our code") broke word boundaries.
- Appendix letters after H ("J Limitations") were not accepted as section numbers.
- The typo "Ethic Statement" was missed.
- Any dollar amount counted as compute ("USD $19 trillion" in an introduction).

`outputs/suspects.csv` lists papers flagged by simple heuristics for manual review.

---

## 7. Outputs

| File | Content |
|---|---|
| `outputs/papers.csv` | One row per paper: `anthology_id`, `year`, `track`, `volume`, `title`, `pdf_url`, `status`, `n_pages`, `n_chars`, and per dimension `<dim>_score` + `<dim>_evidence` |
| `outputs/summary_by_year.csv` | Per year and dimension: n, % score 2, % score 1, % score ≥ 1, mean score |
| `outputs/summary.md` | Same as a Markdown table |
| `outputs/compliance_by_year.png` | Chart above (slide-ready) |
| `outputs/suspects.csv` | Heuristically flagged papers |
| `outputs/error_examples.md` | Manually verified errors |
| `outputs/run_meta.json` | Parameters of the run |

**Reproducibility.** The Anthology XML is pinned, the sample is seeded, and every
step is cached. Two runs produce identical CSVs; we checked this. The first run downloads
about 220 MB of PDFs (about 1.5 min); later runs take seconds.

---

## 8. Limitations of the PoC

- **Presence, not compliance.** No per-edition rubric yet.
- **Policy dates not verified.** The dates we use come from the Phase 1 report and still need checking against archived guidelines.
- **Unvalidated rules.** No human annotations yet, so no precision/recall.
- **Small sample.** 30 papers per edition (±17 points), main conference only.
- **Weak extraction.** pypdf merges footnotes into sentences and has no real section structure.
- **Few editions.** With 4 editions, policy and ChatGPT effects cannot be separated yet.

## 9. Next steps (Phase 2)

1. **Per-edition rubric** from archived NAACL calls for papers and ARR guidelines, with a source for every date.
2. **More data.** Add NAACL 2016, 2018 and 2019; run on the full corpus (`--n 1000`) and on Findings.
3. **Validation set.** About 150 papers, stratified by year and track, each annotated by at least two team members, with the rules above as the starting annotation guidelines.
4. **LLM judge.** Item definitions, few-shot examples and chain-of-thought, given only the relevant sections.
5. **Evaluation.** P/R/F1 against the human consensus; Krippendorff's α with and without the LLM (and the rules) as an extra annotator.
6. **Better extraction.** Swap pypdf for Docling.

The proposed repository structure is in [`docs/phase2_structure.md`](phase2_structure.md).

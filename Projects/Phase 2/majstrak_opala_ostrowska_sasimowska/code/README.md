# four-press-regimes

Is clickbait a product of the market for readers? We compare front-page headlines of the Polish
press across four regimes: the interwar market (1918–39), German occupation (1939–45),
PRL censorship (1945–89) and the market again after 1989, today mostly news portals.

NLP course project, Warsaw University of Technology, 2026/27, topic 1.
Gabriela Majstrak, Jan Opala, Anna Ostrowska.

## Setup

```
pip install -r requirements.txt
pip install -e .        # makes `src` importable from scripts and tests
pytest
```

All scripts are run from the repository root. Sizes and seeds are in `config/`.

## Reproduce the public clickbait statistics

The released labels (`data/labels/labels_per_headline.csv`: numbers of yes, no and unreadable
labels per headline, no annotator data; headline text only for public-domain 1918–45) are
enough to recompute the clickbait rates and agreement of the report:

```
python scripts/clickbait_rates.py
```

Expected output (a few seconds):

| round | period | headlines | clickbait by majority (95% CI) | alpha |
|---|---|---|---|---|
| class | 1918-39 | 448 | 29.8% (25.8%-33.9%) | 0.254 |
| class | 1939-45 | 449 | 23.1% (19.4%-26.8%) | 0.323 |
| team | 1989-now | 450 | 27.2% (23.1%-31.2%) | 0.357 |
| team | 1945-89 | 449 | 5.9% (3.8%-8.0%) | 0.383 |
| team control | 1918-39 | 30 | 10.0% (0.0%-23.3%) | 0.209 |
| team control | 1939-45 | 30 | 23.3% (10.0%-40.0%) | 0.270 |

The class labelled 1918–45, the team 1945–now; on the 60 control headlines the team is
much stricter than the class (see `reports/annotation/controls.csv`), so compare periods
within one round.

## Reproduce the period contrasts (CI over issues)

The first-result table and the contrasts of Sec. 5.3 of the Phase 2 report resample whole newspaper issues
(an issue, a corpus day or a home-page snapshot), because headlines of one issue share editors
and news. From the released labels:

```
python scripts/rq1_contrasts.py
```

Expected output (2,000 resamples, seed 2026; also written to
`reports/annotation/rq1_rates_by_issue.csv` and `rq1_contrasts_by_issue.csv`):

| round | contrast | difference, points (95% CI over issues) | soft-share difference |
|---|---|---|---|
| class | 1918-39 minus 1939-45 | +6.7 (+1.4 to +12.3) | +6.9 |
| team | 1989-now minus 1945-89 | +21.3 (+16.0 to +26.8) | +22.4 |
| team | 1989-now print minus 1945-89 | +4.4 (-0.2 to +9.5) | +8.0 |
| team | 1989-now web minus 1945-89 | +29.8 (+23.3 to +36.7) | +29.7 |

The script also prints the rates per period with CIs over issues and over headlines, and the
robustness checks of the class contrast (headlines with at least five labels, leaving out one
interwar newspaper). `scripts/subtitle_check.py` (headlines kept with their subtitle) needs the
local review sheet and is not reproducible from the released files.

## Reproduce the public TF-IDF baseline

After setup, run this from a fresh clone using the released files:

```sh
python scripts/baseline_tfidf.py --out reports/baseline_tfidf_reproduced.csv
```

The expected TF-IDF + logistic regression result is **0.6236 ± 0.0282 macro-F1**
(**0.62 ± 0.03** rounded), the mean and standard deviation across five folds grouped by
newspaper issue. The script uses the majority label for 943 headlines from the 1918–45
class round in `data/labels/labels_per_headline.csv` and the original issue-to-fold
mapping in `data/labels/tfidf_issue_folds.csv`. The two period-transfer scores are
0.5824 and 0.5291. See the [Phase 2 verification notes](reports/phase2_reproducibility.md).

For a separate run on local annotation files, pass `--key` and `--labels` from the
same annotation round.

## Exploratory data analysis

`notebooks/eda.ipynb` reproduces the numbers of the EDA section of the report (run it from the
`notebooks/` folder). Besides the released labels it needs files that are not in the
repository: post-1945 headline texts (copyright) and the labels per annotator (annotator
consent). Without them, use `scripts/clickbait_rates.py` above. Team members get the files as
one archive on Teams and put them here:

| file | folder |
|---|---|
| `headlines.csv` | `data/processed/` |
| `labels_long.csv`, `team_labels_long.csv` | `data/batches_filled/` |
| `klucz.csv` | `data/batches/` |
| `klucz_zespol.csv` | `data/batches_team/` |

All of these folders are in `.gitignore`. The texts can be rebuilt with the pipeline below, but
not the labels, which are human judgements. A rebuild will also not give exactly the same
headlines, because web pages change and the selected headlines were checked by hand.

## Pipeline

**1. Collect candidate headlines** (`data/interim/*_candidates.csv`)

```
python scripts/probe_polona.py --n 5                # which titles have issues on random dates
python scripts/harvest_alto.py --per-period 95      # 1918–45: Polona, public domain, library OCR (ALTO)
python scripts/extract_alto.py
python scripts/harvest_wbc.py --per-period 95       # PRL: Głos Wielkopolski, WBC (PDF text layer)
python scripts/harvest_rzeczpospolita.py            # 1993–2002: Rzeczpospolita corpus (titles)
python scripts/harvest_web.py --refresh             # news home pages from the Wayback Machine
python scripts/harvest_gdelt.py --refresh           # 2018–: home-page links from GDELT
python scripts/fetch_article_titles.py              # full titles of linked articles
python scripts/split_titles.py                      # title vs subtitle on the scans
python scripts/select_headlines.py --reserve 150    # 500 per period -> data/processed/headlines.csv
```

A headline on a scan is a run of lines at least 1.6x taller than the page's median line; the
title is the part at least 0.8x the tallest line. On portals only links to articles of the same
site count. `select_headlines.py` also fixes typical OCR errors with a word list (`src/ocr/postcorrect.py`)
and drops page furniture, slogans, notices and private persons.

**2. Manual review**

```
python scripts/fetch_wbc_pages.py                   # page images for the crops (PRL)
python scripts/harvest_images.py                    # page images for the crops (1918–45)
python scripts/make_review_sheet.py                 # -> data/interim/review.xlsx
python scripts/apply_review.py --sheet review.xlsx  # then run select_headlines.py again
python scripts/review_results.py review.xlsx        # -> reports/review/
```

Each row of the review sheet shows a crop of the page and up to eight versions of the headline.
`choice` is A–H (use that version) or NO (not a headline); `corrected_text` overrides both.

**3. Annotation**

```
python scripts/make_guide_pdf.py                    # rebuild the Polish annotator handout
python scripts/make_batches.py --allow-review       # batches for the class (xlsx, docx, txt)
python scripts/make_team_batch.py --class-key klucz.csv   # batch for the team (periods after 1945)
python scripts/annotation_results.py <returned files> --key klucz.csv --team <team files>   # -> reports/annotation/
```

Scheme: `annotation/README.md`.

**4. Measuring the pipeline**

For the J4 data requirements and Label Studio setup, see [the annotation guide](annotation/label-studio-j4.md).

```
python -m scripts.make_labelstudio_tasks            # up to 30 pages for hand-drawn boxes
python -m scripts.labelstudio_to_gt data/labelstudio/export.json --pages-out data/labelstudio/completed_pages.csv
python -m scripts.eval_detection data/labelstudio/detections_line.csv --pages data/labelstudio/completed_pages.csv
python scripts/run_ocr.py --engines alto easyocr && python scripts/eval_ocr.py data/interim/ocr_*.csv   # -> reports/eval_ocr.csv
python scripts/measure_runtime.py                   # wall time and memory of the offline stages -> reports/runtime.csv
```

Figures: `scripts/make_figures.py` (`reports/figures/`). The proof of concept from the mid-term
video: `notebooks/poc_demo.ipynb`.

## Results so far

- Class annotation (18.11.2026): 57 annotators, 1000 headlines from 1918–45. Agreement α 0.29,
  κ 0.30. Headlines judged clickbait by the majority: 29.8% in 1918–39, 23.1% in 1939–45
  (difference +6.7 percentage points, 95% CI over issues +1.4 to +12.3). Details: `reports/annotation/`.
- Manual review of 2,394 automatic headlines: about 90% were real headlines; the automatic text
  differed from the final one by 29% of characters in 1918–39 and 14–18% in the other periods.
  Details: `reports/review/`.

## Data and licences

- The aggregated labels (`data/labels/labels_per_headline.csv`) are released under
  [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
- Only public-domain headlines (1918–45) are in this repository. Later periods are kept as ids,
  dates and links; their texts stay local (`.gitignore`).
- WBC (PRL) is available within fair use. The Rzeczpospolita corpus (D. Weiss, (c) Presspublica)
  is for research only and must not be redistributed.
- Gaps: nothing for 1985–92; the PRL is one regional daily; after 1989 we compare home pages,
  not printed front pages. Source notes: `config/sources.yaml`.
- Polona's old API (`/api/entities/`, used by pypolona) no longer works; we use `/api/search-service/`.

## Use of AI tools

We used Claude (Anthropic) through Claude Code as a coding assistant for much of the pipeline
and the tests, and for drafts of the annotation guide. Design decisions, the manual review, the
checks of the outputs and the annotation are ours.
OpenAI Codex ran the Phase 2 reproducibility check on a clean clone and helped write the fixes
(`reports/phase2_reproducibility.md`). Claude also drafted `scripts/rq1_contrasts.py` and
`scripts/subtitle_check.py` during the review of the Phase 2 report; we ran them and checked the
numbers in the report against their output.

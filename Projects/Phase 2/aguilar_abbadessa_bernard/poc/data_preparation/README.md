# Data preparation

Three steps, in this order:

1. **Prepare all papers** — download PDFs and extract text for the whole
   configured population.
2. **Draw the annotation sample** — select the 150 papers from the prepared
   papers and assign two annotators to each.
3. **Create the Excel workbook** — one sheet per annotator, with score and
   "perfect sentences" columns for every dimension.

```bash
# Step 1: all main-conference papers in poc/data_preparation/config.py
python -m poc.data_preparation.prepare

# Optional: include NAACL Findings
python -m poc.data_preparation.prepare --findings

# Step 2: 150 prepared papers, seed 42
python -m poc.data_preparation.split

# Step 3: Excel workbook for the annotators
python -m poc.data_preparation.make_workbook
```

Everything is cached, so re-running `prepare` only processes missing files.

## Outputs

- `data/pdfs/<anthology_id>.pdf` — downloaded PDFs
- `data/text/pypdf/<anthology_id>.json` — extracted text + link annotations
- `data/prepared_manifest.csv` — one row per prepared paper with paths,
  page/character counts, and status (`ok`, `download_failed`, `extract_failed`)
- `annotation/sample_validation.csv` — the 150-paper annotation sample with
  `annotator_1` and `annotator_2` columns
- `annotation/annotation_workbook.xlsx` — one sheet per annotator; each paper
  has a `Score` and `Perfect sentences` column for every dimension

## Smaller runs

`prepare` accepts `--n N` (N papers per edition) or `--csv PATH` (a custom list
of papers) instead of the full population. `split` accepts `--n`, `--seed`,
`--manifest`, and `--out`.

```bash
python -m poc.data_preparation.prepare --n 30
python -m poc.data_preparation.split --n 150 --seed 42
```

The existing PoC (`python -m poc.run`) reuses the same PDF and text caches, so
it works after data preparation without downloading again.

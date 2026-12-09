# When Does GraphRAG Break? Phase 2 proof of concept and EDA

NLP course project, Warsaw University of Technology, winter 2026/27.
Team: Wojciech Grunwald (WG), Ljubomir Kolev (LK), Valentyn Bondarenko (VB). Supervisor: Filip Kucia.

This repository holds the Phase 2 report (`report/Phase2/`, PDF + LaTeX) and the code that produces every number in it:

- **EDA** of HotpotQA (distractor) and GraphRAG-Bench Novel: label balance, lengths, duplicates, train/dev leakage, dataset comparison.
- **Proof of concept (PoC)**: a robustness pilot on 600 frozen HotpotQA dev bridge questions over one pooled corpus of 5,958 passages. Four retrievers (BM25, dense, dense + reranker, zero-token entity graph with Personalized PageRank), graph edge removal (random or targeted at 1–5% and 5–25%, 3 seeds, plus two controls), one shared reader, EM / F1 / evidence recall, paired statistics, and measured time and memory.

All settings are in **`configs/poc.yaml`**; `python src/check_config.py` checks them against the code.

## Three ways to reproduce, from cheapest to complete

| Path | Needs | Time | Reproduces |
|---|---|---|---|
| A. Tables from saved outputs | Python + numpy/scipy | < 1 min | Every PoC table of the report (Tables 8–13 and 18) |
| B. Retrieval from scratch | Full environment, data download, no API key | ~15 min | Retrieval tables (all-gold@5, recall) and the robustness curves |
| C. Full PoC with answers | B + OpenAI key (or the committed cache) | ~15 min | Answer EM/F1 tables; free from cache except new conditions |

### Get the code

```bash
git clone https://github.com/telechubby/NLP-2026W-Project.git
cd NLP-2026W-Project
```

### Environment (paths B and C)

Python 3.12. `requirements.txt` pins every direct dependency; `requirements-lock.txt`, if present, pins the full environment the runs used. Run these from the repository root. [uv](https://docs.astral.sh/uv/) is optional: it only installs faster, and plain `venv` + `pip` gives the same environment.

**macOS / Linux, with pip (native python):**

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

**macOS / Linux, with uv (faster if you have uv installed):**

```bash
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install -r requirements.txt
```

**Windows (PowerShell), with pip** (run `scripts/download_data.sh` from Git Bash or WSL):

```powershell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### A. Regenerate the report's tables from saved runs (no downloads, no key)

Rebuilds the report's tables (CSV, not charts) from the runs committed in `results/`. Works right after `git clone`; your own runs are not read.

- `check_config.py`: checks `configs/poc.yaml` against the code.
- `make_tables.py`: writes the tables to `results/tables/`.
- `extra_checks.py`: graph-only checks and error analysis (~8 min).

```bash
cd src
python check_config.py
python make_tables.py
python extra_checks.py
```

`make_tables.py` reads only committed files and prints one CSV per report table; each CSV names its source file. `extra_checks.py` recomputes the graph-only checks, the seed-edge split, the closed-book subset and the typed error analysis (`results/poc/extra_checks.json`, `results/poc/error_analysis_targeted25_s0.csv`). `predictions.csv` lists every question ID, condition, gold answer, prediction, EM and F1 of the committed run.

### B. Retrieval from scratch (no API key)

Downloads the data and reruns the EDA and all retrieval conditions, with no LLM calls.

- `download_data.sh`: ~390 MB into `data/raw/`, checksum-verified.
- `eda.py`: EDA results in `results/eda/` (~45 s).
- `poc.py --retrieval-only`: results and charts in `results/poc/runs/<date_time>_retrieval_n600/` (~9 min).

```bash
bash scripts/download_data.sh
cd src
python eda.py
python poc.py --n 600 --retrieval-only
```

Expected all-gold@5 (share of questions with both gold paragraphs in the top 5):

| Condition | all-gold@5 |
|---|---|
| BM25 | 0.418 |
| Dense (bge-base) + cross-encoder rerank | 0.812 |
| Graph PPR, clean | 0.643 |
| Graph PPR, 25% random edges removed (mean of 3 seeds) | 0.632 |
| Graph PPR, 25% targeted edges removed (mean of 3 seeds) | 0.544 |
| Graph PPR, degree-matched control v2 (seeds 0–2) | 0.649 |

Targeted minus random at 25%: −8.8 points, 95% CI [−11.1, −6.5] (paired bootstrap, 10,000 resamples, seed 0). Retrieval was bit-identical across our two machines (M1 Max, M5 Pro); on other hardware the embedding model may move individual ranks, so expect differences below 0.5 points.

`data.py` builds the frozen sample from `hotpot_dev.parquet` with seed 2026; the committed `data/processed/sample_bridge_600_s2026.json` must have ID hash `3aca96e4…` (checked in the run JSON as `ids_sha256`).

### C. Full PoC with answer generation

Runs the full PoC with LLM answers. Independent of A and B: the question sample is committed, so no data download is needed. Results and charts go to `results/poc/runs/<date_time>_gpt-5.4-mini_n600/`.

```bash
cp .env.example .env
```

Put your OpenAI API key in `.env` (`OPENAI_API_KEY=sk-...`), then:

```bash
cd src
python poc.py --n 600   # reader: GPT-5.4-mini
```

For the Phase 1 reader, add `--model gpt-4o-mini-2024-07-18`.

Every answer is cached in `results/cache/openai.jsonl` (key = SHA-256 of model + system prompt + user prompt). With the committed cache, all conditions of the report are answered from the cache, so the numbers are identical and cost nothing. `poc.py` now also runs control v2 with seeds 1 and 2: with GPT-5.4-mini that is about 1,200 new calls, at most about USD 0.70. The GPT-4o-mini command answers all 63 conditions, but the report uses only 19 of them for GPT-4o-mini, so the other 44 are new calls (about USD 3); to check only the reported GPT-4o-mini numbers without new calls, use path A. Requests were made on 17–18 November 2026; temperature 0 does not guarantee identical answers from the API later, which is why the cache is committed. Logged API cost: USD 4.42 + 1.49 (GPT-5.4-mini), USD 0.40 + 0.04 (GPT-4o-mini). Each run also stores the top-5 retrieved passage IDs next to the answers.

Expected answer F1:

| Condition | GPT-5.4-mini | GPT-4o-mini |
|---|---|---|
| Closed-book | 31.7 | 29.1 |
| BM25 | 56.2 | 54.3 |
| Dense + rerank | 70.4 | 69.1 |
| Graph, clean | 63.3 | 60.6 |
| Graph, random 25% | 63.0 | 61.6 |
| Graph, targeted 25% | 60.1 | 58.3 |
| Graph, control v2 25% (seed 0) | 63.2 | 61.4 |

Targeted minus random: −3.0 F1 [−4.7, −1.3] (GPT-5.4-mini), −3.3 [−4.9, −1.7] (GPT-4o-mini).

## Where each reported number comes from

| Report | File |
|---|---|
| Tables 8, 9, 11 (GPT-5.4-mini), 10 (F1) | `results/poc/runs/example/poc_gpt-5.4-mini_n600.json` (61-condition run, Apple M5 Pro) |
| Table 10 (all-gold@5 CIs) | `results/poc/runs/phase2_report/poc_retrieval_n600.json` |
| Table 11 (GPT-4o-mini) | `results/poc/runs/phase2_report/poc_gpt-4o-mini_n600.json` |
| Control v2 over seeds 0–2 | `results/poc/runs/phase2_report/control_v2_seeds.json` |
| Tables 12, 13; closed-book subset | `results/poc/extra_checks.json`, `results/poc/error_analysis_targeted25_s0.csv` |
| Table 18 (runtime, memory, cost) | `results/poc/runs/phase2_report/poc_gpt-5.4-mini_n600_M1Max.json` (19-condition run, Apple M1 Max) |
| Tuning (graph settings) | `results/poc/tuning_graph.json` (`src/tune.py`, 20-setting grid, 100-question split) |
| EDA (Tables 6, 7, Fig. 1) | `results/eda/eda.json` |

`src/make_tables.py` regenerates all of these into `results/tables/`.

## Known gaps and assumptions

- **Encoders**: `bge-base-en-v1.5` and `bge-reranker-base` are downloaded on first use from Hugging Face at their current revision; we did not pin model revisions (the spaCy model is pinned to 3.8.0 in `requirements.txt`).
- **GraphRAG-Bench files** come from the dataset's `main` branch; `download_data.sh` detects a change through the SHA-256 check but cannot fetch the old version.
- **Hardware**: Table 18 is from one Apple M1 Max (32 GB, macOS 27); the extended run is from an Apple M5 Pro (64 GB, macOS 26). MPS memory is reported only on Apple silicon.
- **Control v2 over seeds 0–2** was first computed with the retrieval code of `poc.py` in a separate run (file restored from git commit `732eaec`); `poc.py` now runs those seeds itself.
- **Not yet reproducible offline**: the graph-only checks with dense seeds and the error analysis by retrieved passage (planned for Phase 3, see the report's Limitations).

## Layout

```
configs/poc.yaml           every experimental setting (checked by src/check_config.py)
scripts/download_data.sh   data download + SHA-256 verification
src/common.py              paths, HotpotQA EM/F1 (official normalisation), timing, memory, hardware
src/data.py                frozen sample (seed 2026) + pooled corpus, ID hash
src/eda.py                 exploratory data analysis
src/retrievers.py          BM25; bge-base-en-v1.5 bi-encoder + bge-reranker-base cross-encoder
src/graph.py               zero-token passage-entity graph (spaCy NER + title links), PPR retrieval,
                           random / targeted / control (v1, degree-matched v2) edge removal
src/tune.py                graph settings on a disjoint 100-question tuning split
src/generate.py            shared reader (GPT-5.4-mini; GPT-4o-mini with --model), on-disk cache, parallel calls
src/stats.py               paired bootstrap, exact McNemar
src/poc.py                 end-to-end PoC runner; each run writes to results/poc/runs/<date_time>_<tag>_n<N>/
src/figures.py             robustness curves
src/extra_checks.py        rebuttal checks: graph-only PPR, per-question cuts, seed-edge split, error analysis
src/make_tables.py         regenerates the report's PoC tables from saved outputs
src/check_config.py        checks configs/poc.yaml against the code
results/                   run JSONs, predictions, figures, LLM cache, regenerated tables
report/Phase2/             Phase 2 report (ACL 2015 template, pdfLaTeX + BibTeX) and main.pdf
```

## Data and licences

Code: GNU GPL v3.0 (`LICENSE`). HotpotQA: CC BY-SA 4.0; the frozen sample and its pooled Wikipedia paragraphs are redistributed in `data/processed/` under the same licence, with attribution to Yang et al. (2018). GraphRAG-Bench Novel: MIT (repository and dataset card); the books are Project Gutenberg texts, public domain in the US. The GraphRAG-Bench Medical subset (NCCN-derived) is not downloaded or used. Other raw data are not committed; `scripts/download_data.sh` fetches them and verifies their checksums.

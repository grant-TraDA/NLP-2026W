# Retrieval that cannot see the future

Phase 2 submission of Pozorski, Jarosz, Florek and Cwalina: a causal evaluation protocol for previously fact-checked claim retrieval (PFCR) on MultiClaim, with Polish as focus and English as control.

Standard PFCR benchmarks score systems against an index that also holds fact-checks published after the post. This project restricts the index of each query post to fact-checks published before it and measures how much Success@10 survives.

## Contents

| Path | Contents |
|---|---|
| `Pozorski_Jarosz_Florek_Cwalina.pdf` | Phase 2 report |
| `report/` | LaTeX sources of the report (`report.tex`) and the rebuttal (`rebuttal.tex`, `rebuttal.pdf`) |
| `src/temporal_fact_checked_retrieval_eval/` | package: data loaders, temporal protocols, proof of concept, statistics |
| `scripts/` | experiment scripts: `poc_bm25.py`, `poc_dense.py`, `corpus_stats.py`, `qa_stats.py`, `plot_lengths.py` |
| `tests/` | unit tests on synthetic data |
| `configs/`, `pyproject.toml`, `uv.lock` | configuration and pinned environment |

No model is trained, so there are no trained weights. The data is restricted, so no processed datasets or id lists are included (see below).

## Data

MultiClaim v2 (Pikuliak et al., EMNLP 2023) from [Zenodo, record 15413169](https://zenodo.org/records/15413169). The record is access-restricted, for researchers and non-commercial research only. The data is never committed, and no post text appears in the code output, the report or this folder. At the dataset authors' request, the causal-split id lists stay confidential; the code rebuilds them from the data. Details are in [`data/README.md`](data/README.md).

## Reproduce the BM25 result

The commands are for Linux or macOS; on Windows, use WSL.

1. Install [uv](https://docs.astral.sh/uv/getting-started/installation/), then install the environment from this folder (uv fetches Python 3.12):

   ```bash
   uv sync
   ```

2. Check the installation without any restricted data:

   ```bash
   uv run pytest tests/test_poc.py tests/test_protocols.py
   ```

3. Request MultiClaim v2 on Zenodo and place `fact_checks.csv`, `posts.csv` and `fact_check_post_mapping.csv` in `data/raw/multiclaim_v2/`.
4. Run Polish BM25. It takes seconds on a laptop and prints scores only, never text:

   ```bash
   uv run python scripts/poc_bm25.py data/raw pol
   ```

Expected Success@10 (key `s10`, first entry of `runs`) over 1,367 queries, 152 of them answerable. The table uses seed 0; Table 5 of the report averages seeds 0 to 2, so its size-matched value is 0.484 rather than 0.486.

| Pool | All queries | Answerable only |
|---|---|---|
| `random` | 0.631 | 0.829 |
| `size_matched` (seed 0) | 0.486 | 0.822 |
| `causal` | 0.091 | 0.822 |

Other runs:

| Run | Command |
|---|---|
| BM25, English (about 23 min) | `uv run python scripts/poc_bm25.py data/raw eng` |
| multilingual-e5-large | `uv run --extra dense python scripts/poc_dense.py e5 data/raw pol` |
| mmlw-retrieval-roberta-large | `uv run --extra dense python scripts/poc_dense.py mmlw data/raw pol` |
| Corpus statistics (Tables 2 and 3) | `uv run python scripts/corpus_stats.py data/raw` |
| Mid-term Q&A counts | `PYTHONPATH=scripts uv run python scripts/qa_stats.py data/raw` |

The dense runs download the pinned model revision on first use. Settings and model revisions are in Table 4 of the report; the size-matched pools use seeds 0, 1 and 2.

## Licence

GNU General Public License v3.0. See [LICENSE](LICENSE).

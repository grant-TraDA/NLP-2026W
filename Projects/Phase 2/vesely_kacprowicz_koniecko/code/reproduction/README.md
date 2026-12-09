# Phase II reproduction

## Public metric replay (no GPU or private PDFs)

Tested with Python 3.11.2; CPU package versions are in
`reproduction/requirements.txt`. From the repository root:

```sh
python -m venv .venv
# Activate .venv using the command for your shell, then:
python -m pip install -r reproduction/requirements.txt
python scripts/run_primary.py bm25 --published outputs/phase2 --out reproduction/generated/primary_bm25.json
python scripts/run_primary.py colpali --published outputs/phase2 --out reproduction/generated/primary_colpali.json
python scripts/run_primary.py nemotron --published outputs/phase2 --out reproduction/generated/primary_nemotron.json
python -m unittest discover -s tests -p test_phase2_reproduction.py
```

The loader verifies all 42 release hashes (canonical LF text), IDs, row order and
40 validation / 80 test membership. It reads sanitized B1 retrieval statistics,
G0/G2/G3/confidence scores and support labels; it recomputes thresholds, gate risks,
AUROC, AURC and bootstrap intervals. Each report also recomputes B2 summaries for
seeds 0, 1 and 2. This reproduces the primary metric analysis conditional on the
released model outputs; it does not independently validate the judge's labels.
GeneralQPP, EDA and hardware timing are separate experiments, not this replay.

## Corrections relative to the original report

Verified locally (NumPy 1.26.4) and on Dune (NumPy 2.5.4); the corrected
BM25 confidence AURC agrees. All three retrievers retain the published B2
summaries, thresholds, coverage and risks. Tests also check tie permutations.

Original `outputs/phase2/primary_*.json` and `protocol_*.json` are preserved as
historical artifacts with their manifest. Their AURC uses arbitrary NumPy ordering
within ties. Current `risk_coverage` takes the expected prefix risk under uniform
ordering within each tied-score group. Fractional coverage within a tie describes
random selection; deterministic thresholds retain the entire tied group.

BM25 confidence AURC is **0.285495975**, replacing **0.251676713** in the
Overleaf report. AUROC remains 0.870967742; seed-0 B2 risk remains 31/60,
and confidence at the 0.8 validation target retains 42 answers with risk 13/42.
G3 retains 37 with risk 15/37. Recomputed curves for other tied gates can also differ.
A bootstrap interval containing zero, including [0, 0], is now correctly marked
undetectable. Original report files have not been silently rewritten.

Coverage targets need not equal achieved coverage, especially with ties. Bootstrap
differences compare each gate's retained answers with the full B2 answered pool;
they do not establish an equal-coverage causal comparison. The support judge uses
the same model family as generation, and human validation remains necessary.

## Full local pipeline on authorized course materials

Install `requirements.txt` in a suitable GPU environment. `dune_environment.json`
records the observed Dune Python/package versions and cached model snapshot IDs;
it is provenance, not a portable installation lock. Phase II used local bf16
(`--no-4bit`). Exact regenerated text and hardware timings are not guaranteed
across model revisions, GPU stacks or package versions. Existing model loading
uses repository defaults; select the recorded snapshots in your local model setup
when matching the original weights.

Place the five authorized course PDFs under `data/course_files/` as described in
the main README. Do not publish these restricted PDFs or raw answer/evidence text.
The committed visual caches support retrieval replay; rebuilding them requires
the external visual-embedding setup documented by `scripts/build_visual_cache.py`.
The full published split is automatically loaded from `outputs/phase2/benchmark.json`
when question split fields are empty. Conflicting explicit splits or labels fail.
This preserves the question-file bytes used by cache hashes. Do not run
`assign_splits.py` to reproduce this release: that utility draws/writes a split
and would change the cache input hash.

For each retriever (`bm25`, `colpali`, `nemotron`), substitute its name below:

```sh
python main.py --corpus course_files --retriever bm25 --backend local --no-4bit --seed 0 --arms b1,b2,g0,g2,g3,bconf,support
python scripts/run_primary.py bm25 local 0
python main.py --corpus course_files --retriever bm25 --backend local --no-4bit --seed 1 --arms b2,bconf,support
python main.py --corpus course_files --retriever bm25 --backend local --no-4bit --seed 2 --arms b2,bconf,support
python scripts/run_primary.py bm25 local 0
python scripts/measure_runtime.py --gpu --no-4bit --out reproduction/generated/runtime_memory.json
```

Run primary analysis again after all seeds to include their summaries. Primary
seed > 0 reports have a seed suffix. Raw model reruns write to top-level `outputs/`;
the sanitized `outputs/phase2` answer files omit text and cannot replace raw inputs
to the support/confidence judges. Historical top-level 132-row outputs must be
regenerated from the current 120 questions before analysis. The runtime script
is an observational benchmark, without explicit GPU synchronization/warmup;
its original wall times are not portable performance claims.

`scripts/export_phase2_results.py` exports locally generated raw runs; it is not
needed for public metric replay. Grzegorz's EDA notebook is now committed at
`notebooks/eda_course_dataset.ipynb`; its dependencies are retained in the main
requirements file. This metric replay does not execute that notebook.

The upstream annotation correction in `3dcc476` changes two answer-point IDs
and the typography of the WK040 quote. Question IDs, query text and answerability
labels are unchanged, so cached embeddings remain applicable. The full question
file hash differs from the cache build provenance; that historical hash has not
been rewritten to imply a new embedding build.

## Why

The PoC retrieves reading aids from ten papers. RQ4 needs executable baselines and a way to distinguish retrieval errors from label errors before the curated 60-paper corpus is available.

## What Changes

- Document the starting point and create one experiments directory.
- Implement a structure-aware classical baseline with per-detail rules, grounded hits, and abstention when the document gives insufficient evidence.
- Keep the plain-LLM baseline and add comparable BM25 and hybrid retrieval conditions for the evidence-grounded LLM.
- Run the methods on prepared papers selected by manifest and report controlled checks separately from development outputs.

## Capabilities

### New Capabilities

- `automated-experiments` supports manifest-based runs and evidence diagnostics.

### Modified Capabilities

None.

## Impact

New experiment code and documentation live under `POC/experiments/`. The runner reads the PoC's masked page cache and accepts the future manifest. The dense retriever uses a pinned CPU encoder. LLM generation uses a local inference endpoint when configured.

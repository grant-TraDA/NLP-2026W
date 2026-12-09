# ViDoRe v3 dataset

The fallback corpus is pinned file-by-file in `data/vidore_v3/MANIFEST.json`
(dataset, revision, SHA-256, size). `scripts/fetch_vidore.py --verify-only`
checks every file on disk against it.

| Tracked | Size | What it is |
| --- | --- | --- |
| `computer_science/pages_markdown.parquet` | 0.8 MB | Text layer of all 1360 pages, extracted verbatim from the corpus shards. This is what BM25 indexes. |
| `computer_science/queries/`, `qrels/`, `documents_metadata/` | 0.5 MB | 1290 query rows (215 base questions x 6 languages), 6294 graded pairs, 2 source textbooks. |
| `computer_science/meta_colpali-v1.3.npz` | 12.5 MB | Cached late-interaction run for `vidore/colpali-v1.3`: the full 1290x1360 similarity matrix, top-20 pages and scores, token-level max/argmax, page geometry. |
| `computer_science/meta_nemotron-colembed-vl-8b-v2.npz` | 13.0 MB | The same cache for `nvidia/nemotron-colembed-vl-8b-v2`. |

Three files are **not** tracked, because each is over GitHub's 100 MB
per-file limit:

| Not tracked | Size | How to get it, and whether you need it |
| --- | --- | --- |
| `computer_science/corpus/*.parquet` | 218 + 271 MB | `python scripts/fetch_vidore.py`. Page **images** plus the same markdown. Needed only for the visual arm; the textual pipeline reads the tracked text layer instead and produces identical runs. |

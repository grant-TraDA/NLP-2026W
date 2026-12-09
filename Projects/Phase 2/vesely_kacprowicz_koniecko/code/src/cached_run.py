"""Page retrievers read from cached late-interaction runs.

The proposal's second retrieval configuration indexes page images with a
vision-language late-interaction retriever and retrieves whole pages. Running
one needs a GPU and the model weights; completed runs over this subset already
exist, so this module reads a cache and emits the *same* run shape
src.retrieval produces for BM25. Every arm therefore consumes identical top-k
units whichever retriever supplied them.

    colpali   vidore/colpali-v1.3                 the retriever the plan names
    nemotron  nvidia/nemotron-colembed-vl-8b-v2   a second cached run, off-plan

Both caches record ``input_hashes`` for the parquet files they consumed; those
are identical across the two runs and match the hashes in
``data/vidore_v3/MANIFEST.json``, so their numbers are comparable and the
corpus on disk is provably the one they were built from. Each cache holds a full query x page score
matrix, so any top-k and any score statistic can be recomputed without a GPU.

What a cache does NOT provide is page images for the generator; the visual B2
arm (Qwen2.5-VL-3B-Instruct) still needs those, and they are in the ``image``
column of the corpus parquet.
"""

import json
from pathlib import Path

import config

CACHES = {
    "colpali": "meta_colpali-v1.3.npz",
    "nemotron": "meta_nemotron-colembed-vl-8b-v2.npz",
}


def cache_path(retriever, subset=None, corpus="vidore_v3"):
    if retriever not in CACHES:
        raise ValueError(f"unknown cached retriever {retriever!r}, expected one of {sorted(CACHES)}")
    if corpus == "course_files":
        # Built locally from the slides by scripts/build_visual_cache.py; the
        # folder is gitignored like the PDFs it derives from.
        path = config.COURSE_FILES_DIR / CACHES[retriever]
        if not path.exists():
            raise FileNotFoundError(
                f"{path} is missing; build it on the GPU host with "
                f"scripts/build_visual_cache.py --retriever {retriever}"
            )
        return path
    subset = subset or config.VIDORE_SUBSET
    path = config.VIDORE_DIR / subset / CACHES[retriever]
    if not path.exists():
        raise FileNotFoundError(
            f"{path} is missing; both caches are tracked in git, so an absent "
            f"file means an incomplete clone. Check it with "
            f"python scripts/fetch_vidore.py --verify-only"
        )
    return path


class CachedRun:
    """A cached late-interaction run: rankings and scores, no model needed."""

    def __init__(self, retriever, subset=None, corpus="vidore_v3"):
        import numpy as np

        self.retriever = retriever
        self.corpus = corpus
        self.path = Path(cache_path(retriever, subset, corpus))
        self.subset = subset or config.VIDORE_SUBSET
        with np.load(self.path, allow_pickle=False) as data:
            self.provenance = json.loads(str(data["provenance"]))
            self.query_ids = [str(q) for q in data["query_ids"]]
            self.base_ids = [str(b) for b in data["base_ids"]]
            self.corpus_ids = [str(c) for c in data["corpus_ids"]]
            self.top_pages = data["top_pages"]
            self.page_scores = data["page_scores"]
        self.model = self.provenance.get("model")
        self.input_hashes = self.provenance.get("input_hashes", {})
        self.breadth = int(self.provenance.get("cache_breadth", self.top_pages.shape[1]))
        self._row = {qid: i for i, qid in enumerate(self.query_ids)}
        print(
            f"{retriever} cache {self.path.name}: {self.model}, "
            f"{len(self.query_ids)} queries, {len(self.corpus_ids)} pages, "
            f"top-{self.breadth} cached"
        )

    def translation_groups(self):
        """{base_id: [query_id, ...]} -- the grouping that keeps translations
        of one question on the same side of a split."""
        groups = {}
        for query_id, base_id in zip(self.query_ids, self.base_ids):
            groups.setdefault(base_id, []).append(query_id)
        return groups

    def hits(self, query_id, k=None):
        """Top-k pages for one query, in the run shape src.retrieval uses."""
        k = k or config.TOP_K
        if k > self.breadth:
            raise ValueError(f"cache holds only top-{self.breadth}, asked for {k}")
        row = self._row.get(str(query_id))
        if row is None:
            return []
        hits = []
        for rank, (page_index, score) in enumerate(
            zip(self.top_pages[row][:k], self.page_scores[row][:k]), start=1
        ):
            corpus_id = self.corpus_ids[int(page_index)]
            # A course cache stores the page's unit id itself ("lecture02.pdf#p12",
            # as src.corpus.load_course_files names it); ViDoRe ids are prefixed
            # with the subset.
            unit_id = corpus_id if self.corpus == "course_files" else f"{self.subset}/{corpus_id}"
            hits.append(
                {
                    "rank": rank,
                    # the retrieval unit here is the whole page, so the
                    # passage identity is the page identity
                    "passage_id": unit_id,
                    "unit_id": unit_id,
                    "doc_name": None,
                    "page": None,
                    "score": float(score),
                    "text": None,
                }
            )
        return hits


def retrieve_run(run_source, queries, k=None, path=None, units=None):
    """Build a run over a cached ranking.

    ``units`` (from src.corpus) is optional; when given, each hit is filled in
    with the page text and provenance so the text-consuming arms (B1, G2) can
    read the text layer of the retrieved pages, as the proposal specifies.
    """
    from src.retrieval import score_statistics, write_jsonl

    k = k or config.TOP_K
    by_unit = {unit["unit_id"]: unit for unit in (units or [])}
    print(f"step 4: reading top-{k} {run_source.retriever} pages for {len(queries)} queries...")
    run = []
    missing = 0
    for query in queries:
        hits = run_source.hits(query["query_id"], k=k)
        if not hits:
            missing += 1
        for hit in hits:
            unit = by_unit.get(hit["unit_id"])
            if unit:
                hit["doc_name"] = unit["doc_name"]
                hit["page"] = unit["page"]
                hit["text"] = unit["text"]
        run.append(
            {
                "query_id": query["query_id"],
                "question": query["text"],
                "hits": hits,
                "score_stats": score_statistics(hits),
            }
        )
    if missing:
        print(f"warning: {missing} queries are not in the cache")
    if path:
        write_jsonl(path, run)
        print(f"wrote {path.name}")
    return run

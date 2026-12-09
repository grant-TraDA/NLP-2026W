"""BM25 retrieval over passages, CPU only (proposal section 4).

Two invariants from the proposal live here:

* every arm consumes the *identical* top-k passages, so retrieval runs once
  and is written to a run file that the arms read back;
* the three retrieval-score statistics the G1 gate is defined on (top score,
  relative gap, number of top-5 scores above half the top score) are recorded
  with every result, so the W5 gate work only has to threshold them. The
  equal-weight rank average G1 also needs is deliberately not computed here --
  it is defined over a whole split, not a single query.
"""

import json
import re

import config

TOKEN_RE = re.compile(r"\w+", re.UNICODE)


def tokenize(text):
    return TOKEN_RE.findall(text.lower())


class BM25Index:
    """Okapi BM25 (rank_bm25) over passage texts."""

    def __init__(self, passages, k1=None, b=None):
        from rank_bm25 import BM25Okapi

        self.passages = passages
        self.k1 = config.BM25_K1 if k1 is None else k1
        self.b = config.BM25_B if b is None else b
        print(f"step 3: indexing {len(passages)} passages with BM25 (k1={self.k1}, b={self.b})...")
        self.corpus_tokens = [tokenize(p["text"]) for p in passages]
        self.model = BM25Okapi(self.corpus_tokens, k1=self.k1, b=self.b)
        self.idf = self.model.idf

    def search(self, query, k=None):
        """Top-k passages for one query, ties broken by passage order."""
        import numpy as np

        k = k or config.TOP_K
        scores = self.model.get_scores(tokenize(query))
        k = min(k, len(scores))
        if k == 0:
            return []
        candidates = np.argpartition(-scores, k - 1)[:k]
        order = sorted(candidates, key=lambda i: (-scores[i], int(i)))
        hits = []
        for rank, index in enumerate(order, start=1):
            passage = self.passages[int(index)]
            hits.append(
                {
                    "rank": rank,
                    "passage_id": passage["passage_id"],
                    "unit_id": passage["unit_id"],
                    "doc_name": passage["doc_name"],
                    "page": passage["page"],
                    "score": float(scores[int(index)]),
                    "text": passage["text"],
                }
            )
        return hits


def score_statistics(hits):
    """The G1 features of the proposal, computed over the shared top-k."""
    scores = [hit["score"] for hit in hits]
    top = scores[0] if scores else 0.0
    second = scores[1] if len(scores) > 1 else 0.0
    return {
        "top_score": top,
        "relative_gap": (top - second) / top if top > 0 else 0.0,
        "n_above_half_top": sum(1 for s in scores if s > top / 2) if top > 0 else 0,
    }


def retrieve_run(index, queries, k=None, path=None):
    """Run retrieval once and persist it; all arms read this file."""
    k = k or config.TOP_K
    print(f"step 4: retrieving top-{k} for {len(queries)} queries...")
    run = []
    for query in queries:
        hits = index.search(query["text"], k=k)
        run.append(
            {
                "query_id": query["query_id"],
                "question": query["text"],
                "hits": hits,
                "score_stats": score_statistics(hits),
            }
        )
    if path:
        write_jsonl(path, run)
        print(f"wrote {path.name}")
    return run


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def read_jsonl(path):
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def retrieval_quality(run, qrels, k=None):
    """Sanity check for the proof of concept, not a proposal metric.

    ViDoRe grades a page 2 when it carries the complete answer and 1 when it
    is required but not sufficient on its own. Many queries have no grade-2
    page anywhere in the corpus, so an unconditional "full hit" rate is capped
    by the annotation rather than by the retriever; the eligible population is
    reported with it so the two cannot be confused.
    """
    k = k or config.TOP_K
    scored = [row for row in run if row["query_id"] in qrels]
    if not scored:
        return None
    any_hit = full_hit = eligible = 0
    reciprocal = 0.0
    for row in scored:
        gold = qrels[row["query_id"]]
        units = [hit["unit_id"] for hit in row["hits"][:k]]
        ranks = [i for i, unit in enumerate(units, start=1) if unit in gold]
        if ranks:
            any_hit += 1
            reciprocal += 1 / ranks[0]
        if 2 in set(gold.values()):
            eligible += 1
            if any(gold.get(unit, 0) >= 2 for unit in units):
                full_hit += 1
    n = len(scored)
    return {
        "queries_with_qrels": n,
        f"hit@{k}": any_hit / n,
        f"mrr@{k}": reciprocal / n,
        "queries_with_a_grade2_page": eligible,
        f"hit@{k}_full_of_eligible": full_hit / eligible if eligible else 0.0,
    }

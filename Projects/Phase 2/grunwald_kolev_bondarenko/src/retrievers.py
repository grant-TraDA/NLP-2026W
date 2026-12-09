"""Baseline retrievers.

* BM25            - classical sparse retrieval (rank_bm25, Okapi BM25, k1=1.5, b=0.75)
* Dense+rerank    - fine-tuned encoders: bge-base-en-v1.5 bi-encoder, top-20,
                    reranked by the bge-reranker-base cross-encoder ("vector RAG + reranker")
"""
from __future__ import annotations

import re

import numpy as np
import torch
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder, SentenceTransformer

EMB_MODEL = "BAAI/bge-base-en-v1.5"
RERANK_MODEL = "BAAI/bge-reranker-base"
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"

_tok = re.compile(r"\w+")


def tokenize(s: str) -> list[str]:
    return _tok.findall(s.lower())


def passage_text(p: dict) -> str:
    return f"{p['title']}. {p['text']}"


class BM25:
    def __init__(self, corpus: list[dict]):
        self.bm = BM25Okapi([tokenize(passage_text(p)) for p in corpus])

    def search(self, q: str, k: int) -> list[int]:
        s = self.bm.get_scores(tokenize(q))
        return [int(i) for i in np.argsort(-s)[:k]]


class DenseRerank:
    def __init__(self, corpus: list[dict], batch_size: int = 64):
        self.corpus = corpus
        self.enc = SentenceTransformer(EMB_MODEL, device=DEVICE)
        self.emb = self.enc.encode([passage_text(p) for p in corpus], batch_size=batch_size,
                                   normalize_embeddings=True, convert_to_numpy=True,
                                   show_progress_bar=False)
        self.ce = CrossEncoder(RERANK_MODEL, device=DEVICE)

    def dense_scores(self, q: str) -> np.ndarray:
        qv = self.enc.encode([QUERY_PREFIX + q], normalize_embeddings=True, convert_to_numpy=True)[0]
        return self.emb @ qv

    def search(self, q: str, k: int, k_dense: int = 20, rerank: bool = True) -> list[int]:
        s = self.dense_scores(q)
        cand = [int(i) for i in np.argsort(-s)[:k_dense]]
        if not rerank:
            return cand[:k]
        ce = self.ce.predict([(q, passage_text(self.corpus[i])) for i in cand], show_progress_bar=False)
        return [cand[i] for i in np.argsort(-ce)[:k]]

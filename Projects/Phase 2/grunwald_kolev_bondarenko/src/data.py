"""Build the frozen PoC sample and its pooled passage corpus from HotpotQA dev.

The distractor setting gives each question 2 gold and 8 distractor paragraphs.
We pool the paragraphs of all sampled questions into ONE corpus (deduplicated by
title), so every retriever must find the gold passages among ~10 x n passages,
not among the 10 that belong to the question.
"""
from __future__ import annotations

import argparse
import hashlib
import random

import pyarrow.parquet as pq

from common import PROC, RAW, save_json


def load_hotpot(split_file: str, columns=None):
    return pq.read_table(RAW / split_file, columns=columns).to_pylist()


def build(n: int, seed: int, qtype: str = "bridge") -> None:
    rows = load_hotpot("hotpot_dev.parquet")
    pool = [r for r in rows if r["type"] == qtype]
    rng = random.Random(seed)
    sample = rng.sample(pool, n)

    passages: dict[str, str] = {}
    questions = []
    for r in sample:
        ctx = r["context"]
        for title, sents in zip(ctx["title"], ctx["sentences"]):
            passages.setdefault(title, " ".join(s.strip() for s in sents))
        gold = sorted(set(r["supporting_facts"]["title"]))
        questions.append(
            {"id": r["id"], "question": r["question"], "answer": r["answer"],
             "type": r["type"], "level": r["level"], "gold_titles": gold}
        )

    corpus = [{"pid": i, "title": t, "text": x} for i, (t, x) in enumerate(sorted(passages.items()))]
    ids_hash = hashlib.sha256("\n".join(q["id"] for q in questions).encode()).hexdigest()
    save_json({"seed": seed, "n": n, "type": qtype, "sha256_ids": ids_hash, "questions": questions},
              PROC / f"sample_{qtype}_{n}_s{seed}.json")
    save_json(corpus, PROC / f"corpus_{qtype}_{n}_s{seed}.json")
    print(f"{n} questions, {len(corpus)} pooled passages, ids sha256 {ids_hash[:16]}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--seed", type=int, default=2026)
    a = ap.parse_args()
    build(a.n, a.seed)

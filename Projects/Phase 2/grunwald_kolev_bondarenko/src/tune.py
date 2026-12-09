"""Tune the graph retriever on a separate tuning split (disjoint from the PoC sample).

Tuning questions: 100 HotpotQA dev bridge questions drawn with seed 7071 after
removing every question of the frozen evaluation sample; their own pooled corpus.
Grid: damping x passage_weight x specificity; selection metric all_gold@5.
"""
from __future__ import annotations

import itertools
import random

import numpy as np
import pyarrow.parquet as pq

from common import PROC, RAW, RESULTS, load_json, save_json
from graph import EntityGraph
from retrievers import DenseRerank


def main(n_eval=600, eval_seed=2026, n_tune=100, tune_seed=7071):
    eval_ids = {q["id"] for q in load_json(PROC / f"sample_bridge_{n_eval}_s{eval_seed}.json")["questions"]}
    rows = [r for r in pq.read_table(RAW / "hotpot_dev.parquet").to_pylist()
            if r["type"] == "bridge" and r["id"] not in eval_ids]
    tune = random.Random(tune_seed).sample(rows, n_tune)
    passages = {}
    for r in tune:
        for t, s in zip(r["context"]["title"], r["context"]["sentences"]):
            passages.setdefault(t, " ".join(x.strip() for x in s))
    corpus = [{"pid": i, "title": t, "text": x} for i, (t, x) in enumerate(sorted(passages.items()))]
    gold = [set(r["supporting_facts"]["title"]) for r in tune]
    dense = DenseRerank(corpus)
    graph = EntityGraph(corpus)
    ds = [dense.dense_scores(r["question"]) for r in tune]

    def score(run):
        return float(np.mean([g <= {corpus[i]["title"] for i in r[:5]} for r, g in zip(run, gold)]))

    res = {"dense": score([list(np.argsort(-s)[:5]) for s in ds])}
    for d, w, spec in itertools.product((0.5, 0.85), (0.05, 0.2, 0.5, 1.0, 2.0), (False, True)):
        run = [graph.search(r["question"], 5, dense_scores=s, damping=d, passage_weight=w, specificity=spec)
               for r, s in zip(tune, ds)]
        res[f"d{d}_w{w}_spec{int(spec)}"] = score(run)
    best = max((k for k in res if k != "dense"), key=res.get)
    out = {"n_tune": n_tune, "tune_seed": tune_seed, "disjoint_from_eval": True, "all_gold@5": res, "best": best}
    save_json(out, RESULTS / "poc" / "tuning_graph.json")
    for k, v in sorted(res.items(), key=lambda x: -x[1]):
        print(f"{k:28s} {v:.3f}")


if __name__ == "__main__":
    main()

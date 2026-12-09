"""Exploratory data analysis for HotpotQA (distractor) and GraphRAG-Bench Novel.

Outputs results/eda/eda.json and figures in results/eda/.
Covers: split sizes, label (question-type / level) distribution, question and
answer length, duplicates within splits, leakage between splits, and a
comparison of the two datasets.
"""
from __future__ import annotations

import ast
import json
from collections import Counter

import matplotlib
import numpy as np
import pyarrow.parquet as pq
import tiktoken

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from common import RAW, RESULTS, normalize_answer, save_json  # noqa: E402

OUT = RESULTS / "eda"
ENC = tiktoken.get_encoding("o200k_base")  # GPT-4o / GPT-4o-mini tokenizer


def ntok(s: str) -> int:
    return len(s.split())


def describe(xs) -> dict:
    a = np.asarray(xs, dtype=float)
    return {"n": int(a.size), "mean": round(float(a.mean()), 2), "median": float(np.median(a)),
            "p90": float(np.percentile(a, 90)), "max": int(a.max()), "min": int(a.min())}


def norm_q(q: str) -> str:
    return " ".join(normalize_answer(q).split())


def hotpot() -> dict:
    cols = ["id", "question", "answer", "type", "level", "supporting_facts", "context"]
    dev = pq.read_table(RAW / "hotpot_dev.parquet", columns=cols).to_pylist()
    train = []
    for f in ("hotpot_train_0.parquet", "hotpot_train_1.parquet"):
        train += pq.read_table(RAW / f, columns=["id", "question", "answer", "type", "level", "supporting_facts"]).to_pylist()

    out = {}
    for name, rows in (("train", train), ("dev", dev)):
        qn = [norm_q(r["question"]) for r in rows]
        dup = sum(c - 1 for c in Counter(qn).values() if c > 1)
        ans = [normalize_answer(r["answer"]) for r in rows]
        out[name] = {
            "n": len(rows),
            "type": dict(Counter(r["type"] for r in rows)),
            "level": dict(Counter(r["level"] for r in rows)),
            "yes_no_share": round(sum(a in ("yes", "no") for a in ans) / len(rows), 4),
            "question_words": describe([ntok(r["question"]) for r in rows]),
            "answer_words": describe([ntok(r["answer"]) for r in rows]),
            "n_supporting_titles": dict(Counter(len(set(r["supporting_facts"]["title"])) for r in rows)),
            "duplicate_questions_within_split": dup,
            "unique_ids": len({r["id"] for r in rows}),
        }

    # leakage between splits
    tr_q = {norm_q(r["question"]) for r in train}
    tr_ids = {r["id"] for r in train}
    dev_q = [norm_q(r["question"]) for r in dev]
    tr_gold = {t for r in train for t in r["supporting_facts"]["title"]}
    dev_gold = [set(r["supporting_facts"]["title"]) for r in dev]
    tr_pairs = {(norm_q(r["question"]), normalize_answer(r["answer"])) for r in train}
    out["leakage_train_dev"] = {
        "shared_ids": len(tr_ids & {r["id"] for r in dev}),
        "dev_questions_also_in_train": sum(q in tr_q for q in dev_q),
        "dev_qa_pairs_also_in_train": sum((norm_q(r["question"]), normalize_answer(r["answer"])) in tr_pairs for r in dev),
        "dev_questions_with_>=1_gold_title_in_train_gold": sum(bool(g & tr_gold) for g in dev_gold),
        "dev_questions_with_both_gold_titles_in_train_gold": sum(g <= tr_gold for g in dev_gold),
    }
    # passage lengths in dev (distractor contexts)
    plen = [ntok(" ".join(s)) for r in dev for s in r["context"]["sentences"]]
    out["dev"]["passage_words"] = describe(plen)
    out["dev"]["passages_per_question"] = dict(Counter(len(r["context"]["title"]) for r in dev))
    return out, train, dev


def grb() -> dict:
    qs = json.load(open(RAW / "grb_novel_questions.json", encoding="utf-8"))
    corpus = json.load(open(RAW / "grb_novel_corpus.json", encoding="utf-8"))
    qn = [norm_q(q["question"]) for q in qs]

    def n_evidence(e):
        try:
            return len(ast.literal_eval(e)) if isinstance(e, str) else len(e)
        except Exception:
            return None

    by_type = {}
    for t in sorted({q["question_type"] for q in qs}):
        sub = [q for q in qs if q["question_type"] == t]
        by_type[t] = {
            "n": len(sub),
            "answer_words": describe([ntok(q["answer"]) for q in sub]),
            "question_words": describe([ntok(q["question"]) for q in sub]),
            "evidence_items": describe([x for x in (n_evidence(q["evidence"]) for q in sub) if x is not None]),
        }
    doc_tokens = [len(ENC.encode(d["context"])) for d in corpus]
    src = Counter(q["source"] for q in qs)
    return {
        "n_questions": len(qs),
        "question_type": dict(Counter(q["question_type"] for q in qs)),
        "by_type": by_type,
        "duplicate_questions": sum(c - 1 for c in Counter(qn).values() if c > 1),
        "duplicate_ids": len(qs) - len({q["id"] for q in qs}),
        "corpus": {"n_novels": len(corpus), "tokens_o200k_total": int(sum(doc_tokens)),
                   "tokens_per_novel": describe(doc_tokens)},
        "questions_per_novel": describe(list(src.values())),
        "novels_with_questions": len(src),
    }, qs


def figures(train, dev, grb_q) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.2))
    bins = np.arange(0, 41, 2)
    ax[0].hist([ntok(r["answer"]) for r in dev], bins=bins, alpha=.6, density=True, label="HotpotQA dev")
    ax[0].hist([ntok(q["answer"]) for q in grb_q], bins=bins, alpha=.6, density=True, label="GRB Novel")
    ax[0].set_xlabel("answer length (words, clipped at 40)"); ax[0].set_ylabel("density"); ax[0].legend()
    types = Counter(q["question_type"] for q in grb_q)
    ax[1].barh(list(types), list(types.values()), color="#4C72B0")
    ax[1].set_xlabel("questions"); ax[1].set_title("GRB Novel question types", fontsize=9)
    fig.tight_layout(); fig.savefig(OUT / "eda_lengths_types.pdf"); fig.savefig(OUT / "eda_lengths_types.png", dpi=150)


def main():
    hp, train, dev = hotpot()
    g, gq = grb()
    comp = {
        "answer_words_median": {"hotpotqa_dev": hp["dev"]["answer_words"]["median"],
                                "grb_novel": float(np.median([ntok(q["answer"]) for q in gq]))},
        "question_words_median": {"hotpotqa_dev": hp["dev"]["question_words"]["median"],
                                  "grb_novel": float(np.median([ntok(q["question"]) for q in gq]))},
    }
    res = {"hotpotqa": hp, "graphrag_bench_novel": g, "comparison": comp}
    save_json(res, OUT / "eda.json")
    figures(train, dev, gq)
    print(json.dumps(res, indent=1)[:6000])


if __name__ == "__main__":
    main()

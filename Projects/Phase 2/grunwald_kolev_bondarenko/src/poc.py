"""Proof of concept: end-to-end robustness pilot on HotpotQA bridge questions.

  sample -> pooled corpus -> index (BM25 | dense+rerank | entity graph)
         -> graph perturbation (random | targeted) at 1-5% (small scale) and 5-25% in steps of 5
            (large scale), 3 seeds each; control v1 + degree-matched control v2 at 25%
         -> retrieval top-5 -> shared generator -> EM / F1 / evidence recall
         -> paired bootstrap + McNemar, time / memory / token logging

Usage
  python poc.py --n 600 --retrieval-only           # no LLM calls
  python poc.py --n 600                            # + GPT-5.4-mini answers (needs OPENAI_API_KEY)
  python poc.py --n 600 --model gpt-4o-mini-2024-07-18   # Phase 1 reader
"""
from __future__ import annotations

import argparse
import time
from datetime import datetime

import numpy as np

from common import PROC, RESULTS, Timer, exact_match, f1_score, hardware_info, load_json, peak_rss_gb, save_json
from data import build as build_sample
from stats import mcnemar, paired_bootstrap

K = 5
SEEDS = (0, 1, 2)
FRACS_SMALL = (0.01, 0.02, 0.03, 0.04, 0.05)  # bridge edges are ~3.7% of all edges
FRACS_LARGE = (0.05, 0.10, 0.15, 0.20, 0.25)
FRACS = tuple(sorted(set(FRACS_SMALL + FRACS_LARGE)))


def recall_at(ranked_titles, gold, k):
    top = set(ranked_titles[:k])
    return sum(t in top for t in gold) / len(gold), float(all(t in top for t in gold))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=600)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--model", default=None)
    ap.add_argument("--retrieval-only", action="store_true")
    ap.add_argument("--limit", type=int, default=None, help="only the first N questions (smoke test)")
    a = ap.parse_args()

    timer = Timer()
    t_start = time.perf_counter()
    sp = PROC / f"sample_bridge_{a.n}_s{a.seed}.json"
    if not sp.exists():
        build_sample(a.n, a.seed)
    sample = load_json(sp)
    corpus = load_json(PROC / f"corpus_bridge_{a.n}_s{a.seed}.json")
    questions = sample["questions"][: a.limit] if a.limit else sample["questions"]
    title2pid = {p["title"]: p["pid"] for p in corpus}
    print(f"{len(questions)} questions, {len(corpus)} passages")

    # every run gets its own folder, so earlier results are never overwritten
    from generate import DEFAULT_MODEL  # no API key or openai import needed here
    model = a.model or DEFAULT_MODEL
    tag = "retrieval" if a.retrieval_only else model.rsplit("-", 3)[0]  # e.g. gpt-5.4-mini
    stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    run_dir = RESULTS / "poc" / "runs" / f"{stamp}_{tag}_n{len(questions)}"
    print("output folder", run_dir)

    # ------------------------------------------------------------ indexing
    from graph import EntityGraph
    from retrievers import BM25, DenseRerank

    with timer.stage("index_bm25"):
        bm25 = BM25(corpus)
    with timer.stage("index_dense_embed"):
        dense = DenseRerank(corpus)
    with timer.stage("index_graph_ner"):
        graph = EntityGraph(corpus)
    gstats = graph.stats()
    print("graph", gstats)

    # ------------------------------------------------------------ retrieval
    runs: dict[str, list[list[int]]] = {}
    with timer.stage("retrieve_bm25"):
        runs["bm25"] = [bm25.search(q["question"], 10) for q in questions]
    with timer.stage("retrieve_dense"):
        dscores = [dense.dense_scores(q["question"]) for q in questions]
        runs["dense"] = [[int(i) for i in np.argsort(-s)[:10]] for s in dscores]
    with timer.stage("retrieve_dense_rerank"):
        runs["dense_rerank"] = [dense.search(q["question"], 10) for q in questions]

    def graph_run():
        return [graph.search(q["question"], 10, dense_scores=s) for q, s in zip(questions, dscores)]

    with timer.stage("retrieve_graph_clean"):
        runs["graph_clean"] = graph_run()
    perturb_log = []
    with timer.stage("perturb_and_retrieve_graph"):
        for mode in ("random", "targeted"):
            for frac in FRACS:
                for s in SEEDS:
                    perturb_log.append(graph.perturb(mode, frac, s, sample["questions"], title2pid))
                    runs[f"graph_{mode}{round(frac*100)}_s{s}"] = graph_run()
        perturb_log.append(graph.perturb("control", 0.25, 0, sample["questions"], title2pid))
        runs["graph_control25_s0"] = graph_run()
        for s in SEEDS:  # degree-matched control over the same seeds as random/targeted (report: seeds 0-2)
            perturb_log.append(graph.perturb("control_v2", 0.25, s, sample["questions"], title2pid))
            runs[f"graph_control25_v2_s{s}"] = graph_run()
        graph.reset()

    def titles(run):
        return [[corpus[i]["title"] for i in r] for r in run]

    retrieval = {}
    per_q_recall = {}
    for name, run in runs.items():
        tt = titles(run)
        rec = {}
        for k in (2, 5, 10):
            r = [recall_at(t, q["gold_titles"], k) for t, q in zip(tt, questions)]
            rec[f"recall@{k}"] = round(float(np.mean([x[0] for x in r])), 4)
            rec[f"all_gold@{k}"] = round(float(np.mean([x[1] for x in r])), 4)
            if k == K:
                per_q_recall[name] = [x[1] for x in r]
        retrieval[name] = rec

    # ------------------------------------------------------------ generation
    gen_res, usage, gen_meta = {}, None, None
    per_q_f1, per_q_em = {}, {}
    if not a.retrieval_only:
        from generate import Generator, build_prompt
        with timer.stage("load_generator"):
            gen = Generator(a.model)
        conds = ["closed_book"] + list(runs)
        with timer.stage("generate"):
            for name in conds:
                prompts = [build_prompt(q["question"], None if name == "closed_book"
                                        else [corpus[i] for i in runs[name][qi][:K]])
                           for qi, q in enumerate(questions)]
                preds = gen.batch(prompts)
                f1s = [f1_score(p, q["answer"]) for p, q in zip(preds, questions)]
                ems = [exact_match(p, q["answer"]) for p, q in zip(preds, questions)]
                per_q_f1[name], per_q_em[name] = f1s, ems
                gen_res[name] = {"EM": round(100 * float(np.mean(ems)), 2), "F1": round(100 * float(np.mean(f1s)), 2)}
                save_json({"condition": name, "predictions": preds,
                           "retrieved_pids": None if name == "closed_book" else [[int(i) for i in r[:K]] for r in runs[name]]},
                          run_dir / "predictions" / f"{name}.json")
                print(f"{name:24s} EM {gen_res[name]['EM']:6.2f}  F1 {gen_res[name]['F1']:6.2f}")
        usage = gen.usage
        gen_meta = {"backend": "openai", "model": gen.model}

    # ------------------------------------------------------------ statistics
    def seed_mean(d, prefix):
        return np.mean([d[f"{prefix}_s{s}"] for s in SEEDS], axis=0)

    tests = {}
    src = per_q_f1 if per_q_f1 else per_q_recall
    metric = "F1" if per_q_f1 else f"all_gold@{K}"
    if src:
        clean = np.asarray(src["graph_clean"])
        r25, t25 = seed_mean(src, "graph_random25"), seed_mean(src, "graph_targeted25")
        tests[f"{metric}: targeted25 - random25 (H1 core)"] = paired_bootstrap(t25, r25)
        tests[f"{metric}: targeted25 - clean"] = paired_bootstrap(t25, clean)
        tests[f"{metric}: random25 - clean"] = paired_bootstrap(r25, clean)
        tests[f"{metric}: control25 - clean (negative control v1)"] = paired_bootstrap(src["graph_control25_s0"], clean)
        tests[f"{metric}: control25_v2 - clean (degree-matched control)"] = paired_bootstrap(src["graph_control25_v2_s0"], clean)
        tests[f"{metric}: control25_v2 seeds 0-2 - clean"] = paired_bootstrap(seed_mean(src, "graph_control25_v2"), clean)
        tests[f"{metric}: targeted25_s0 - control25_v2 (bridge effect)"] = paired_bootstrap(src["graph_targeted25_s0"], src["graph_control25_v2_s0"])
        tests[f"{metric}: graph_clean - dense_rerank"] = paired_bootstrap(clean, src["dense_rerank"])
        tests[f"{metric}: graph_targeted25 - dense_rerank (H4)"] = paired_bootstrap(t25, src["dense_rerank"])
        if per_q_em:
            tests["EM McNemar: graph_clean vs graph_targeted25_s0"] = mcnemar(per_q_em["graph_clean"], per_q_em["graph_targeted25_s0"])
            tests["EM McNemar: graph_clean vs dense_rerank"] = mcnemar(per_q_em["graph_clean"], per_q_em["dense_rerank"])

    # ------------------------------------------------------------ resources
    import torch
    mem = {"peak_rss_gb": round(peak_rss_gb(), 2)}
    if torch.backends.mps.is_available():
        mem["mps_driver_allocated_gb"] = round(torch.mps.driver_allocated_memory() / 1024**3, 2)
    cost = None
    if usage:
        from generate import PRICES
        pin, pout = PRICES[gen_meta["model"]]
        cost = round((usage["prompt_tokens"] * pin + usage["completion_tokens"] * pout) / 1e6, 4)

    out = {
        "config": {"n": len(questions), "sample_seed": a.seed, "k": K, "perturb_seeds": SEEDS, "fracs": FRACS,
                   "fracs_small": FRACS_SMALL, "fracs_large": FRACS_LARGE,
                   "ids_sha256": sample["sha256_ids"], "run": run_dir.name, "generator": gen_meta},
        "corpus_passages": len(corpus), "graph": gstats, "perturbations": perturb_log,
        "retrieval": retrieval, "generation": gen_res, "tests": tests,
        "usage": usage, "cost_usd": cost,
        "time_s": {k: round(v, 2) for k, v in timer.stages.items()} | {"total": round(time.perf_counter() - t_start, 2)},
        "memory": mem, "hardware": hardware_info(),
    }
    out_path = run_dir / f"poc_{tag}_n{len(questions)}.json"
    save_json(out, out_path)
    print("saved", out_path)
    from figures import main as plot_figures
    plot_figures(out_path)  # robustness curves next to the JSON
    print("tests", tests)
    print("time", out["time_s"], "memory", mem, "cost", cost)


if __name__ == "__main__":
    main()

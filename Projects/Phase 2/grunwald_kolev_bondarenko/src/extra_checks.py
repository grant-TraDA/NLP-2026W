"""Extra checks added after the meeting #8 Q&A (Phase 2 rebuttal).

Needs no API key and no encoder: it uses the entity graph alone and the saved
predictions of the committed GPT-5.4-mini run (results/poc/runs/example/).

  1. Entity-only PPR (no dense seeds): how much of the hybrid's recall the graph carries   (Q11)
  2. Bridge edges cut for one question at a time vs for all questions at once            (Q6)
  3. Seed-edge split: bridge edges whose entity is a question entity vs the others       (control confound)
  4. H1 F1 gap on questions the closed-book reader gets wrong                            (Q12)
  5. Degree-matched control v2 over seeds 0-2 (hybrid retrieval, restored run files)
  6. Error analysis of the EM flips clean -> targeted 25% (seed 0)

  cd src && python extra_checks.py      # about 8 minutes on a 2-core CPU
  -> results/poc/extra_checks.json, results/poc/error_analysis_targeted25_s0.csv
"""
from __future__ import annotations

import csv
import re

import numpy as np

from common import PROC, RESULTS, exact_match, f1_score, load_json, normalize_answer, save_json
from graph import EntityGraph, norm_ent
from stats import paired_bootstrap

N, SEED, K = 600, 2026, 5
RUN = RESULTS / "poc" / "runs" / "example"
REPORT_RUNS = RESULTS / "poc" / "runs" / "phase2_report"
NUM = {w: str(i) for i, w in enumerate("zero one two three four five six seven eight nine ten".split())}
ABSTAIN = re.compile(r"\b(unknown|not (?:stated|given|mentioned|provided)|cannot|no information|none)\b", re.I)


def pct(x):
    return round(100 * float(np.mean(x)), 1)


def main():
    sample = load_json(PROC / f"sample_bridge_{N}_s{SEED}.json")
    corpus = load_json(PROC / f"corpus_bridge_{N}_s{SEED}.json")
    qs = sample["questions"]
    t2p = {p["title"]: p["pid"] for p in corpus}
    gold = [{t2p[t] for t in q["gold_titles"]} for q in qs]
    g = EntityGraph(corpus)
    out = {"n": len(qs), "note": "graph-only retrieval = PPR from question entities, no dense seeds"}

    def run():  # all-gold@5 per question, entity seeds only
        return np.array([float(gold[i] <= set(g.search(q["question"], K, dense_scores=None)))
                         for i, q in enumerate(qs)])

    # 1. entity-only ablation -------------------------------------------------
    eo = {"clean": run()}
    for mode in ("random", "targeted"):
        for frac in (0.04, 0.25):
            eo[f"{mode}{round(frac * 100)}"] = np.mean(
                [(g.perturb(mode, frac, s, qs, t2p), run())[1] for s in (0, 1, 2)], axis=0)
    br = g.bridge_edges(qs, t2p)
    g.active[:] = True
    g.active[br] = False
    g._build_matrix()
    eo["all_bridges_only"] = run()

    # 2. per-question cuts -------------------------------------------------------
    perq = []
    for i, q in enumerate(qs):
        own = g.bridge_edges([q], t2p)
        g.active[:] = True
        g.active[own] = False
        g._build_matrix()
        perq.append(float(gold[i] <= set(g.search(q["question"], K, dense_scores=None))))
    eo["own_bridges_per_question"] = np.array(perq)

    # 3. seed-edge split at an equal budget ---------------------------------------
    qents = {j for q in qs for j in g.question_entities(q["question"])}
    is_seed = np.array([g.edges[i][1] in qents for i in br])
    seed_br, noseed_br = br[is_seed], br[~is_seed]
    budget = int(min(len(seed_br), len(noseed_br)))
    goldp = set().union(*gold)
    nonbridge_gold = np.flatnonzero(np.array([p in goldp for p, _ in g.edges]))
    nonbridge_gold = np.setdiff1d(nonbridge_gold, br)
    split = {}
    for name, pool in (("bridge_seed_entity", seed_br), ("bridge_other_entity", noseed_br),
                       ("nonbridge_gold_edges", nonbridge_gold)):
        vals = []
        for s in (0, 1, 2):
            rng = np.random.default_rng(s)
            drop = rng.choice(pool, budget, replace=False)
            g.active[:] = True
            g.active[drop] = False
            g._build_matrix()
            vals.append(run())
        split[name] = np.mean(vals, axis=0)
    g.reset()

    out["entity_only_all_gold@5"] = {k: pct(v) for k, v in eo.items()}
    out["entity_only_tests"] = {
        "targeted25 - random25": paired_bootstrap(eo["targeted25"], eo["random25"]),
        "all_bridges_only - clean": paired_bootstrap(eo["all_bridges_only"], eo["clean"]),
        "all_bridges_at_once - per_question": paired_bootstrap(eo["all_bridges_only"], eo["own_bridges_per_question"]),
    }
    out["seed_edge_split"] = {
        "bridge_edges": int(len(br)), "bridge_edges_to_question_entities": int(len(seed_br)),
        "questions_whose_seed_entity_is_a_bridge_entity": int(sum(
            bool({g.ent2id[e] for e in g.ents_per_p[t2p[q["gold_titles"][0]]] & g.ents_per_p[t2p[q["gold_titles"][1]]]}
                 & set(g.question_entities(q["question"]))) for q in qs)),
        "budget_edges": budget,
        "entity_only_all_gold@5": {"clean": pct(eo["clean"]), **{k: pct(v) for k, v in split.items()}},
        "tests": {f"{k} - clean": paired_bootstrap(v, eo["clean"]) for k, v in split.items()}
        | {"bridge_other_entity - nonbridge_gold_edges": paired_bootstrap(split["bridge_other_entity"], split["nonbridge_gold_edges"]),
           "bridge_seed_entity - bridge_other_entity": paired_bootstrap(split["bridge_seed_entity"], split["bridge_other_entity"])},
    }

    # 4. closed-book subset -------------------------------------------------------
    answers = [q["answer"] for q in qs]

    def preds(name):
        return load_json(RUN / "predictions" / f"{name}.json")["predictions"]

    def f1s(name):
        return np.array([f1_score(p, a) for p, a in zip(preds(name), answers)])

    cb_em = np.array([exact_match(p, a) for p, a in zip(preds("closed_book"), answers)])
    t25 = np.mean([f1s(f"graph_targeted25_s{s}") for s in (0, 1, 2)], axis=0)
    r25 = np.mean([f1s(f"graph_random25_s{s}") for s in (0, 1, 2)], axis=0)
    m = cb_em == 0
    out["h1_f1_gap_closed_book_wrong"] = {"n": int(m.sum()), "all_600": paired_bootstrap(t25, r25),
                                         "closed_book_em0": paired_bootstrap(t25[m], r25[m])}

    # 5. control v2 over seeds 0-2 (hybrid retrieval, from the restored Phase 2 files) --
    cv = load_json(REPORT_RUNS / "control_v2_seeds.json")
    clean = np.asarray(cv["clean"], float)
    mean3 = np.mean([np.asarray(cv[f"s{s}"], float) for s in (0, 1, 2)], axis=0)
    out["control_v2_seeds_0_2_all_gold@5"] = {"clean": pct(clean), **{f"s{s}": pct(cv[f"s{s}"]) for s in (0, 1, 2)},
                                             "mean - clean": paired_bootstrap(mean3, clean)}

    # 6. error analysis: EM correct on the clean graph, wrong after targeted 25% (seed 0) --
    clean_p, targ_p = preds("graph_clean"), preds("graph_targeted25_s0")
    rows, counts = [], {}
    for i, q in enumerate(qs):
        if not (exact_match(clean_p[i], q["answer"]) and not exact_match(targ_p[i], q["answer"])):
            continue
        a, b = [corpus[t2p[t]] for t in q["gold_titles"]]
        bridge = {norm_ent(e) for e in g.ents_per_p[a["pid"]] & g.ents_per_p[b["pid"]]}
        bridge |= {norm_ent(a["title"]), norm_ent(b["title"])}
        p = targ_p[i]
        np_ = norm_ent(p)
        gold_text = normalize_answer(a["text"] + " " + b["text"])
        if not p.strip() or ABSTAIN.search(p):
            kind = "abstention"
        elif f1_score(p, q["answer"]) > 0 or NUM.get(normalize_answer(p)) == normalize_answer(q["answer"]) \
                or NUM.get(normalize_answer(q["answer"])) == normalize_answer(p):
            kind = "surface-form mismatch (overlaps or equals the gold answer)"
        elif np_ in bridge:
            kind = "intermediate-hop answer (bridge entity or gold title)"
        elif normalize_answer(p) and normalize_answer(p) in gold_text:
            kind = "other entity from a gold passage"
        else:
            kind = "entity not in either gold passage"
        counts[kind] = counts.get(kind, 0) + 1
        rows.append({"id": q["id"], "question": q["question"], "gold": q["answer"],
                     "clean_answer": clean_p[i], "targeted25_s0_answer": p, "type": kind})
    out["error_analysis_targeted25_s0"] = {"n_flips": len(rows), "counts": counts,
                                          "reverse_flips": int(sum(not exact_match(c, q["answer"]) and exact_match(t, q["answer"])
                                                                   for c, t, q in zip(clean_p, targ_p, qs)))}
    path = RESULTS / "poc" / "error_analysis_targeted25_s0.csv"
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    save_json(out, RESULTS / "poc" / "extra_checks.json")
    import json
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()

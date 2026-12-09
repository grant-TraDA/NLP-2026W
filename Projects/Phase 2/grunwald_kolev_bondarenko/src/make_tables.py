"""Regenerate every PoC table of the Phase 2 report from saved outputs (no API key, no encoder, < 1 min).

  cd src && python make_tables.py
  -> results/tables/table{08..13,18}_*.csv, results/tables/predictions.csv, results/tables/MANIFEST.json

Each CSV names its source file, so any cell of the report can be traced to a saved run:
  results/poc/runs/example/poc_gpt-5.4-mini_n600.json            61-condition GPT-5.4-mini run (accuracy, F1 tests)
  results/poc/runs/phase2_report/poc_retrieval_n600.json         retrieval-only run (all-gold@5 tests)
  results/poc/runs/phase2_report/poc_gpt-4o-mini_n600.json       GPT-4o-mini reader (F1 column of Table 11)
  results/poc/runs/phase2_report/poc_gpt-5.4-mini_n600_M1Max.json 19-condition run used for runtime (Table 18)
  results/poc/runs/phase2_report/control_v2_seeds.json           control v2 over seeds 0-2 (retrieval)
  results/poc/extra_checks.json                                  graph-only checks and error analysis (extra_checks.py)
Table numbers follow the compiled report (report/Phase2/main.pdf).
"""
from __future__ import annotations

import csv
import hashlib
import json

import numpy as np
from decimal import ROUND_HALF_UP, Decimal

from common import RESULTS, PROC, exact_match, f1_score, load_json
from stats import paired_bootstrap

POC = RESULTS / "poc"
EX = POC / "runs" / "example" / "poc_gpt-5.4-mini_n600.json"
P2 = POC / "runs" / "phase2_report"
OUT = RESULTS / "tables"
SEEDS = (0, 1, 2)


def half_up(x, nd=1):
    """Round half away from zero (81.25 -> 81.3), as in the report; Python's round() would give 81.2."""
    d = x if isinstance(x, Decimal) else Decimal(repr(float(x)))
    return float(d.quantize(Decimal(1).scaleb(-nd), rounding=ROUND_HALF_UP))


def pts(x, nd=1):
    """Fraction -> percentage points, computed in decimal so 0.0715 gives 7.15 exactly, then half-up."""
    return half_up(Decimal(repr(float(x))) * 100, nd)


def write(name, header, rows, source):
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / name
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
        w.writerow([f"# source: {source}"])
    print(f"wrote {path.relative_to(RESULTS.parent)}")
    return path


def seed_mean(d, prefix, key):
    return float(np.mean([d[f"{prefix}_s{s}"][key] for s in SEEDS]))


def main():
    ex, ret = load_json(EX), load_json(P2 / "poc_retrieval_n600.json")
    g4o, m1 = load_json(P2 / "poc_gpt-4o-mini_n600.json"), load_json(P2 / "poc_gpt-5.4-mini_n600_M1Max.json")
    extra, cv2 = load_json(POC / "extra_checks.json"), load_json(P2 / "control_v2_seeds.json")
    R, G = ex["retrieval"], ex["generation"]
    written = []

    # Table 8: retrieval ------------------------------------------------------------
    rows = []
    for label, name in [("BM25", "bm25"), ("Dense (bge-base)", "dense"), ("Dense + rerank", "dense_rerank"),
                        ("Graph, clean", "graph_clean")]:
        rows.append([label, pts(R[name]["recall@2"]), pts(R[name]["recall@5"]), pts(R[name]["all_gold@5"])])
    for mode in ("random", "targeted"):
        for p in (10, 25):
            pre = f"graph_{mode}{p}"
            rows.append([f"Graph, {mode} {p}%"] + [pts(seed_mean(R, pre, k)) for k in ("recall@2", "recall@5", "all_gold@5")])
    for label, name in [("Graph, control v1 25%", "graph_control25_s0"), ("Graph, control v2 25%", "graph_control25_v2_s0")]:
        rows.append([label, pts(R[name]["recall@2"]), pts(R[name]["recall@5"]), pts(R[name]["all_gold@5"])])
    rows.append(["Graph, control v2 25%, all-gold@5 over seeds 0-2", "", "",
                 pts(np.mean([np.mean(cv2[f"s{s}"]) for s in SEEDS]))])
    written.append(write("table08_poc_retrieval.csv", ["condition", "R@2", "R@5", "all_gold@5"], rows,
                         f"{EX.name}; {P2.name}/control_v2_seeds.json"))

    # Table 9: dose-response ------------------------------------------------------------
    rows = []
    bridges = {1: "27%", 2: "55%", 3: "82%", 4: "100%", 25: "100%"}
    rows.append(["0%", "0%", pts(R["graph_clean"]["all_gold@5"]), pts(R["graph_clean"]["all_gold@5"]),
                 half_up(G["graph_clean"]["F1"], 1), half_up(G["graph_clean"]["F1"], 1)])
    for p in (1, 2, 3, 4, 25):
        rows.append([f"{p}%", bridges[p],
                     pts(seed_mean(R, f"graph_random{p}", "all_gold@5")), pts(seed_mean(R, f"graph_targeted{p}", "all_gold@5")),
                     half_up(seed_mean(G, f"graph_random{p}", "F1"), 1), half_up(seed_mean(G, f"graph_targeted{p}", "F1"), 1)])
    written.append(write("table09_dose_response.csv",
                         ["edges_removed", "share_of_bridge_edges", "all_gold@5_random", "all_gold@5_targeted",
                          "F1_random", "F1_targeted"], rows, EX.name))

    # Table 10: paired tests ------------------------------------------------------------
    def ci(t):
        return [pts(t["diff"]), f"[{pts(t['ci95'][0])}, {pts(t['ci95'][1])}]"]

    rt, et = ret["tests"], ex["tests"]
    cv_clean = np.asarray(cv2["clean"], float)
    cv_mean = np.mean([np.asarray(cv2[f"s{s}"], float) for s in SEEDS], axis=0)
    cv_test = paired_bootstrap(cv_mean, cv_clean)
    cb = extra["h1_f1_gap_closed_book_wrong"]
    rows = [
        ["Targeted 25% - random 25% (H1)"] + ci(rt["all_gold@5: targeted25 - random25 (H1 core)"]) + ci(et["F1: targeted25 - random25 (H1 core)"]),
        ["Targeted 25% - clean"] + ci(rt["all_gold@5: targeted25 - clean"]) + ci(et["F1: targeted25 - clean"]),
        ["Random 25% - clean"] + ci(rt["all_gold@5: random25 - clean"]) + ci(et["F1: random25 - clean"]),
        ["Control v1 - clean (seed 0)"] + ci(rt["all_gold@5: control25 - clean (negative control v1)"]) + ci(et["F1: control25 - clean (negative control v1)"]),
        ["Control v2 - clean (all-gold seeds 0-2, F1 seed 0)"] + ci(cv_test) + ci(et["F1: control25_v2 - clean (degree-matched control)"]),
        ["Targeted 25% - control v2 (seed 0)"] + ci(rt["all_gold@5: targeted25_s0 - control25_v2 (bridge effect)"]) + ci(et["F1: targeted25_s0 - control25_v2 (bridge effect)"]),
        [f"H1 gap, closed-book misses (n={cb['n']})", "", ""] + ci(cb["closed_book_em0"]),
        ["Graph clean - dense + rerank"] + ci(rt["all_gold@5: graph_clean - dense_rerank"]) + ci(et["F1: graph_clean - dense_rerank"]),
    ]
    rows.append(["McNemar EM p: clean vs targeted 25% s0", "", "", et["EM McNemar: graph_clean vs graph_targeted25_s0"].get("p"), ""])
    rows.append(["McNemar EM p: clean vs dense + rerank", "", "", et["EM McNemar: graph_clean vs dense_rerank"].get("p"), ""])
    written.append(write("table10_paired_tests.csv", ["comparison", "all_gold@5_diff", "all_gold@5_ci95", "F1_diff", "F1_ci95"],
                         rows, f"{P2.name}/poc_retrieval_n600.json (all-gold); {EX.name} (F1); extra_checks.json"))

    # Table 11: answers ------------------------------------------------------------
    G4 = g4o["generation"]
    rows = []
    for label, name in [("Closed-book", "closed_book"), ("BM25", "bm25"), ("Dense (bge-base)", "dense"),
                        ("Dense + rerank", "dense_rerank"), ("Graph, clean", "graph_clean")]:
        rows.append([label, half_up(G[name]["EM"], 1), half_up(G[name]["F1"], 1), half_up(G4[name]["F1"], 1)])
    for mode in ("random", "targeted"):
        for p in (10, 25):
            pre = f"graph_{mode}{p}"
            rows.append([f"Graph, {mode} {p}%", half_up(seed_mean(G, pre, "EM"), 1), half_up(seed_mean(G, pre, "F1"), 1),
                         half_up(seed_mean(G4, pre, "F1"), 1)])
    for label, name in [("Graph, control v1 25%", "graph_control25_s0"), ("Graph, control v2 25%", "graph_control25_v2_s0")]:
        rows.append([label, half_up(G[name]["EM"], 1), half_up(G[name]["F1"], 1), half_up(G4[name]["F1"], 1)])
    written.append(write("table11_poc_answers.csv", ["condition", "EM_gpt54mini", "F1_gpt54mini", "F1_gpt4omini"], rows,
                         f"{EX.name}; {P2.name}/poc_gpt-4o-mini_n600.json"))

    # Table 12: graph-only ------------------------------------------------------------
    eo, sp = extra["entity_only_all_gold@5"], extra["seed_edge_split"]["entity_only_all_gold@5"]
    rows = [["Clean", eo["clean"]], ["Random 4%", eo["random4"]], ["Random 25%", eo["random25"]],
            ["Targeted 4%", eo["targeted4"]], ["Targeted 25%", eo["targeted25"]],
            ["All bridge edges, all questions at once", eo["all_bridges_only"]],
            ["Own bridge edges, one question at a time", eo["own_bridges_per_question"]],
            ["Bridge edges to question entities (1,249)", sp["bridge_seed_entity"]],
            ["Bridge edges to other entities (1,249)", sp["bridge_other_entity"]],
            ["Non-bridge edges of gold passages (1,249)", sp["nonbridge_gold_edges"]]]
    written.append(write("table12_graph_only.csv", ["condition", "all_gold@5"], rows, "extra_checks.json"))

    # Table 13: error types ------------------------------------------------------------
    ea = extra["error_analysis_targeted25_s0"]
    rows = sorted(([k, v] for k, v in ea["counts"].items()), key=lambda r: -r[1])
    rows += [["total", ea["n_flips"]], ["reverse flips (wrong -> right)", ea["reverse_flips"]]]
    written.append(write("table13_error_types.csv", ["error_type", "count"], rows,
                         "extra_checks.json; cases in results/poc/error_analysis_targeted25_s0.csv"))

    # Table 18: runtime and memory ------------------------------------------------------------
    t, u = m1["time_s"], m1["usage"]
    rows = [[k, v] for k, v in t.items()]
    rows += [["peak_rss_gb", m1["memory"]["peak_rss_gb"]], ["mps_allocated_gb", m1["memory"].get("mps_driver_allocated_gb")],
             ["new_api_calls", u["calls"]], ["cached_prompts", u["cached"]], ["prompt_tokens", u["prompt_tokens"]],
             ["completion_tokens", u["completion_tokens"]], ["mean_latency_s", round(u["seconds"] / u["calls"], 2)],
             ["cost_usd_gpt54mini_new_calls", m1["cost_usd"]],
             ["cost_usd_gpt4omini_new_calls_initial_run", load_json(P2 / "poc_gpt-4o-mini_n600_initial.json")["cost_usd"]],
             ["cost_usd_gpt4omini_new_calls_control_rerun", g4o["cost_usd"]],
             ["hardware", f"{m1['hardware']['cpu']}, {m1['hardware']['ram_gb']} GB, {m1['hardware']['os']}"]]
    written.append(write("table18_runtime.csv", ["item", "value"], rows, f"{P2.name}/poc_gpt-5.4-mini_n600_M1Max.json"))

    # per-question predictions of the committed run ------------------------------------
    qs = load_json(PROC / "sample_bridge_600_s2026.json")["questions"]
    pred_dir = POC / "runs" / "example" / "predictions"
    rows = []
    for f in sorted(pred_dir.glob("*.json")):
        preds = load_json(f)["predictions"]
        for q, p in zip(qs, preds):
            rows.append([q["id"], f.stem, q["answer"], p, exact_match(p, q["answer"]), round(f1_score(p, q["answer"]), 4)])
    written.append(write("predictions.csv", ["question_id", "condition", "gold", "prediction", "EM", "F1"], rows,
                         "results/poc/runs/example/predictions/*.json (run 2026-11-18_13-28-18, gpt-5.4-mini-2026-03-17)"))

    manifest = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in written}
    with open(OUT / "MANIFEST.json", "w", encoding="utf-8") as f:
        json.dump({"inputs": [str(EX.relative_to(RESULTS.parent))] + [str((P2 / n).relative_to(RESULTS.parent)) for n in
                   ("poc_retrieval_n600.json", "poc_gpt-4o-mini_n600.json", "poc_gpt-5.4-mini_n600_M1Max.json", "control_v2_seeds.json")]
                   + ["results/poc/extra_checks.json"], "outputs_sha256": manifest}, f, indent=2)
    print("wrote results/tables/MANIFEST.json")


if __name__ == "__main__":
    main()

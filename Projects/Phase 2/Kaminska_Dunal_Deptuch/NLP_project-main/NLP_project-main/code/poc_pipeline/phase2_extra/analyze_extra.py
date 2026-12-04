"""Analyses of the Phase 2 extra runs (B8-B11), on top of the regraded PoC run.

  python phase2_extra/analyze_extra.py [--extra-run ../../results/phase2_extra/run]
                                       [--poc-run ../../results/poc/full_regrade]

Reads the extra run's raw outputs and the PoC run's graded files; writes EXTRA/metrics/:
  control_2x2.csv          M0-M3: share predicted relevant by chart (misleading / original) x gold label
  control_flag_rates.csv   flags on original charts: all items and the spec-clean subset (B6)
  m2_wrong.csv             M2 with a wrong misleader description vs M2 (macro-F1, share relevant, kappa)
  m2_text_only.csv         M2-T vs M2 (macro-F1 etc.)
  rerun_variability.csv    committee run 1 vs run 2 on the same chart: answer and correctness changes
  rerun_outcomes.csv       cross-chart outcomes (CC/CI/IC/II) in run 1 and run 2 per model
  original_correct_counts.csv  RQ2 denominators per model x misleader / question type (run 1)
  cost_by_model.csv, cost_by_method.csv   measured time, tokens, peak VRAM and peak CPU RAM
  extra_summary.json       all of the above as numbers for export_latex.py
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from analyze import CLASSES, cost_table, macro_f1, metrics  # noqa: E402
from common import REPO, read_jsonl, write_json  # noqa: E402
from grade import GT, _norm_text, det_grade, parse_defects, parse_m3, parse_yes_no  # noqa: E402

COMMITTEE = ["qwen", "internvl", "kimi"]
METHOD_OF = {"m0_detect": "M0", "m1_plain": "M1", "m2_defect_aware": "M2", "m3_cot": "M3",
             "m2_text_only": "M2T", "m2_wrong": "M2W"}


def relevance_rows(raw, questions):
    """Relevance predictions from raw Qwen outputs of the extra run (any set, M0 expanded to both questions)."""
    rows = []
    for r in raw:
        m = METHOD_OF.get(r["method"])
        if m is None:
            continue
        labs = ["affected", "unaffected"] if m == "M0" else [r["label"]]
        for lab in labs:
            q = questions.loc[(r["sample_id"], lab)]
            if m == "M0":
                d = parse_defects(r["output"])
                pred = "parse_error" if d is None else ("relevant" if d else "irrelevant")
                extra = dict(defects=";".join(d or []))
            elif m == "M3":
                yn, d = parse_m3(r["output"])
                pred = {"yes": "relevant", "no": "irrelevant"}.get(yn, "parse_error")
                extra = dict(defects=None if d is None else ";".join(d))
            else:
                pred = {"yes": "relevant", "no": "irrelevant"}.get(parse_yes_no(r["output"]), "parse_error")
                extra = {}
            rows.append(dict(method=m, chart="original" if r["set"] == "clean" else "misleading",
                             sample_id=r["sample_id"], label=lab, truth=GT[lab], misleader=q.misleader,
                             question_class=q.question_class, pred=pred, **extra))
    return pd.DataFrame(rows)


def kappa(a, b):
    return float(cohen_kappa_score(a, b)) if len(set(a)) > 1 or len(set(b)) > 1 else np.nan


def peak_ram(run):
    out = {}
    for m in COMMITTEE + ["judge"]:
        f = os.path.join(run, "logs", m, "ram_trace.csv")
        if os.path.exists(f):
            r = pd.read_csv(f)
            if len(r):
                out[m] = dict(peak_ram_used_gib=round(r.ram_used_mib.max() / 1024, 1),
                              peak_tree_rss_gib=round(r.tree_rss_mib.max() / 1024, 1),
                              ram_total_gib=round(r.ram_total_mib.max() / 1024, 1))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--extra-run", default=os.path.join(REPO, "results/phase2_extra/run"))
    ap.add_argument("--poc-run", default=os.path.join(REPO, "results/poc/full_regrade"))
    ap.add_argument("--audit", default=os.path.join(REPO, "results/phase2_extra/original_chart_audit.csv"))
    a = ap.parse_args()
    run, poc = a.extra_run, a.poc_run
    if not all(os.path.exists(os.path.join(run, "raw", f"{m}.jsonl")) for m in COMMITTEE):
        print(f"no extra-run outputs in {run}/raw (run run_phase2_extra.sh first); nothing to analyse")
        return
    md = os.path.join(run, "metrics")
    os.makedirs(md, exist_ok=True)
    pp = pd.read_csv(os.path.join(poc, "graded/predictions.csv"))
    questions = pp[pp.method == "M1"].set_index(["sample_id", "label"], drop=False)
    raw = {m: read_jsonl(os.path.join(run, "raw", f"{m}.jsonl")) for m in COMMITTEE}
    S = {}

    # ---------------------------------------------------------------- B8 original-chart control (M0-M3)
    ex = relevance_rows(raw["qwen"], questions)
    ex.to_csv(os.path.join(md, "relevance_predictions_extra.csv"), index=False)
    orig = ex[ex.chart == "original"]
    mis = pp[pp.method.isin(["M0", "M1", "M2", "M3"])].assign(chart="misleading")
    both = pd.concat([mis[["method", "chart", "sample_id", "label", "truth", "pred"]],
                      orig[["method", "chart", "sample_id", "label", "truth", "pred"]]], ignore_index=True)
    c22 = (both.assign(rel=both.pred == "relevant")
           .groupby(["method", "chart", "truth"]).rel.agg(["mean", "size"]).reset_index())
    c22.to_csv(os.path.join(md, "control_2x2.csv"), index=False)
    S["control_2x2"] = c22.to_dict("records")
    au = pd.read_csv(a.audit)
    o_au = au[au.version == "original"].set_index("sample_id")
    clean = set(o_au.index[o_au.n_features == 0])
    fr = []
    for m in ["M0", "M1", "M2", "M3"]:
        g = orig[orig.method == m]
        if m == "M0":
            g = g.drop_duplicates("sample_id")          # one detection per chart
        for subset, h in [("all", g), ("spec-clean", g[g.sample_id.isin(clean)])]:
            fr.append(dict(method=m, subset=subset, unit="chart" if m == "M0" else "question", n=len(h),
                           n_items=h.sample_id.nunique(), flag_rate=float((h.pred == "relevant").mean()) if len(h)
                           else np.nan, parse_errors=int((h.pred == "parse_error").sum())))
    fr = pd.DataFrame(fr)
    fr.to_csv(os.path.join(md, "control_flag_rates.csv"), index=False)
    S["control_flag_rates"] = fr.to_dict("records")
    S["spec_clean_items"] = len(clean)
    m0o = orig[orig.method == "M0"].drop_duplicates("sample_id")
    flags = [d.split(";") if isinstance(d, str) and d else [] for d in m0o.defects]
    S["m0_original_flags"] = int(sum(len(f) for f in flags))
    S["m0_original_flags_target"] = int(sum(t in f for t, f in zip(m0o.misleader, flags)))

    # ---------------------------------------------------------------- B9 M2-T, B10 M2-wrong (misleading chart)
    m2 = pp[pp.method == "M2"].set_index(["sample_id", "label"]).pred
    for key, meth in [("m2_text_only", "M2T"), ("m2_wrong", "M2W")]:
        g = ex[ex.method == meth]
        if not len(g):
            continue
        r = dict(method=meth, **metrics(g))
        j = g.set_index(["sample_id", "label"]).pred
        idx = j.index.intersection(m2.index)
        r["kappa_with_M2"] = kappa(m2[idx].tolist(), j[idx].tolist())
        r["agreement_with_M2"] = float((m2[idx] == j[idx]).mean())
        m2m = metrics(pp[pp.method == "M2"])
        r["M2_macro_f1"], r["M2_predicted_relevant_rate"] = m2m["macro_f1"], m2m["predicted_relevant_rate"]
        pd.DataFrame([r]).to_csv(os.path.join(md, f"{key}.csv"), index=False)
        S[key] = r
    wm = pd.read_csv(os.path.join(REPO, "results/phase2_extra/m2_wrong_map.csv"))
    S["m2_wrong_map"] = dict(n_items=len(wm), min_candidates=int(wm.n_candidates.min()),
                             max_candidates=int(wm.n_candidates.max()))

    # ---------------------------------------------------------------- B11 committee repeat (run 2 vs run 1)
    q1 = pd.read_csv(os.path.join(poc, "graded/qa.csv"))
    q1["key"] = q1.model + "|" + q1.set + "|" + q1.sample_id + "|" + q1.label
    rows2 = []
    for m in COMMITTEE:
        for r in raw[m]:
            if r["method"] != "qa":
                continue
            rows2.append(dict(key=f"{m}|{r['set']}|{r['sample_id']}|{r['label']}", model=m, set=r["set"],
                              sample_id=r["sample_id"], label=r["label"], answer2=r["output"].strip(),
                              correct2=det_grade(r["gold"], r["output"], r["question"])))
    q2 = pd.DataFrame(rows2)
    if len(q2):
        j = q1.merge(q2[["key", "answer2", "correct2"]], on="key")
        j["answer_changed"] = [_norm_text(x) != _norm_text(y) for x, y in zip(j.answer.astype(str), j.answer2)]
        j["correct_changed"] = j.correct.astype(bool) != j.correct2.astype(bool)
        var = (j.assign(chart=j.set.map({"clean": "original", "misleading": "misleading"}))
               .groupby(["model", "chart"]).agg(n=("key", "size"), answer_changed=("answer_changed", "mean"),
                                                 correct_changed=("correct_changed", "mean"),
                                                 acc_run1=("correct", "mean"), acc_run2=("correct2", "mean"))
               .reset_index())
        var.to_csv(os.path.join(md, "rerun_variability.csv"), index=False)
        j.to_csv(os.path.join(md, "rerun_answers.csv"), index=False)
        S["rerun_variability"] = var.to_dict("records")
        S["rerun_overall"] = dict(n=len(j), answer_changed=float(j.answer_changed.mean()),
                                  correct_changed=float(j.correct_changed.mean()))
        # cross-chart outcomes per run (the effect already reported) and M4 on run 2
        out = []
        for run_id, col in [("run1", "correct"), ("run2", "correct2")]:
            piv = j.pivot_table(index=["model", "sample_id", "label"], columns="set", values=col, aggfunc="first")
            piv = piv.dropna()
            oc = (piv["clean"].astype(bool).map({True: "C", False: "I"}) +
                  piv["misleading"].astype(bool).map({True: "C", False: "I"})).rename("outcome").reset_index()
            for (m, lab), g in oc.groupby(["model", "label"]):
                cc = g[g.outcome.str[0] == "C"]
                out.append(dict(run=run_id, model=m, label=lab, n=len(g), **g.outcome.value_counts().to_dict(),
                                n_original_correct=len(cc), flip_rate=float((cc.outcome == "CI").mean())
                                if len(cc) else np.nan))
            if run_id == "run2":
                vote = oc.groupby(["sample_id", "label"]).outcome.agg(
                    lambda s: "relevant" if (s == "CI").sum() >= 2 else "irrelevant" if (s == "CC").sum() >= 2
                    else "undetermined").rename("pred").reset_index()
                vote["truth"] = vote.label.map(GT)
                S["m4_run2"] = metrics(vote)
                m4 = pp[pp.method == "M4"].set_index(["sample_id", "label"]).pred
                v = vote.set_index(["sample_id", "label"]).pred
                S["m4_run2"]["agreement_with_run1"] = float((m4.reindex(v.index) == v).mean())
        ro = pd.DataFrame(out).fillna(0)
        ro.to_csv(os.path.join(md, "rerun_outcomes.csv"), index=False)
        S["rerun_outcomes"] = ro.to_dict("records")

    # ---------------------------------------------------------------- RQ2 denominators (run 1, appendix)
    oc1 = pd.read_csv(os.path.join(poc, "graded/outcomes.csv")).merge(
        questions[["sample_id", "label", "misleader", "question_class"]].reset_index(drop=True),
        on=["sample_id", "label"])
    occ = oc1[oc1.clean_correct]
    cnt = pd.concat([occ.groupby(["model", "misleader"]).size().rename("n").reset_index().assign(by="misleader")
                     .rename(columns={"misleader": "group"}),
                     occ.groupby(["model", "question_class"]).size().rename("n").reset_index().assign(by="question_class")
                     .rename(columns={"question_class": "group"})], ignore_index=True)
    cnt.to_csv(os.path.join(md, "original_correct_counts.csv"), index=False)
    S["original_correct_total"] = occ.groupby("model").size().to_dict()

    # ---------------------------------------------------------------- runtime (measured)
    if os.path.isdir(os.path.join(run, "logs")):
        cost, cost_m = cost_table(run, [])
        ram = peak_ram(run)
        cost["peak_ram_used_gib"] = cost.model.map(lambda m: ram.get(m, {}).get("peak_ram_used_gib"))
        cost["peak_tree_rss_gib"] = cost.model.map(lambda m: ram.get(m, {}).get("peak_tree_rss_gib"))
        cost.to_csv(os.path.join(md, "cost_by_model.csv"), index=False)
        cost_m.to_csv(os.path.join(md, "cost_by_method.csv"), index=False)
        S["peak_ram"] = ram
        kt = os.path.join(run, "kernel_timing.txt")
        if os.path.exists(kt):
            S["kernel_timing"] = dict(line.split("=", 1) for line in open(kt).read().split() if "=" in line)
    man = os.path.join(run, "manifest.json")
    S["backend"] = json.load(open(man)).get("backend") if os.path.exists(man) else None
    write_json(os.path.join(md, "extra_summary.json"), S)
    print(json.dumps({k: S[k] for k in ["control_flag_rates", "m2_text_only", "m2_wrong", "rerun_overall"]
                      if k in S}, indent=1, default=str)[:3000])


if __name__ == "__main__":
    main()

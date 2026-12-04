"""Merge annotator exports into the final affected / unaffected question dataset.

    python annot_merge.py --pack annotation_pack --exports returned/ --out poc_qa

Output (poc_qa/):
    poc_qa.jsonl / poc_qa.csv   one row per (chart pair, question):
        label = "affected"   AttackViz questions the misleader is known to break
                "unaffected" questions accepted by annotators
    overlap_review.csv          shared items: each annotator's questions side by side,
                                plus same-question answer disagreements to resolve
    flagged_questions.csv       AttackViz "affected" questions annotators flagged for removal
                                (--drop-flagged removes them from poc_qa)
    summary.json                counts per misleader / class / origin
"""
import argparse
import glob
import json
import os
import re

import numpy as np
import pandas as pd


def norm(s):
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s.%-]", "", str(s).lower())).strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pack", default="annotation_pack")
    ap.add_argument("--exports", required=True, help="folder with the returned batch_*.json files")
    ap.add_argument("--out", default="poc_qa")
    ap.add_argument("--include-unsure", action="store_true", help="keep questions marked 'unsure'")
    ap.add_argument("--drop-flagged", action="store_true",
                    help="remove AttackViz questions flagged for removal from poc_qa")
    ap.add_argument("--min-flags", type=int, default=1,
                    help="how many annotators must flag a question before it counts as flagged")
    ap.add_argument("--primary-only", action="store_true",
                    help="final item format: keep only each item's main AttackViz question (primary) and drop "
                         "items that lack a relevant or an irrelevant question")
    ap.add_argument("--per-item", type=int, default=0,
                    help="keep at most N unaffected questions per item (0 = keep all accepted)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    items = {json.loads(l)["sample_id"]: json.loads(l) for l in open(f"{a.pack}/items.jsonl", encoding="utf-8")}

    rows = []
    for sid, it in items.items():
        base = dict(sample_id=sid, chart_id=it["chart_id"], source_split=it["source_split"], chart_type=it["chart_type"],
                    misleader=it["misleader"], clean_image=it["images"]["clean"], misleading_image=it["images"]["misleading"])
        for k in it["known_affected"]:
            rows.append(dict(base, label="affected", origin="attackviz", qid=k["qid"], question=k["question"], answer=str(k["gold"]),
                             question_class=it["question_class"] if k["primary"] else None,
                             misleading_answer_ref=k.get("misleading_answer"), primary=k["primary"],
                             annotators="", rationale="", confidence="", n_annotators=0))

    # ---- annotator exports
    ann_rows, unfinished, flag_rows, seen, unsure_skipped = [], [], [], {}, set()
    for f in sorted(glob.glob(os.path.join(a.exports, "*.json"))):
        ex = json.load(open(f, encoding="utf-8"))
        who = ex.get("annotator") or os.path.basename(f)
        for sid, st in ex["items"].items():
            if sid not in items:
                continue
            seen.setdefault(sid, set()).add(who)
            for qid, fl in (st.get("flags") or {}).items():
                if fl.get("flag"):
                    flag_rows.append(dict(sample_id=sid, qid=qid, annotator=who, reason=fl.get("reason", ""),
                                          note=fl.get("note", "")))
            if not st.get("done"):
                unfinished.append(dict(annotator=who, batch=ex.get("batch"), sample_id=sid))
            for q in st.get("qs", []):
                if q.get("status") != "accepted" or not q.get("question", "").strip():
                    continue
                if q.get("confidence") == "unsure" and not a.include_unsure:
                    unsure_skipped.add(sid)
                    continue
                origin = {"llm": "llm+annotator", "dataset-unlabelled": "attackviz-unlabelled+annotator"}.get(q["origin"], "annotator")
                ann_rows.append(dict(sample_id=sid, annotator=who, origin=origin, edited=q.get("edited", False),
                                     question=q["question"].strip(), answer=str(q["answer"]).strip(),
                                     question_class=q.get("question_class"), rationale=q.get("rationale", ""),
                                     confidence=q.get("confidence", ""), qnorm=norm(q["question"]), anorm=norm(q["answer"])))
    A = pd.DataFrame(ann_rows)

    review = []
    if len(A):
        # same question from several annotators -> one row; conflicting answers -> review
        for (sid, qn), d in A.groupby(["sample_id", "qnorm"]):
            it = items[sid]
            answers = sorted(d.anorm.unique())
            first = d.iloc[0]
            rows.append(dict(sample_id=sid, chart_id=it["chart_id"], source_split=it["source_split"], chart_type=it["chart_type"],
                             misleader=it["misleader"], clean_image=it["images"]["clean"], misleading_image=it["images"]["misleading"],
                             label="unaffected", origin=first.origin, question=first.question, answer=first.answer,
                             question_class=first.question_class, misleading_answer_ref=None, primary=False,
                             annotators=";".join(sorted(d.annotator.unique())), n_annotators=d.annotator.nunique(),
                             rationale=" | ".join(sorted(set(d.rationale) - {""})), confidence=first.confidence,
                             answer_conflict=len(answers) > 1))
            if len(answers) > 1:
                review.append(dict(sample_id=sid, issue="answer conflict", question=first.question,
                                   detail=" / ".join(f"{r.annotator}: {r.answer}" for r in d.itertuples())))
        shared = A.groupby("sample_id").annotator.nunique()
        for sid in shared[shared > 1].index:
            d = A[A.sample_id == sid]
            for who, dd in d.groupby("annotator"):
                review.append(dict(sample_id=sid, issue="shared item", question=f"{who}: {len(dd)} questions",
                                   detail=" || ".join(f"{r.question} = {r.answer}" for r in dd.itertuples())))

    out = pd.DataFrame(rows)
    # ---- flags on AttackViz questions
    F = pd.DataFrame(flag_rows, columns=["sample_id", "qid", "annotator", "reason", "note"])
    fg = {k: d for k, d in F.groupby(["sample_id", "qid"])}
    aff = out.label.eq("affected")
    out["n_seen"] = [len(seen.get(s, ())) if a_ else None for s, a_ in zip(out.sample_id, aff)]
    out["n_flags"] = [fg[(s, q)].annotator.nunique() if a_ and (s, q) in fg else (0 if a_ else None)
                      for s, q, a_ in zip(out.sample_id, out.get("qid"), aff)]
    out["flag_reasons"] = [" | ".join(sorted(set(fg[(s, q)].reason))) if a_ and (s, q) in fg else ""
                           for s, q, a_ in zip(out.sample_id, out.get("qid"), aff)]
    out["flag_notes"] = [" | ".join(f"{r.annotator}: {r.note}" for r in fg[(s, q)].itertuples() if r.note)
                         if a_ and (s, q) in fg else "" for s, q, a_ in zip(out.sample_id, out.get("qid"), aff)]
    out["flagged"] = aff & (out.n_flags.fillna(0) >= a.min_flags)
    fl = out[aff & (out.n_flags.fillna(0) > 0)][["sample_id", "qid", "misleader", "primary", "question", "answer",
                                                 "misleading_answer_ref", "n_flags", "n_seen", "flagged",
                                                 "flag_reasons", "flag_notes"]]
    fl.to_csv(f"{a.out}/flagged_questions.csv", index=False, encoding="utf-8-sig")
    is_primary = out.primary.fillna(False).astype(bool)
    n_flagged = int(out.flagged.sum())
    primary_flagged = set(out[out.flagged & is_primary].sample_id)
    _pf = out[out.flagged & is_primary]
    flag_reason_of = dict(zip(_pf.sample_id, _pf.flag_reasons))
    irr_items = set(A.sample_id) if len(A) else set()
    if a.drop_flagged:
        out = out[~out.flagged].reset_index(drop=True)
    out["answer_conflict"] = [bool(x) if isinstance(x, (bool, np.bool_)) else False for x in out.get("answer_conflict", [False] * len(out))]
    if a.per_item and len(out):
        # prefer: no answer conflict, 'sure', same class as the item's affected question, more annotators
        un = out[out.label == "unaffected"].copy()
        un["_same"] = [qc == items[s_]["question_class"] for s_, qc in zip(un.sample_id, un.question_class)]
        un["_sure"] = un.confidence.eq("sure")
        un = un.sort_values(["sample_id", "answer_conflict", "_sure", "_same", "n_annotators"],
                            ascending=[True, True, False, False, False])
        keep = un.groupby("sample_id").head(a.per_item).index
        out = out[(out.label == "affected") | out.index.isin(keep)].reset_index(drop=True)

    # ---- item status: why each item is in or out
    status = []
    for s_, it in items.items():
        why = []
        if s_ in primary_flagged and a.drop_flagged:
            why.append("main question flagged")
        if s_ not in irr_items:
            why.append("no accepted irrelevant question" + (" (only 'unsure' ones)" if s_ in unsure_skipped else ""))
        status.append(dict(sample_id=s_, misleader=it["misleader"], question_class=it["question_class"],
                           main_flagged=s_ in primary_flagged, flag_reason=flag_reason_of.get(s_, ""),
                           kept=not why if a.primary_only else True, reason="; ".join(why)))
    ST = pd.DataFrame(status)
    if a.primary_only:
        out = out[(out.label == "unaffected") | out.primary.fillna(False).astype(bool)]
        out = out[out.sample_id.isin(set(ST[ST.kept].sample_id))].reset_index(drop=True)
    ST[~ST.kept][["sample_id", "misleader", "question_class", "reason", "flag_reason"]].to_csv(
        f"{a.out}/incomplete_items.csv", index=False, encoding="utf-8-sig")
    ST.to_csv(f"{a.out}/item_status.csv", index=False, encoding="utf-8-sig")
    out.to_json(f"{a.out}/poc_qa.jsonl", orient="records", lines=True, force_ascii=False)
    out.to_csv(f"{a.out}/poc_qa.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(review).to_csv(f"{a.out}/overlap_review.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(unfinished).to_csv(f"{a.out}/unfinished_items.csv", index=False)

    n_items, n_final = len(items), int(out.sample_id.nunique())
    no_irr = int((~ST.sample_id.isin(irr_items)).sum())
    main_fl = len(primary_flagged)
    both = int((ST.main_flagged & ~ST.sample_id.isin(irr_items)).sum())
    summ = dict(
        items=n_items, final_items=n_final, dropped_items=n_items - n_final if a.primary_only else 0,
        rows=len(out), by_label=out.label.value_counts().to_dict(),
        items_without_irrelevant=no_irr, items_main_question_flagged=main_fl, items_both=both,
        flagged_affected_questions=n_flagged, flagged_dropped=bool(a.drop_flagged), min_flags=a.min_flags,
        flag_reasons=F.reason.value_counts().to_dict(),
        answer_conflicts=int(out.answer_conflict.sum()), unfinished_items=len(unfinished),
        unaffected_by_origin=out[out.label == "unaffected"].origin.value_counts().to_dict(),
        drop_reasons=ST[~ST.kept].reason.value_counts().to_dict(),
        annotators=sorted(A.annotator.unique().tolist()) if len(A) else [])
    json.dump(summ, open(f"{a.out}/summary.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)

    # ---- human-readable report
    def md_table(df):
        cols = list(df.columns)
        return "\n".join(["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
                         + ["| " + " | ".join(map(str, r)) + " |" for r in df.itertuples(index=False)])
    by_m = ST.groupby("misleader").agg(annotated=("sample_id", "size"), final=("kept", "sum")).reset_index()
    by_m["dropped"] = by_m.annotated - by_m.final
    by_q = ST.groupby("question_class").agg(annotated=("sample_id", "size"), final=("kept", "sum")).reset_index()
    by_q["dropped"] = by_q.annotated - by_q.final
    fr = (fl.assign(main=fl.primary.fillna(False).astype(bool)).assign(reason=fl.flag_reasons.str.split(r" \| "))
          .explode("reason").groupby(["reason", "main"]).size().unstack(fill_value=0)
          .rename(columns={True: "main question", False: "other AttackViz question"}).reset_index()) if len(fl) else pd.DataFrame()
    settings = " ".join(f"--{k.replace('_', '-')} {v}" if not isinstance(v, bool) else (f"--{k.replace('_', '-')}" if v else "")
                        for k, v in vars(a).items() if k not in ("pack", "exports", "out")).split()
    rep = [f"# Annotation merge report",
           "", f"Settings: `{' '.join(settings)}`", f"Annotators: {', '.join(summ['annotators'])}", "",
           "## Item count", "",
           f"- Annotated items: **{n_items}**",
           f"- Items without an accepted irrelevant question: **{no_irr}**",
           f"- Items whose main AttackViz question was flagged (min {a.min_flags} flag{'s' if a.min_flags > 1 else ''}): "
           f"**{main_fl}**" + (" (dropped)" if a.drop_flagged else " (kept: run with --drop-flagged to remove)"),
           f"- Items with both problems: {both}",
           f"- **Final items: {n_final}** ({len(out)} questions)" + ("" if a.primary_only else " (no --primary-only: items not filtered)"),
           ""]
    if a.primary_only and summ["drop_reasons"]:
        rep += ["## Why items were dropped", "", md_table(pd.DataFrame(list(summ["drop_reasons"].items()), columns=["reason", "items"])), ""]
    rep += ["## Flags on AttackViz questions", "",
            f"{n_flagged} flagged questions in total (main and other AttackViz questions on the same chart).", ""]
    if len(fr):
        rep += [md_table(fr), ""]
    rep += ["## Final items per misleader", "", md_table(by_m), "",
            "## Final items per question class (of the relevant question)", "", md_table(by_q), "",
            "Files: `poc_qa.csv` (final dataset), `item_status.csv` (every item, kept or not, with reason), "
            "`incomplete_items.csv` (dropped items), `flagged_questions.csv`, `overlap_review.csv`."]
    open(f"{a.out}/merge_report.md", "w", encoding="utf-8").write("\n".join(rep) + "\n")
    print("\n".join(rep[:12]))
    print(f"Full report: {a.out}/merge_report.md")

if __name__ == "__main__":
    main()
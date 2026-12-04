"""Build the annotation pack for "unaffected" questions from a run_hf.py output.

    python annot_make_pack.py --run hf_out_labeled --out annotation_pack --batches 3 --overlap 10
    # optional: draft candidates with an LLM, then rebuild the pack with them
    python annot_llm_draft.py --pack annotation_pack --provider anthropic --model <model>
    python annot_make_pack.py --run hf_out_labeled --out annotation_pack --batches 3 --overlap 10 \
                              --drafts annotation_pack/llm_drafts.jsonl

Output (annotation_pack/):
    batch_1.html ... batch_N.html   offline annotation tool, one per annotator (send these)
    batch_N_template.csv            spreadsheet alternative to the HTML tool
    items.jsonl                     everything known about each item (used by annot_merge.py)
    llm_requests.jsonl              prompts for annot_llm_draft.py (or any LLM)
    images/                         the clean + misleading PNGs
    GUIDELINES.md                   instructions for annotators
"""
import argparse
import base64
import json
import os
import shutil

import numpy as np
import pandas as pd

from annot_common import (MISLEADER_GUIDE, QCLASSES, SYSTEM_PROMPT, data_table, guide, spec_diff,
                          user_prompt)
from run_hf import load_df, split_tables

HERE = os.path.dirname(os.path.abspath(__file__))

GUIDELINES = """# Annotation guidelines: questions the misleader should NOT affect

Each item shows the same data drawn twice: a **clean** chart and a **misleading** chart.
The misleading chart uses one misleading design technique (named on the item).

The grey box lists questions that the misleader is **known to break**: models answered them
correctly on the clean chart and wrongly on the misleading one.

**Your task:** write (or accept) questions whose correct answer is just as easy to read from the
misleading chart as from the clean chart. Aim for **{target} accepted questions per item**.

For every question:
1. **Question:** phrase it like the dataset questions (PlotQA style).
2. **Answer:** must follow exactly from the data table shown on the item. Use a number without
   units, Yes/No, or a category/series name.
3. **Class:** data_retrieval, min_max, comparison, arithmetic or compound. Try to use the same
   class as the known affected question for at least half of your questions, so affected and
   unaffected questions are comparable.
4. **Why unaffected:** one short reason ("log scale keeps the order, so the maximum is unchanged").
5. **Confidence:** mark *unsure* if you think the misleader might still interfere.

Avoid:
- anything the misleader distorts (see "What the misleader changes" on each item);
- more than one purely structural question per item (title, legend, number of bars);
- questions about series that are missing from the misleading chart;
- answers you can't verify from the data table.

LLM drafts (if present) are suggestions: **accept** only if the question and answer are right,
**edit** them if they're nearly right, **reject** otherwise. Dataset questions marked "dataset,
not labelled affected" were asked about the same chart, but the misleader did not consistently
fool the reference models on them. Treat them like drafts.

**Flag bad AttackViz questions.** Some "known affected" questions are themselves wrong. Click
**Flag for removal** on any of them that should not be in the dataset and pick a reason:
wrong gold answer, ambiguous or badly worded question, not really affected by this misleader,
can't be answered from the chart, or other. Add a short note (e.g. the correct answer).
Flagging is independent of writing unaffected questions: still complete the item.

When you finish an item, tick **Done**. Your work autosaves in this browser. Use **Export** to
download your annotations as a JSON file and send that file back. **Import** resumes from an export.
"""


def b64(path):
    return "data:image/png;base64," + base64.b64encode(open(path, "rb").read()).decode() if os.path.exists(path) and os.path.getsize(path) else ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="output folder of run_hf.py")
    ap.add_argument("--which", choices=["poc", "reserve", "all"], default="poc")
    ap.add_argument("--out", default="annotation_pack")
    ap.add_argument("--batches", type=int, default=3)
    ap.add_argument("--overlap", type=int, default=10, help="items given to every batch (for agreement)")
    ap.add_argument("--target", type=int, default=3, help="accepted questions wanted per item")
    ap.add_argument("--n-drafts", type=int, default=6)
    ap.add_argument("--drafts", default="", help="llm_drafts.jsonl from annot_llm_draft.py")
    ap.add_argument("--no-dataset-candidates", action="store_true",
                    help="don't pre-fill other dataset questions on the chart; annotators write every question")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--mock", action="store_true")
    a = ap.parse_args()

    S = json.load(open(f"{a.run}/summary.json", encoding="utf-8"))
    main_split = S["split"]
    sel = pd.read_csv(f"{a.run}/subset/selection.csv")
    if a.which != "all":
        sel = sel[sel.split == a.which]
    sel = sel.sort_values("order").reset_index(drop=True)
    os.makedirs(f"{a.out}/images", exist_ok=True)

    X = {sp: split_tables(load_df(a.mock or S.get("mock", False), sp), prefix="" if sp == main_split else f"{sp}:")
         for sp in sel.source_split.unique()}

    drafts = {}
    if a.drafts:
        for line in open(a.drafts, encoding="utf-8"):
            d = json.loads(line)
            drafts[d["custom_id"]] = d.get("questions", [])

    items = []
    for r in sel.itertuples():
        x = X[r.source_split]
        R, qm, q = x["R"], x["qm"], x["q"]
        ca, ma = R.at[r.hf_row_clean, "ann"], R.at[r.hf_row_mis, "ann"]
        known = qm[(qm.chart_id == r.chart_id) & (qm.misleader == r.misleader)]
        qtext = q.set_index("qid").question
        known_aff = [dict(qid=k.qid, question=qtext[k.qid], gold=k.gold, misleading_answer=k.misleading_answer,
                          primary=(k.qid == r.qid)) for k in known.itertuples()]
        known_aff.sort(key=lambda k: not k["primary"])
        others = q[(q.chart_id == r.chart_id) & ~q.qid.isin(known.qid)]
        if a.no_dataset_candidates:
            others = others.iloc[0:0]
        cands = [dict(origin="dataset-unlabelled", question=o.question, answer=o.gold,
                      question_class=o.question_class, rationale="")
                 for o in others.itertuples()]
        cands += [dict(origin="llm", **{k: str(d.get(k, "")) for k in ("question", "answer", "question_class", "rationale")})
                  for d in drafts.get(r.sample_id, [])]
        img = {}
        for rep in ("clean", "misleading"):
            src = f"{a.run}/subset/images/{r.sample_id}_{rep}.png"
            dst = f"{a.out}/images/{r.sample_id}_{rep}.png"
            if os.path.exists(src):
                shutil.copyfile(src, dst)
            img[rep] = f"images/{r.sample_id}_{rep}.png"
        g = guide(r.misleader)
        items.append(dict(
            sample_id=r.sample_id, qid=r.qid, chart_id=r.chart_id, source_split=r.source_split,
            chart_type=r.chart_type, misleader=r.misleader, misleader_name=g["name"], guide=g,
            title=ca.get("title", ""), show_labels=bool(ca.get("Show labels", False)),
            question=r.question, gold=str(r.gold), question_class=r.question_class,
            misleading_answer_ref=None if pd.isna(r.misleading_gold_ref) else str(r.misleading_gold_ref),
            table=data_table(ca), table_misleading=data_table(ma), spec_diff=spec_diff(ca, ma),
            known_affected=known_aff, candidates=cands, images=img))

    with open(f"{a.out}/items.jsonl", "w", encoding="utf-8") as f:
        for it in items:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")
    with open(f"{a.out}/llm_requests.jsonl", "w", encoding="utf-8") as f:
        for it in items:
            f.write(json.dumps(dict(custom_id=it["sample_id"], system=SYSTEM_PROMPT, user=user_prompt(it, a.n_drafts),
                                    images=[f"{a.out}/{it['images']['clean']}", f"{a.out}/{it['images']['misleading']}"]),
                               ensure_ascii=False) + "\n")

    # ---- batches: overlap items go to everyone; the rest dealt round-robin by misleader
    rng = np.random.default_rng(a.seed)
    ids = [it["sample_id"] for it in items]
    n_ov = min(a.overlap, len(ids)) if a.batches > 1 else 0
    by_m = {}
    for it in items:
        by_m.setdefault(it["misleader"], []).append(it["sample_id"])
    overlap = []
    while len(overlap) < n_ov:  # spread the overlap items across misleaders
        for m in sorted(by_m):
            pool = [s for s in by_m[m] if s not in overlap]
            if pool and len(overlap) < n_ov:
                overlap.append(pool[rng.integers(len(pool))])
    rest = [s for m in sorted(by_m) for s in by_m[m] if s not in overlap]
    batches = [list(overlap) for _ in range(a.batches)]
    for i, s in enumerate(rest):
        batches[i % a.batches].append(s)

    template = open(f"{HERE}/annot_tool_template.html", encoding="utf-8").read()
    by_id = {it["sample_id"]: it for it in items}
    assign = []
    for b, sids in enumerate(batches, 1):
        payload = dict(batch=f"batch_{b}", target=a.target, classes=QCLASSES, overlap=overlap,
                       guidelines=GUIDELINES.format(target=a.target),
                       items=[{**by_id[s], "img_clean": b64(f"{a.out}/{by_id[s]['images']['clean']}"),
                               "img_mis": b64(f"{a.out}/{by_id[s]['images']['misleading']}")} for s in sids])
        data = json.dumps(payload, ensure_ascii=False).replace("</", "<\\/")
        open(f"{a.out}/batch_{b}.html", "w", encoding="utf-8").write(template.replace("/*__DATA__*/null", data))
        rows = []
        for s in sids:
            it = by_id[s]
            for c in it["candidates"]:
                rows.append(dict(sample_id=s, misleader=it["misleader_name"], origin=c["origin"], question=c["question"],
                                 answer=c["answer"], question_class=c["question_class"], rationale=c["rationale"],
                                 status="", confidence=""))
            for _ in range(a.target):
                rows.append(dict(sample_id=s, misleader=it["misleader_name"], origin="annotator", question="", answer="",
                                 question_class="", rationale="", status="", confidence=""))
        pd.DataFrame(rows).to_csv(f"{a.out}/batch_{b}_template.csv", index=False, encoding="utf-8-sig")
        assign += [dict(batch=f"batch_{b}", sample_id=s, overlap=s in overlap) for s in sids]
    pd.DataFrame(assign).to_csv(f"{a.out}/batch_assignment.csv", index=False)
    open(f"{a.out}/GUIDELINES.md", "w", encoding="utf-8").write(GUIDELINES.format(target=a.target))
    print(f"{len(items)} items -> {a.batches} batches of {[len(b) for b in batches]} (overlap {len(overlap)}); "
          f"{sum(len(i['candidates']) for i in items)} candidate questions; output in {a.out}/")


if __name__ == "__main__":
    main()

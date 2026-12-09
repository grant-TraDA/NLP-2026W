"""Sanity check: does each retriever put an annotated evidence page in its top-k?

    python scripts/course_retrieval_check.py bm25 colpali nemotron

Reads outputs/retrieval_course_files_<retriever>_top5.jsonl and the evidence
spans of data/questions/questions.json. Unanswerable items are excluded (their
spans point at a false premise, not at evidence), and so are items whose
evidence lies only in a lecture that is not in data/course_files. Prints statistics only;
this is a retrieval sanity check, not a proposal metric.
"""
import json, sys
from pathlib import Path
items = json.load(open("data/questions/questions.json", encoding="utf-8"))["items"]
present = {p.name for p in Path("data/course_files").glob("*.pdf")}
# Premise spans on an unanswerable item are not evidence (SCHEMA.md), so they
# are left out: a retriever cannot be credited with finding evidence for a
# question the materials cannot answer.
gold = {it["id"]: {f"{s['doc_name']}#p{s['page']}" for s in it["spans"]}
        for it in items if it["spans"] and it["answerability"] != "unanswerable"}
available = {qid: {g for g in pages if g.split("#")[0] in present} for qid, pages in gold.items()}
available = {qid: pages for qid, pages in available.items() if pages}
print(f"{len(gold)} items have spans; {len(available)} of them cite an available lecture ({len(present)} PDFs present)")
for ret in sys.argv[1:]:
    rows = {r["query_id"]: r for r in (json.loads(l) for l in open(f"outputs/retrieval_course_files_{ret}_top5.jsonl", encoding="utf-8"))}
    for k in (1, 5):
        hits = sum(any(h["unit_id"] in available[q] for h in rows[q]["hits"][:k]) for q in available)
        print(f"{ret:8} annotated page in top-{k}: {hits}/{len(available)} = {hits/len(available):.3f}")
    top1 = [r["hits"][0]["score"] for r in rows.values() if r["hits"]]
    print(f"{ret:8} top-1 score range {min(top1):.2f}..{max(top1):.2f}")

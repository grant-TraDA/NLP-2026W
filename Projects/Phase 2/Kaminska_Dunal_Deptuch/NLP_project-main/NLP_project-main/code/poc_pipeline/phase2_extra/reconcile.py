"""B7: reconcile the dataset numbers quoted in the report from the stored selection and annotation files.

  python phase2_extra/reconcile.py      -> results/phase2_extra/reconcile.json (and printed)

Checks:
  * 100 PoC items -> kept items: main (AttackViz) question flagged, no accepted irrelevant question, overlap
  * provenance of the reserve (source split of every selected item)
  * mapping of the selection's question groups (qgroup2) to the release's question_class values
  * the items used by the smoke runs (prompt development) and whether they are in the final PoC set
  * origin of every exported question (no LLM-drafted candidates)
"""
import collections
import glob
import json
import os
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from common import REPO, write_json  # noqa: E402


def main():
    sel = pd.read_csv(os.path.join(REPO, "data/hf_out_labeled/subset/selection.csv"), dtype=str)
    poc = sel[sel.split == "poc"]
    final = pd.read_csv(os.path.join(REPO, "data/poc_qa/poc_qa.csv"), encoding="utf-8-sig", dtype=str)
    kept = set(final.sample_id)
    main_qid = dict(zip(poc.sample_id, poc.qid))

    flagged, accepted_irr, origins = set(), collections.defaultdict(int), collections.Counter()
    for f in sorted(glob.glob(os.path.join(REPO, "data/annotation_results/batch_*.json"))):
        exp = json.load(open(f))
        for sid, st in exp["items"].items():
            for qid, fl in (st.get("flags") or {}).items():
                if fl.get("flag") and qid == main_qid.get(sid):
                    flagged.add(sid)
            for q in st.get("qs", []):
                origins[(q.get("origin"), q.get("status"))] += 1
                if q.get("status") == "accepted" and q.get("question", "").strip():
                    accepted_irr[sid] += 1
    items = set(poc.sample_id)
    no_irr = {s for s in items if accepted_irr[s] == 0}
    dropped = items - kept

    smoke = sorted({i for p in glob.glob(os.path.join(REPO, "results/poc/smoke*/**/manifest.json"), recursive=True)
                    for i in (json.load(open(p)).get("items") or [])})
    out = dict(
        poc_items=len(items), kept=len(kept & items), dropped=len(dropped),
        main_flagged=len(flagged & items), no_accepted_irrelevant=len(no_irr),
        flagged_and_no_irrelevant=len(flagged & no_irr),
        dropped_explained=dropped == ((flagged | no_irr) & items),
        selected_by_split={f"{a}/{b}": int(n) for (a, b), n in sel.groupby(["split", "source_split"]).size().items()},
        train_items_selected=int((sel.source_split == "train").sum()),
        qgroup_to_question_class={g: sorted(set(d.question_class)) for g, d in sel.groupby("qgroup2")},
        smoke_items=smoke, smoke_items_in_final_poc=sorted(set(smoke) & kept),
        question_origins={f"{o}/{s}": n for (o, s), n in sorted(origins.items())},
        llm_origin_questions=sum(n for (o, _), n in origins.items() if o and "llm" in o),
    )
    write_json(os.path.join(REPO, "results/phase2_extra/reconcile.json"), out)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()

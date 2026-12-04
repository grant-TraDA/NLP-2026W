"""Requests for the Phase 2 extra runs (frozen at tag poc-prompts-v2), built locally and shipped to Kaggle.

  python phase2_extra/build_extra.py --out ../../results/phase2_extra/run

Job A (Qwen2.5-VL-32B, the M0-M3 model):
  m0_detect, m1_plain, m2_defect_aware, m3_cot  on the ORIGINAL chart (set=clean), unchanged v1 prompts   68+3x136
      M2 gets the item's target-misleader description, which is false for the original chart (B8)
  m2_text_only   M2 question + target description, no image (M2-T, B9)                                      136
  m2_wrong       M2 prompt on the misleading chart with the description of a different misleader (B10)       136
Job B (committee repeat, B11): qa on both charts again for qwen, internvl, kimi                             3x272

M2-wrong misleader per item: seeded RNG (seed 0, items in id order) over the misleaders that are (i) not the
target, (ii) not flagged on that misleading chart by the spec audit (B6), and (iii) occur on the item's original
chart type in the AttackViz test split. The mapping is written to results/phase2_extra/m2_wrong_map.csv.
"""
import argparse
import collections
import json
import os
import random
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import misleaders  # noqa: E402
from build_requests import QUESTION_FIELDS, load_questions  # noqa: E402
from common import REPO, load_config, load_prompt, prompt_hashes, sha256_file, write_json, write_jsonl  # noqa: E402
from phase2_extra.audit_original_charts import FEATURE_TO_MISLEADER, RAW_LABEL, load_specs  # noqa: E402

AUDIT = os.path.join(REPO, "results/phase2_extra/original_chart_audit.csv")
WRONG_MAP = os.path.join(REPO, "results/phase2_extra/m2_wrong_map.csv")


def _base(r):
    b = {k: r[k] for k in QUESTION_FIELDS}
    b["gold"] = b.pop("answer")
    return b


def wrong_misleaders(df, seed=0):
    """One wrong misleader per item (see module docstring)."""
    specs = load_specs()
    occurs = collections.defaultdict(set)          # original chart type -> misleaders seen on it (test split)
    clean_type = None
    for row in specs:                              # rows come in blocks: clean row, then its misleading rows
        if row["misleader"] == "none":
            clean_type = row["chart_type"]
        elif clean_type:
            occurs[clean_type].add(RAW_LABEL.get(row["misleader"], row["misleader"]))
    audit = pd.read_csv(AUDIT)
    mis_flags = audit[audit.version == "misleading"].set_index("sample_id")
    flagged = {sid: {FEATURE_TO_MISLEADER[f] for f in FEATURE_TO_MISLEADER if r[f]} for sid, r in mis_flags.iterrows()}
    rng = random.Random(seed)
    rows = []
    for sid, g in df.groupby("sample_id", sort=True):
        r = g.iloc[0]
        cands = sorted(m for m in occurs[r.chart_type] if m != r.misleader and m not in flagged[sid])
        assert cands, sid
        rows.append(dict(sample_id=sid, chart_type=r.chart_type, target_misleader=r.misleader,
                         wrong_misleader=rng.choice(cands), n_candidates=len(cands), candidates=";".join(cands)))
    return pd.DataFrame(rows)


def build(df, wrong):
    tpl = {m: load_prompt(m) for m in ["qa", "m0_detect", "m1_plain", "m2_defect_aware", "m3_cot", "m2_text_only"]}
    menu = misleaders.menu()
    wmap = wrong.set_index("sample_id").wrong_misleader.to_dict()
    qrows = list(df.sort_values(["sample_id", "label"]).itertuples(index=False))
    reqs = collections.defaultdict(list)

    def add(model, method, s, r, prompt, image, **extra):
        reqs[model].append(dict(request_id=f"{model}|{method}|{s}|{r.sample_id}|{r.label}", model=model,
                                method=method, set=s, **_base(r._asdict()), image=image, prompt=prompt, **extra))

    for sid, g in df.groupby("sample_id", sort=True):           # M0 on the original chart, once per item
        r = g.iloc[0]
        reqs["qwen"].append(dict(request_id=f"qwen|m0_detect|clean|{sid}", model="qwen", method="m0_detect",
                                 set="clean", sample_id=sid, misleader=r.misleader, chart_type=r.chart_type,
                                 image=r.clean_image, prompt=tpl["m0_detect"].format(misleader_menu=menu)))
    for method in ["m1_plain", "m2_defect_aware", "m3_cot"]:      # M1-M3 on the original chart, frozen v1 prompts
        for r in qrows:
            p = tpl[method].format(question=r.question, misleader_menu=menu, defect=misleaders.description(r.misleader))
            add("qwen", method, "clean", r, p, r.clean_image)
    for r in qrows:                                              # M2-T: no image
        add("qwen", "m2_text_only", "misleading", r,
            tpl["m2_text_only"].format(question=r.question, defect=misleaders.description(r.misleader)), None)
    for r in qrows:                                              # M2-wrong: misleading chart, other misleader
        w = wmap[r.sample_id]
        add("qwen", "m2_wrong", "misleading", r,
            tpl["m2_defect_aware"].format(question=r.question, defect=misleaders.description(w)),
            r.misleading_image, wrong_misleader=w)
    for model in ["qwen", "internvl", "kimi"]:                   # committee repeat (run 2)
        for r in qrows:
            for s in ["clean", "misleading"]:
                add(model, "qa", s, r, tpl["qa"].format(question=r.question),
                    r.clean_image if s == "clean" else r.misleading_image)
    return dict(reqs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, help="run directory; writes requests/<model>.jsonl")
    a = ap.parse_args()
    cfg = load_config()
    df, path = load_questions(cfg)
    wrong = wrong_misleaders(df, cfg["seed"])
    wrong.to_csv(WRONG_MAP, index=False)
    reqs = build(df, wrong)
    for model, rows in reqs.items():
        write_jsonl(os.path.join(a.out, "requests", f"{model}.jsonl"), rows)
    calls = {m: collections.Counter(r["method"] + "/" + r["set"] for r in rows) for m, rows in reqs.items()}
    write_json(os.path.join(a.out, "requests", "summary.json"), dict(
        qa_csv=cfg["data"]["qa_csv"], qa_csv_sha256=sha256_file(path), n_items=int(df.sample_id.nunique()),
        n_questions=len(df), prompt_sha256=prompt_hashes(), m2_wrong_map_sha256=sha256_file(WRONG_MAP),
        calls={m: dict(c) for m, c in calls.items()}, total={m: len(r) for m, r in reqs.items()}))
    print(json.dumps({m: dict(c) for m, c in calls.items()}, indent=1))


if __name__ == "__main__":
    main()

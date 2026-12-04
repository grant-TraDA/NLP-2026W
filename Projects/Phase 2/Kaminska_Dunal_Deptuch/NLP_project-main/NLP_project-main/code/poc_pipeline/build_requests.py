"""poc_qa.csv -> one request per model call.

Request rows carry everything needed to score them later (label, misleader,
question class, gold), so outputs are self-describing.

Calls (68 items / 136 questions):
  qwen  m0_detect        misleading chart, once per item (question-blind)  68
  qwen  m1/m2/m3         misleading chart, every question                  3 x 136
  qwen, internvl, kimi qa  clean + misleading chart, every question         3 x 272
  judge                  built later from the qa outputs (build_judge_requests)
"""
import argparse
import os
import random

import pandas as pd

import misleaders
from common import load_config, load_prompt, repo_path, sha256_file, write_jsonl, write_json

QUESTION_FIELDS = ["sample_id", "qid", "label", "misleader", "question_class", "chart_type",
                   "question", "answer", "misleading_answer_ref", "origin"]


def load_questions(cfg, root=None):
    path = repo_path(cfg["data"]["qa_csv"], root)
    df = pd.read_csv(path, encoding="utf-8-sig", dtype=str, keep_default_na=False)
    assert len(df) == df[["sample_id", "label"]].drop_duplicates().shape[0], "sample_id+label must be unique"
    return df, path


def select_items(df, n_items=None, seed=0):
    items = sorted(df.sample_id.unique())
    if n_items:
        items = sorted(random.Random(seed).sample(items, n_items))
    return df[df.sample_id.isin(items)].copy()


def _base(row):
    b = {k: row[k] for k in QUESTION_FIELDS}
    b["gold"] = b.pop("answer")
    return b


def build(df, cfg):
    tpl = {m: load_prompt(m) for m in ["qa", "m0_detect", "m1_plain", "m2_defect_aware", "m3_cot"]}
    menu = misleaders.menu()
    reqs = {}
    for model, methods in cfg["stages"].items():
        for method in methods:
            if method == "judge":
                continue
            rows = []
            if method == "m0_detect":
                # question-independent: one call per misleading chart
                for sid, g in df.groupby("sample_id", sort=True):
                    r = g.iloc[0]
                    rows.append(dict(request_id=f"{model}|m0_detect|misleading|{sid}", model=model,
                                     method=method, set="misleading", sample_id=sid, misleader=r.misleader,
                                     chart_type=r.chart_type, image=r.misleading_image,
                                     prompt=tpl[method].format(misleader_menu=menu)))
            else:
                sets = ["clean", "misleading"] if method == "qa" else ["misleading"]
                for _, r in df.sort_values(["sample_id", "label"]).iterrows():
                    for s in sets:
                        p = tpl[method].format(question=r.question, misleader_menu=menu,
                                               defect=misleaders.description(r.misleader))
                        rows.append(dict(request_id=f"{model}|{method}|{s}|{r.sample_id}|{r.label}",
                                         model=model, method=method, set=s, **_base(r),
                                         image=r.clean_image if s == "clean" else r.misleading_image,
                                         prompt=p))
            reqs.setdefault(model, []).extend(rows)
    return reqs


def build_judge_requests(qa_outputs):
    """One judge call per QA answer (any model, any chart)."""
    tpl = load_prompt("judge")
    rows = []
    for o in qa_outputs:
        rows.append(dict(request_id=f"judge|{o['request_id']}", model="judge", method="judge",
                         target_request_id=o["request_id"], target_model=o["model"], set=o["set"],
                         sample_id=o["sample_id"], label=o["label"], image=None,
                         prompt=tpl.format(question=o["question"], gold=o["gold"], answer=o["output"].strip())))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, help="run directory; writes requests/<model>.jsonl")
    ap.add_argument("--n-items", type=int, default=None, help="random subset of items (smoke test)")
    ap.add_argument("--config", default=None)
    ap.add_argument("--root", default=None, help="repo root holding data/ (default: this repo)")
    a = ap.parse_args()
    cfg = load_config(a.config)
    df, path = load_questions(cfg, a.root)
    df = select_items(df, a.n_items, cfg["seed"])
    reqs = build(df, cfg)
    for model, rows in reqs.items():
        write_jsonl(os.path.join(a.out, "requests", f"{model}.jsonl"), rows)
    write_json(os.path.join(a.out, "requests", "summary.json"), dict(
        qa_csv=cfg["data"]["qa_csv"], qa_csv_sha256=sha256_file(path), n_items=int(df.sample_id.nunique()),
        n_questions=len(df), items=sorted(df.sample_id.unique()),
        calls={m: len(r) for m, r in reqs.items()}))
    print({m: len(r) for m, r in reqs.items()}, "items:", df.sample_id.nunique())


if __name__ == "__main__":
    main()

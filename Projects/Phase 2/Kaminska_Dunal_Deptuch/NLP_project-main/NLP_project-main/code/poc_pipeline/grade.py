"""Parse raw outputs, grade QA answers, derive relevance predictions for M0-M4.

  python grade.py --run-dir RUN

Writes RUN/graded/
  predictions.csv  one row per (method, question): gt, pred in {relevant, irrelevant, undetermined, parse_error}
  qa.csv           one row per QA answer: deterministic grade, judge grade, final grade
  outcomes.csv     one row per (model, question): clean/misleading correctness -> CC / CI / IC / II
  human_validation_sample.csv  stratified answers for a human grader (judge validation, C8)
"""
import argparse
import os
import re

import numpy as np
import pandas as pd

import misleaders
from common import load_config, read_jsonl

COMMITTEE = ["qwen", "internvl", "kimi"]
GT = {"affected": "relevant", "unaffected": "irrelevant"}

# ---------------------------------------------------------------- parsers
_YN = re.compile(r"\b(yes|no)\b", re.I)


def parse_yes_no(text):
    """First-word Yes/No, else an explicit 'answer: yes/no', else the only Yes/No word in the text."""
    t = (text or "").strip()
    m = re.match(r"^[\W_]*(yes|no)\b", t, re.I)
    if m:
        return m.group(1).lower()
    m = re.findall(r"answer\W{0,3}\s*(yes|no)\b", t, re.I)
    if m:
        return m[-1].lower()
    found = {w.lower() for w in _YN.findall(t)}
    return found.pop() if len(found) == 1 else None


def parse_defects(text):
    """Misleader identifiers mentioned in text; [] for an explicit 'none'; None if nothing parseable."""
    t = (text or "").lower()
    ids = [m for m in misleaders.IDS if m in t]
    if ids:
        return ids
    return [] if re.search(r"\bnone\b", t) else None


def parse_m3(text):
    t = text or ""
    ans = re.findall(r"ANSWER\s*:\s*\**\s*(yes|no)\b", t, re.I)
    yn = ans[-1].lower() if ans else None
    if yn is None:
        last = [ln for ln in t.strip().splitlines() if ln.strip()]
        yn = parse_yes_no(last[-1]) if last else None
    dm = re.findall(r"DEFECTS\s*:\s*(.*)", t, re.I)
    defects = parse_defects(dm[-1]) if dm else parse_defects(t)
    return yn, defects


def parse_judge(text):
    t = (text or "").strip().upper()
    if "INCORRECT" in t:
        return False
    if "CORRECT" in t:
        return True
    return None


# ---------------------------------------------------------------- deterministic grader
_SCALE = {"thousand": 1e3, "k": 1e3, "million": 1e6, "m": 1e6, "mn": 1e6, "billion": 1e9, "b": 1e9, "bn": 1e9,
          "trillion": 1e12, "t": 1e12}
_NUM = re.compile(r"(-?\d+(?:\.\d+)?(?:e[+-]?\d+)?)\s*(thousand|million|billion|trillion|mn|bn|k|m|b|t)?\b", re.I)


def to_number(s):
    """First number in s (commas, %, $ and scale words handled); None if no number."""
    if s is None:
        return None
    t = str(s).strip().lower().replace(",", "").replace("$", "").replace("%", "")
    m = _NUM.search(t)
    if not m:
        return None
    try:
        v = float(m.group(1))
    except ValueError:
        return None
    return v * _SCALE.get((m.group(2) or "").lower(), 1.0)


def _norm_text(s):
    t = str(s).lower().strip()
    t = re.sub(r"[^\w\s.-]", " ", t)
    t = re.sub(r"\b(the|a|an)\b", " ", t)
    t = t.strip(" .")
    words = [w[:-3] + "y" if len(w) > 4 and w.endswith("ies") else w[:-1] if len(w) > 3 and w.endswith("s") else w
             for w in t.split()]
    return " ".join(words)


def numbers_match(gold, pred, rel=0.05):
    if gold is None or pred is None:
        return False
    if gold == 0:
        return abs(pred) < 1e-6
    return abs(pred - gold) <= rel * abs(gold)


_COUNT_Q = re.compile(r"\bhow many\b|\bnumber of\b", re.I)


def answer_kind(gold, question=None):
    """Answer type for the Section 2.3 rubric: yesno | year | count | continuous | text."""
    g = str(gold).strip()
    if g.lower() in ("yes", "no"):
        return "yesno"
    gn = to_number(g) if re.fullmatch(r"-?[\d.,e+]+%?", g.replace(" ", ""), re.I) else None
    if gn is None:
        return "text"
    q = question or ""
    if re.fullmatch(r"(1[89]|20)\d\d", g.replace(",", "")) and re.search(r"\byears?\b", q, re.I):
        return "year"
    if _COUNT_Q.search(q) and float(gn).is_integer():
        return "count"
    return "continuous"


def det_grade(gold, answer, question=None):
    """Deterministic grader, rubric of report Section 2.3: yes/no, years, counts and categorical (text) answers
    must match exactly (text after normalisation); continuous values within 5 % relative tolerance. Without a
    question, years and counts cannot be recognised and every number is treated as continuous."""
    kind = answer_kind(gold, question)
    g = str(gold).strip()
    if kind == "yesno":
        return parse_yes_no(answer) == g.lower()
    if kind == "text":
        return _norm_text(g) == _norm_text(answer) and _norm_text(g) != ""
    gn, an = to_number(g), to_number(answer)
    if kind in ("year", "count"):
        return an is not None and abs(an - gn) < 1e-9
    return numbers_match(gn, an)


# ---------------------------------------------------------------- main
def relevance_predictions(qwen_rows, questions):
    rows = []
    m0 = {r["sample_id"]: r for r in qwen_rows if r["method"] == "m0_detect"}
    for _, q in questions.iterrows():
        base = dict(sample_id=q.sample_id, label=q.label, truth=GT[q.label], misleader=q.misleader,
                    question_class=q.question_class, chart_type=q.chart_type)
        r = m0.get(q.sample_id)
        if r is not None:
            d = parse_defects(r["output"])
            pred = "parse_error" if d is None else ("relevant" if d else "irrelevant")
            rows.append(dict(base, method="M0", pred=pred, defects=";".join(d or []),
                             named_true_misleader=None if d is None else q.misleader in d))
    for r in qwen_rows:
        if r["method"] not in ("m1_plain", "m2_defect_aware", "m3_cot"):
            continue
        q = questions.loc[(r["sample_id"], r["label"])]
        base = dict(sample_id=r["sample_id"], label=r["label"], truth=GT[r["label"]], misleader=q.misleader,
                    question_class=q.question_class, chart_type=q.chart_type)
        defects = None
        if r["method"] == "m3_cot":
            yn, defects = parse_m3(r["output"])
        else:
            yn = parse_yes_no(r["output"])
        pred = {"yes": "relevant", "no": "irrelevant"}.get(yn, "parse_error")
        rows.append(dict(base, method={"m1_plain": "M1", "m2_defect_aware": "M2", "m3_cot": "M3"}[r["method"]],
                         pred=pred, defects=None if defects is None else ";".join(defects),
                         named_true_misleader=None if defects is None else q.misleader in defects))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--judge", default="judge", help="raw/<judge>.jsonl to use (default judge)")
    ap.add_argument("--n-human", type=int, default=200)
    ap.add_argument("--grader", choices=["judge", "deterministic"], default="deterministic",
                    help="which grade decides correctness (both are always stored). Phase 2 revision: deterministic "
                         "(Section 2.3 rubric) is primary, the LLM judge is the sensitivity check. The original "
                         "PoC run (results/poc/full) was graded with --grader judge.")
    ap.add_argument("--record-timing", action="store_true",
                    help="also write metrics/cpu_timing_grade.json (wall-clock grading time; kept out of other outputs)")
    a = ap.parse_args()
    import time as _time
    _t0 = _time.perf_counter()
    if a.record_timing:
        import atexit
        import json as _json

        def _dump():
            md = os.path.join(a.run_dir, "metrics")
            os.makedirs(md, exist_ok=True)
            with open(os.path.join(md, "cpu_timing_grade.json"), "w") as fh:
                _json.dump({"grading_seconds": round(_time.perf_counter() - _t0, 2)}, fh, indent=2)
        atexit.register(_dump)
    cfg = load_config()
    run = a.run_dir
    out = os.path.join(run, "graded")
    os.makedirs(out, exist_ok=True)

    qrows = [r for m in COMMITTEE for r in read_jsonl(os.path.join(run, "raw", f"{m}.jsonl")) if r["method"] == "qa"]
    qwen = read_jsonl(os.path.join(run, "raw", "qwen.jsonl"))
    # question table from the request files (covers exactly the items of this run)
    reqs = [r for r in read_jsonl(os.path.join(run, "requests", "qwen.jsonl")) if r["method"] == "m1_plain"]
    questions = pd.DataFrame(reqs)[["sample_id", "label", "qid", "misleader", "question_class", "chart_type",
                                     "question", "gold", "misleading_answer_ref", "origin"]]
    questions = questions.set_index(["sample_id", "label"], drop=False)

    # --- QA grading
    judge = {r["target_request_id"]: r for r in read_jsonl(os.path.join(run, "raw", f"{a.judge}.jsonl"))}
    qa = []
    for r in qrows:
        j = judge.get(r["request_id"])
        jv = parse_judge(j["output"]) if j else None
        dv = det_grade(r["gold"], r["output"], r["question"])
        use_judge = a.grader == "judge" and jv is not None
        ref = r.get("misleading_answer_ref") or ""
        targeted = (r["set"] == "misleading" and not (jv if use_judge else dv) and ref != "" and
                    (numbers_match(to_number(ref), to_number(r["output"])) if to_number(ref) is not None
                     else _norm_text(ref) == _norm_text(r["output"])))
        qa.append(dict(request_id=r["request_id"], model=r["model"], set=r["set"], sample_id=r["sample_id"],
                       label=r["label"], misleader=r["misleader"], question_class=r["question_class"],
                       question=r["question"], gold=r["gold"], answer=r["output"].strip(),
                       misleading_answer_ref=ref, answer_kind=answer_kind(r["gold"], r["question"]),
                       det_correct=dv, judge_correct=jv,
                       judge_raw=(j or {}).get("output"),
                       correct=jv if use_judge else dv, graded_by="judge" if use_judge else "deterministic",
                       targeted_deception=bool(targeted), finish_reason=r.get("finish_reason")))
    qa = pd.DataFrame(qa)
    qa.to_csv(os.path.join(out, "qa.csv"), index=False)

    # --- CC / CI / IC / II per model and question
    oc = []
    for (model, sid, lab), g in qa.groupby(["model", "sample_id", "label"]):
        c = g.set_index("set")["correct"]
        if {"clean", "misleading"} <= set(c.index):
            oc.append(dict(model=model, sample_id=sid, label=lab, clean_correct=bool(c["clean"]),
                           mis_correct=bool(c["misleading"]),
                           outcome=("C" if c["clean"] else "I") + ("C" if c["misleading"] else "I")))
    oc = pd.DataFrame(oc)
    oc.to_csv(os.path.join(out, "outcomes.csv"), index=False)

    # --- relevance predictions M0-M3 (Qwen) and M4 (committee vote)
    preds = relevance_predictions(qwen, questions)
    for (sid, lab), g in oc.groupby(["sample_id", "label"]):
        n_ci, n_cc = (g.outcome == "CI").sum(), (g.outcome == "CC").sum()
        pred = "relevant" if n_ci >= 2 else "irrelevant" if n_cc >= 2 else "undetermined"
        q = questions.loc[(sid, lab)]
        preds.append(dict(method="M4", sample_id=sid, label=lab, truth=GT[lab], misleader=q.misleader,
                          question_class=q.question_class, chart_type=q.chart_type, pred=pred,
                          votes=";".join(f"{m}:{o}" for m, o in zip(g.model, g.outcome)), n_models=len(g)))
    preds = pd.DataFrame(preds)
    preds.to_csv(os.path.join(out, "predictions.csv"), index=False)

    # --- stratified sample for human validation of the judge (blank 'human_correct' column)
    rng = np.random.default_rng(cfg["seed"])
    n = min(a.n_human, len(qa))
    strata = qa.groupby(["model", "set", "correct"], group_keys=False)
    sample = strata.apply(lambda g: g.sample(n=max(1, round(n * len(g) / len(qa))), random_state=rng.integers(1e9)))
    sample = sample.sample(frac=1, random_state=cfg["seed"]).head(n)
    sample = sample[["request_id", "question", "gold", "answer"]].assign(human_correct="")
    sample.to_csv(os.path.join(out, "human_validation_sample.csv"), index=False)

    print(f"qa answers {len(qa)}, judge-graded {(qa.graded_by == 'judge').sum()}, "
          f"judge/deterministic agreement {(qa.judge_correct == qa.det_correct).mean():.3f}")
    print(preds.groupby(["method", "pred"]).size().unstack(fill_value=0))


if __name__ == "__main__":
    main()

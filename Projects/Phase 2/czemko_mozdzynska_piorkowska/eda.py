import argparse
import hashlib
import json
import re
import os
import random
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from datasets import load_dataset
from transformers import AutoTokenizer, logging as hf_logging

hf_logging.set_verbosity_error()

GENERATOR_MODEL = "Qwen/Qwen2.5-7B-Instruct"
EMBEDDER_MODEL = "BAAI/bge-small-en-v1.5"
MAX_OUTPUT_TOKENS = 256
CHUNK_SIZES = [256, 512, 1024]
OVERLAP_RATIO = 0.10
RANDOM_SEED = 42

STOPWORDS = {
    "the", "a", "an", "and", "or", "but", "if", "then", "else", "when",
    "at", "by", "for", "with", "about", "against", "between", "into",
    "through", "during", "before", "after", "above", "below", "to", "from",
    "up", "down", "in", "out", "on", "off", "over", "under", "again",
    "further", "once", "here", "there", "where", "why", "how", "all", "any",
    "both", "each", "few", "more", "most", "other", "some", "such", "no",
    "nor", "not", "only", "own", "same", "so", "than", "too", "very", "can",
    "will", "just", "should", "now", "what", "which", "who", "whom", "this",
    "that", "these", "those", "am", "is", "are", "was", "were", "be", "been",
    "being", "have", "has", "had", "having", "do", "does", "did", "doing",
    "of", "as", "it", "its", "they", "them", "their", "we", "our", "paper",
}


def norm_text(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "")).strip().lower()


def text_hash(text: str) -> str:
    return hashlib.sha256(norm_text(text).encode("utf-8")).hexdigest()


def content_words(text: str) -> set[str]:
    tokens = re.findall(r"[a-z0-9]+", (text or "").lower())
    return {t for t in tokens if len(t) > 1 and t not in STOPWORDS}


def estimate_chunk_count(token_lengths: list[int], chunk_size: int, overlap_ratio: float = 0.10) -> int:
    step = int(chunk_size * (1.0 - overlap_ratio))
    total = 0
    for n_tok in token_lengths:
        if n_tok <= 0:
            continue
        if n_tok <= chunk_size:
            total += 1
        else:
            total += int(np.ceil((n_tok - chunk_size) / step)) + 1
    return total

def classify_qasper_answer(ans: dict) -> tuple[str, str]:
    if ans.get("unanswerable", False):
        return "unanswerable", ""
    if ans.get("extractive_spans"):
        return "extractive", " ".join(ans["extractive_spans"]).strip()
    if ans.get("yes_no") is not None:
        return "yes/no", "Yes" if ans["yes_no"] else "No"
    return "abstractive", (ans.get("free_form_answer") or "").strip()


def hf_qasper_split_to_dict(hf_split) -> dict:
    converted = {}
    for row in hf_split:
        full_text = [
            {"section_name": sec, "paragraphs": paras}
            for sec, paras in zip(row["full_text"]["section_name"], row["full_text"]["paragraphs"])
        ]
        qas = []
        for q_id, q_text, ans_group in zip(
            row["qas"]["question_id"], row["qas"]["question"], row["qas"]["answers"]
        ):
            qas.append({
                "question_id": q_id,
                "question": q_text,
                "answers": [{"answer": a} for a in ans_group["answer"]],
            })
        converted[row["id"]] = {
            "title": row["title"],
            "abstract": row["abstract"],
            "full_text": full_text,
            "qas": qas,
        }
    return converted


def load_qasper_splits(dev_json_path: Path) -> dict[str, dict]:
    ds = load_dataset("allenai/qasper")
    splits = {
        "train": hf_qasper_split_to_dict(ds["train"]),
        "test": hf_qasper_split_to_dict(ds["test"]),
    }
    if dev_json_path.exists():
        with open(dev_json_path, "r", encoding="utf-8") as f:
            splits["validation"] = json.load(f)
    else:
        splits["validation"] = hf_qasper_split_to_dict(ds["validation"])
    return splits


def run_qasper_eda(splits: dict[str, dict], qwen_tok, bge_tok) -> dict:
    dev_data = splits["validation"]
    paper_rows, para_rows, qa_rows = [], [], []

    for paper_id, paper in dev_data.items():
        title = (paper.get("title") or "").strip()
        abstract = (paper.get("abstract") or "").strip()

        raw_paras = []
        if abstract:
            raw_paras.append(("Abstract", abstract))
        for sec in paper.get("full_text", []):
            sec_name = sec.get("section_name") or "Untitled"
            for p in sec.get("paragraphs", []):
                raw_paras.append((sec_name, (p or "").strip()))

        full_doc_text = f"Title: {title}\n\n" + "\n\n".join(p for _, p in raw_paras)
        qwen_doc_len = len(qwen_tok(full_doc_text, add_special_tokens=False)["input_ids"])
        bge_doc_len = len(bge_tok(full_doc_text, add_special_tokens=False)["input_ids"])

        paper_rows.append({
            "paper_id": paper_id,
            "title": title,
            "norm_title": norm_text(title),
            "n_paragraphs": len(raw_paras),
            "word_len": len(full_doc_text.split()),
            "qwen_tokens": qwen_doc_len,
            "bge_tokens": bge_doc_len,
        })

        p_texts = [p for _, p in raw_paras]
        qwen_p_lens = [len(x) for x in qwen_tok(p_texts, add_special_tokens=False)["input_ids"]] if p_texts else []
        bge_p_lens = [len(x) for x in bge_tok(p_texts, add_special_tokens=False)["input_ids"]] if p_texts else []

        for idx, ((sec_name, p_txt), ql, bl) in enumerate(zip(raw_paras, qwen_p_lens, bge_p_lens)):
            para_rows.append({
                "paper_id": paper_id,
                "para_idx": idx,
                "section": sec_name,
                "norm_text": norm_text(p_txt),
                "hash": text_hash(p_txt),
                "char_len": len(p_txt),
                "word_len": len(p_txt.split()),
                "qwen_tokens": ql,
                "bge_tokens": bl,
                "has_float": "FLOAT SELECTED" in p_txt,
            })

        for qa in paper.get("qas", []):
            q_text = (qa.get("question") or "").strip()
            primary_ans = qa["answers"][0]["answer"]
            label, ans_text = classify_qasper_answer(primary_ans)
            ev_list = [e for e in primary_ans.get("evidence", []) if norm_text(e)]

            q_qwen_len = len(qwen_tok(q_text, add_special_tokens=False)["input_ids"])
            a_qwen_len = len(qwen_tok(ans_text, add_special_tokens=False)["input_ids"]) if ans_text else 0

            q_w = content_words(q_text)
            ev_w = set()
            for e in ev_list:
                ev_w |= content_words(e)
            lex_overlap = (len(q_w & ev_w) / len(q_w)) if (q_w and ev_list) else np.nan

            qa_rows.append({
                "paper_id": paper_id,
                "question_id": qa["question_id"],
                "question": q_text,
                "norm_question": norm_text(q_text),
                "label": label,
                "n_evidence_paras": len(ev_list),
                "q_word_len": len(q_text.split()),
                "q_qwen_tokens": q_qwen_len,
                "ans_word_len": len(ans_text.split()) if ans_text else 0,
                "ans_qwen_tokens": a_qwen_len,
                "exceeds_256_tokens": a_qwen_len > MAX_OUTPUT_TOKENS,
                "lexical_overlap": lex_overlap,
            })

    papers_df = pd.DataFrame(paper_rows)
    paras_df = pd.DataFrame(para_rows)
    qas_df = pd.DataFrame(qa_rows)

    label_df = (
        qas_df.groupby("label")
        .agg(
            count=("question_id", "count"),
            procent=("question_id", lambda s: round(len(s) / len(qas_df) * 100, 1)),
            words_median=("ans_word_len", "median")
        )
        .reset_index()
    )

    length_df = pd.DataFrame([
        {
            "unit": f"Full Papers {len(papers_df)}",
            "words_median": round(papers_df["word_len"].median(), 1),
            "words_percentyl_95": round(np.percentile(papers_df["word_len"], 95), 1)
        },
        {
            "unit": f"Paragraphs {len(paras_df)}",
            "words_median": round(paras_df["word_len"].median(), 1),
            "words_percentyl_95": round(np.percentile(paras_df["word_len"], 95), 1)
        },
        {
            "unit": f"Questions {len(qas_df)}",
            "words_median": round(qas_df["q_word_len"].median(), 1),
            "words_percentyl_95": round(np.percentile(qas_df["q_word_len"], 95), 1)
        },
    ])

    non_empty_p = paras_df[paras_df["char_len"] > 0]
    subst_p = paras_df[paras_df["char_len"] >= 50]
    dups_df = pd.DataFrame([
        ("Papers: duplicate paper_id", len(papers_df), int(papers_df["paper_id"].duplicated().sum())),
        ("Papers: duplicate normalized title", len(papers_df), int(papers_df["norm_title"].duplicated().sum())),
        ("Questions: duplicate question_id", len(qas_df), int(qas_df["question_id"].duplicated().sum())),
        ("Questions: duplicate normalized text", len(qas_df), int(qas_df["norm_question"].duplicated().sum())),
        ("Paragraphs: empty strings", len(paras_df), int((paras_df["char_len"] == 0).sum())),
        ("Paragraphs: duplicate within same paper", len(non_empty_p), int(non_empty_p.duplicated(subset=["paper_id", "hash"]).sum())),
        ("Paragraphs: repeated across papers", len(subst_p), int(subst_p.drop_duplicates(subset=["paper_id", "hash"]).duplicated(subset=["hash"]).sum())),
    ], columns=["check", "total_items", "duplicate_count"])
    dups_df["duplicate_pct"] = (dups_df["duplicate_count"] / dups_df["total_items"].replace(0, np.nan) * 100).round(2)

    artifacts = {}
    for s_name, s_data in splits.items():
        p_ids = set(s_data.keys())
        titles = {norm_text(p.get("title", "")) for p in s_data.values() if norm_text(p.get("title", ""))}
        q_ids, norm_qs, p_hashes = set(), set(), set()
        for p in s_data.values():
            for qa in p.get("qas", []):
                q_ids.add(qa["question_id"])
                if norm_text(qa.get("question", "")):
                    norm_qs.add(norm_text(qa["question"]))
            for sec in p.get("full_text", []):
                for para in sec.get("paragraphs", []):
                    np_txt = norm_text(para)
                    if len(np_txt) >= 50:
                        p_hashes.add(text_hash(np_txt))
        artifacts[s_name] = {
            "paper_ids": p_ids,
            "titles": titles,
            "q_ids": q_ids,
            "norm_qs": norm_qs,
            "p_hashes": p_hashes,
        }

    leak_rows = []
    for s1, s2 in [("train", "validation"), ("validation", "test"), ("train", "test")]:
        for key, desc in [
            ("paper_ids", "Paper IDs"),
            ("titles", "Normalized Paper Titles"),
            ("q_ids", "Question IDs"),
            ("norm_qs", "Normalized Question Text"),
            ("p_hashes", "Paragraph Hashes"),
        ]:
            ov = len(artifacts[s1][key] & artifacts[s2][key])
            denom = max(1, min(len(artifacts[s1][key]), len(artifacts[s2][key])))
            leak_rows.append({
                "split_pair": f"{s1} vs {s2}",
                "artifact": desc,
                f"{s1}_unique": len(artifacts[s1][key]),
                f"{s2}_unique": len(artifacts[s2][key]),
                "overlap_count": ov,
                "leakage_pct": round(ov / denom * 100, 3),
            })
    leakage_df = pd.DataFrame(leak_rows)

    return {
        "papers_df": papers_df,
        "paras_df": paras_df,
        "qas_df": qas_df,
        "label_df": label_df,
        "length_df": length_df,
        "dups_df": dups_df,
        "leakage_df": leakage_df,
    }

def iter_hotpot_context(ctx_field) -> list[tuple[str, str]]:
    pairs = []
    if isinstance(ctx_field, dict):
        for title, sents in zip(ctx_field["title"], ctx_field["sentences"]):
            pairs.append((title.strip(), " ".join(s.strip() for s in sents).strip()))
    else:
        for title, sents in ctx_field:
            pairs.append((title.strip(), " ".join(s.strip() for s in sents).strip()))
    return pairs


def load_hotpotqa_splits():
    try:
        ds = load_dataset("hotpotqa/hotpot_qa", "distractor")
    except Exception:
        ds = load_dataset("hotpot_qa", "distractor")
    return ds["train"], ds["validation"]


def run_hotpotqa_eda(hp_train, hp_val, qwen_tok, bge_tok) -> dict:
    val_df = hp_val.to_pandas()

    sample_parts = []
    for r_type, n_req in [("bridge", 120), ("comparison", 30)]:
        sub = val_df[val_df["type"] == r_type]
        sample_parts.append(sub.sample(n=n_req, random_state=RANDOM_SEED))
    hp_sample = pd.concat(sample_parts, ignore_index=True)

    qa_rows, raw_para_rows = [], []
    for _, row in hp_sample.iterrows():
        q_id = row["id"]
        q_txt = row["question"].strip()
        a_txt = row["answer"].strip()
        r_type = row["type"]
        diff_level = row.get("level", "unknown")

        ctx_pairs = iter_hotpot_context(row["context"])
        title_to_full_para = {}
        for idx, (title, body) in enumerate(ctx_pairs):
            full_p = f"{title}: {body}"
            title_to_full_para[title] = full_p
            raw_para_rows.append({
                "question_id": q_id,
                "slot_idx": idx,
                "title": title,
                "norm_title": norm_text(title),
                "full_para": full_p,
                "hash": text_hash(full_p),
                "char_len": len(full_p),
                "word_len": len(full_p.split()),
            })

        supp_titles = (
            set(row["supporting_facts"]["title"])
            if isinstance(row["supporting_facts"], dict)
            else {sf[0] for sf in row["supporting_facts"]}
        )

        q_w = content_words(q_txt)
        ev_w = set()
        for st in supp_titles:
            if st in title_to_full_para:
                ev_w |= content_words(title_to_full_para[st])
        lex_overlap = (len(q_w & ev_w) / len(q_w)) if q_w else np.nan

        qa_rows.append({
            "question_id": q_id,
            "question": q_txt,
            "norm_question": norm_text(q_txt),
            "answer": a_txt,
            "norm_answer": norm_text(a_txt),
            "type": r_type,
            "level": diff_level,
            "n_context_paras": len(ctx_pairs),
            "n_supporting_paras": len(supp_titles),
            "q_word_len": len(q_txt.split()),
            "ans_word_len": len(a_txt.split()),
            "lexical_overlap": lex_overlap,
        })

    qas_df = pd.DataFrame(qa_rows)
    raw_paras_df = pd.DataFrame(raw_para_rows)

    qas_df["q_qwen_tokens"] = [
        len(x) for x in qwen_tok(qas_df["question"].tolist(), add_special_tokens=False)["input_ids"]
    ]
    qas_df["ans_qwen_tokens"] = [
        len(x) for x in qwen_tok(qas_df["answer"].tolist(), add_special_tokens=False)["input_ids"]
    ]
    qas_df["exceeds_256_tokens"] = qas_df["ans_qwen_tokens"] > MAX_OUTPUT_TOKENS
    pooled_paras_df = raw_paras_df.drop_duplicates(subset=["hash"]).copy().reset_index(drop=True)
    pooled_paras_df["bge_tokens"] = [
        len(x) for x in bge_tok(pooled_paras_df["full_para"].tolist(), add_special_tokens=False)["input_ids"]
    ]
    pooled_paras_df["qwen_tokens"] = [
        len(x) for x in qwen_tok(pooled_paras_df["full_para"].tolist(), add_special_tokens=False)["input_ids"]
    ]

    label_df = (
        qas_df.groupby(["type", "level"])
        .agg(
            count=("question_id", "count"),
            procent=("question_id", lambda s: round(len(s) / len(qas_df) * 100, 1)),
            words_median=("ans_word_len", "median")
        )
        .reset_index()
    )

    length_df = pd.DataFrame([
        {
            "unit": f"Unique Pooled Wikipedia Paragraphs {len(pooled_paras_df)}",
            "words_median": round(pooled_paras_df["word_len"].median(), 1),
            "words_percentyl_95": round(np.percentile(pooled_paras_df["word_len"], 95), 1)
        },
        {
            "unit": f"Questions {len(qas_df)}",
            "words_median": round(qas_df["q_word_len"].median(), 1),
            "words_percentyl_95": round(np.percentile(qas_df["q_word_len"], 95), 1)
        },
        {
            "unit": f"Gold Answers {len(qas_df)}",
            "words_median": round(qas_df["ans_word_len"].median(), 1),
            "words_percentyl_95": round(np.percentile(qas_df["ans_word_len"], 95), 1)
        },
    ])

    dups_df = pd.DataFrame([
        ("Questions: duplicate _id", len(qas_df), int(qas_df["question_id"].duplicated().sum())),
        ("Questions: duplicate normalized text", len(qas_df), int(qas_df["norm_question"].duplicated().sum())),
        ("Context slots: duplicate paragraph within same question", len(raw_paras_df),int(raw_paras_df.duplicated(subset=["question_id", "hash"]).sum())),
        ("Context slots: duplicate paragraph across sampled questions", len(raw_paras_df), int(raw_paras_df["hash"].duplicated().sum())),
        ("Context slots: same Wikipedia title with differing text", len(pooled_paras_df), int(pooled_paras_df["norm_title"].duplicated().sum())),
    ], columns=["check", "total_items", "duplicate_count"])
    dups_df["duplicate_pct"] = (dups_df["duplicate_count"] / dups_df["total_items"].replace(0, np.nan) * 100).round(2)

    train_ids = set(hp_train["id"])
    train_norm_qs = {norm_text(q) for q in hp_train["question"]}
    train_norm_ans = {norm_text(a) for a in hp_train["answer"]}
    train_para_hashes = set()
    for ctx in hp_train["context"]:
        for title, body in iter_hotpot_context(ctx):
            fp = f"{title}: {body}"
            if len(norm_text(fp)) >= 50:
                train_para_hashes.add(text_hash(fp))

    sample_ids = set(qas_df["question_id"])
    sample_norm_qs = set(qas_df["norm_question"])
    sample_norm_ans = set(qas_df["norm_answer"])
    sample_para_hashes = set(pooled_paras_df.loc[pooled_paras_df["char_len"] >= 50, "hash"])

    full_val_ids = set(val_df["id"])
    full_val_norm_qs = {norm_text(q) for q in val_df["question"]}

    leak_rows = [
        ("train vs val_sample_150", "Question IDs", len(train_ids), len(sample_ids), len(train_ids & sample_ids)),
        (
            "train vs val_sample_150",
            "Normalized Question Text",
            len(train_norm_qs),
            len(sample_norm_qs),
            len(train_norm_qs & sample_norm_qs),
        ),
        (
            "train vs val_sample_150",
            "Normalized Answer Strings",
            len(train_norm_ans),
            len(sample_norm_ans),
            len(train_norm_ans & sample_norm_ans),
        ),
        (
            "train vs val_sample_150",
            "Wikipedia Paragraph Hashes",
            len(train_para_hashes),
            len(sample_para_hashes),
            len(train_para_hashes & sample_para_hashes),
        ),
        ("train vs full_val_7405", "Question IDs", len(train_ids), len(full_val_ids), len(train_ids & full_val_ids)),
        (
            "train vs full_val_7405",
            "Normalized Question Text",
            len(train_norm_qs),
            len(full_val_norm_qs),
            len(train_norm_qs & full_val_norm_qs),
        ),
    ]
    leakage_df = pd.DataFrame(
        leak_rows, columns=["split_pair", "artifact", "split1_unique", "split2_unique", "overlap_count"]
    )
    leakage_df["leakage_pct"] = (
        leakage_df["overlap_count"] / leakage_df[["split1_unique", "split2_unique"]].min(axis=1).clip(lower=1) * 100
    ).round(3)

    return {
        "qas_df": qas_df,
        "pooled_paras_df": pooled_paras_df,
        "raw_paras_df": raw_paras_df,
        "label_df": label_df,
        "length_df": length_df,
        "dups_df": dups_df,
        "leakage_df": leakage_df,
    }

def _dist_string(series, names=None) -> str:
    shares = series.value_counts(normalize=True) * 100
    return " / ".join(f"{v:.1f}% {(names or {}).get(k, k)}" for k, v in shares.items())


def _leak_string(leakage_df: pd.DataFrame, pair: str, artifact: str) -> str:
    row = leakage_df[(leakage_df["split_pair"] == pair) & (leakage_df["artifact"] == artifact)].iloc[0]
    return f"{int(row['overlap_count'])} ({row['leakage_pct']:.3f}%)"


def build_cross_dataset_comparison(q_res: dict, hp_res: dict) -> pd.DataFrame:
    q_papers = q_res["papers_df"]
    q_paras = q_res["paras_df"]
    q_qas = q_res["qas_df"]
    q_ans_only = q_qas[q_qas["label"] != "unanswerable"]

    hp_qas = hp_res["qas_df"]
    hp_paras = hp_res["pooled_paras_df"]

    q_chunks_512 = estimate_chunk_count(q_papers["bge_tokens"].tolist(), 512, OVERLAP_RATIO)
    hp_chunks_512 = estimate_chunk_count(hp_paras["bge_tokens"].tolist(), 512, OVERLAP_RATIO)

    rows = [
        {
            "metric": "Domain & Source",
            "QASPER": "NLP scientific papers",
            "HotpotQA": "Wikipedia encyclopedic articles",
        },
        {
            "metric": "License",
            "QASPER": "CC BY 4.0",
            "HotpotQA": "CC BY-SA 4.0",
        },
        {
            "metric": "Evaluated Questions",
            "QASPER": f"{len(q_qas)} ({len(q_ans_only)} answerable + {len(q_qas) - len(q_ans_only)} unanswerable)",
            "HotpotQA": f"{len(hp_qas)} (stratified, seed=42)",
        },
        {
            "metric": "Pooled Corpus Size",
            "QASPER": f"{len(q_papers)} full papers ({len(q_paras)} paragraphs)",
            "HotpotQA": f"{len(hp_paras)} unique paragraphs (from {len(hp_res['raw_paras_df'])} raw)",
        },
        {
            "metric": "Estimated Chunks at size=512 (10% overlap)",
            "QASPER": str(q_chunks_512),
            "HotpotQA": str(hp_chunks_512),
        },
        {
            "metric": "Class / Reasoning Distribution",
            "QASPER": _dist_string(q_qas["label"], {"extractive": "extr", "abstractive": "abstr", "yes/no": "y/n", "unanswerable": "unans"}),
            "HotpotQA": _dist_string(hp_qas["type"]) + " (0% unans)",
        },
        {
            "metric": "Source Unit Length (BGE tokens: median / p95)",
            "QASPER": f"{q_papers['bge_tokens'].median():.0f} / {np.percentile(q_papers['bge_tokens'], 95):.0f} (paper)",
            "HotpotQA": f"{hp_paras['bge_tokens'].median():.0f} / {np.percentile(hp_paras['bge_tokens'], 95):.0f} (para)",
        },
        {
            "metric": "Question Length (Qwen2.5 tokens: median / p95)",
            "QASPER": f"{q_qas['q_qwen_tokens'].median():.0f} / {np.percentile(q_qas['q_qwen_tokens'], 95):.0f}",
            "HotpotQA": f"{hp_qas['q_qwen_tokens'].median():.0f} / {np.percentile(hp_qas['q_qwen_tokens'], 95):.0f}",
        },
        {
            "metric": "Gold Answer Length (Qwen2.5 tokens: median / p95)",
            "QASPER": f"{q_ans_only['ans_qwen_tokens'].median():.0f} / {np.percentile(q_ans_only['ans_qwen_tokens'], 95):.0f}",
            "HotpotQA": f"{hp_qas['ans_qwen_tokens'].median():.0f} / {np.percentile(hp_qas['ans_qwen_tokens'], 95):.0f}",
        },
        {
            "metric": "Answers Exceeding 256-Token Cap (%)",
            "QASPER": f"{q_ans_only['exceeds_256_tokens'].mean() * 100:.2f}%",
            "HotpotQA": f"{hp_qas['exceeds_256_tokens'].mean() * 100:.2f}%",
        },
        {
            "metric": "Mean Gold Evidence Paragraphs per Question",
            "QASPER": f"{q_ans_only['n_evidence_paras'].mean():.2f}",
            "HotpotQA": f"{hp_qas['n_supporting_paras'].mean():.2f}",
        },
        {
            "metric": "Mean Query-Evidence Lexical Overlap (BM25 proxy)",
            "QASPER": f"{q_ans_only['lexical_overlap'].mean():.3f}",
            "HotpotQA": f"{hp_qas['lexical_overlap'].mean():.3f}",
        },
        {
            "metric": "Train vs Eval Question Text Leakage",
            "QASPER": _leak_string(q_res["leakage_df"], "train vs validation", "Normalized Question Text"),
            "HotpotQA": _leak_string(hp_res["leakage_df"], "train vs val_sample_150", "Normalized Question Text"),
        },
    ]
    return pd.DataFrame(rows)


def generate_eda_plots(q_res: dict, hp_res: dict, out_dir: Path):
    plt.style.use("seaborn-v0_8-whitegrid")
    fig, axes = plt.subplots(2, 2, figsize=(13, 9), dpi=200)
    q_qas = q_res["qas_df"]
    q_papers = q_res["papers_df"]
    q_paras = q_res["paras_df"]

    ax = axes[0, 0]
    order = ["extractive", "abstractive", "yes/no", "unanswerable"]
    counts = [int((q_qas["label"] == l).sum()) for l in order]
    bars = ax.bar(order, counts, color=["#2b5c8f", "#d95f02", "#1b9e77", "#7570b3"], width=0.56)
    for b, c in zip(bars, counts):
        ax.text(b.get_x() + b.get_width() / 2, c + 12, f"{c}\n({c/len(q_qas)*100:.1f}%)", ha="center", fontsize=9)
    ax.set_ylim(0, max(counts) + 95)
    ax.set_title(f"A. QASPER Answer Class Distribution (n = {len(q_qas):,})", fontweight="bold")
    ax.set_ylabel("Questions")

    ax = axes[0, 1]
    ax.hist(q_papers["bge_tokens"].clip(upper=15000), bins=35, color="#3b6e8c", edgecolor="white")
    ax.axvline(
        q_papers["bge_tokens"].median(),
        color="#c0392b",
        linestyle="--",
        label=f"Median={q_papers['bge_tokens'].median():.0f}",
    )
    ax.set_title(f"B. QASPER Paper Lengths (BGE Tokens, n = {len(q_papers)})", fontweight="bold")
    ax.set_xlabel("Tokens per Paper (clipped at 15,000)")
    ax.set_ylabel("Papers")
    ax.legend()

    ax = axes[1, 0]
    valid_p = q_paras.loc[q_paras["char_len"] > 0, "bge_tokens"].clip(upper=1200)
    ax.hist(valid_p, bins=40, color="#4c9f70", edgecolor="white")
    for cs, col in zip(CHUNK_SIZES, ["#d95f02", "#7570b3", "#e7298a"]):
        ax.axvline(cs, color=col, linestyle="--", label=f"Chunk={cs}")
    ax.set_title("C. QASPER Paragraph Lengths vs. Chunk Grid", fontweight="bold")
    ax.set_xlabel("BGE Tokens per Paragraph")
    ax.set_ylabel("Paragraphs")
    ax.legend()

    ax = axes[1, 1]
    ans_classes = ["extractive", "abstractive", "yes/no"]
    box_vals = [q_qas.loc[q_qas["label"] == c, "ans_qwen_tokens"].clip(upper=350) for c in ans_classes]
    bp = ax.boxplot(box_vals, tick_labels=ans_classes, patch_artist=True, showfliers=False)
    for p, col in zip(bp["boxes"], ["#2b5c8f", "#d95f02", "#1b9e77"]):
        p.set_facecolor(col)
        p.set_alpha(0.8)
    ax.axhline(MAX_OUTPUT_TOKENS, color="#c0392b", linestyle="--", label="Max Output = 256")
    ax.set_title("D. QASPER Answer Lengths (Qwen2.5 Tokens)", fontweight="bold")
    ax.set_ylabel("Tokens")
    ax.legend()

    plt.tight_layout()
    fig.savefig(out_dir / "eda_qasper_w4.png", bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), dpi=200)
    hp_qas = hp_res["qas_df"]
    hp_paras = hp_res["pooled_paras_df"]

    ax = axes[0]
    t_order = ["bridge", "comparison"]
    t_counts = [int((hp_qas["type"] == t).sum()) for t in t_order]
    bars = ax.bar(t_order, t_counts, color=["#e69f00", "#56b4e9"], width=0.45)
    for b, c in zip(bars, t_counts):
        ax.text(b.get_x() + b.get_width() / 2, c + 2, f"{c} ({c/len(hp_qas)*100:.1f}%)", ha="center", fontsize=9.5)
    ax.set_ylim(0, max(t_counts) + 22)
    ax.set_title(f"A. Reasoning Types (n = {len(hp_qas)}, seed = {RANDOM_SEED})", fontweight="bold")
    ax.set_ylabel("Questions")

    ax = axes[1]
    ax.hist(hp_paras["bge_tokens"].clip(upper=600), bins=35, color="#e69f00", edgecolor="white")
    for cs, col in zip([256, 512], ["#d95f02", "#7570b3"]):
        ax.axvline(cs, color=col, linestyle="--", label=f"Chunk={cs}")
    ax.set_title(f"B. Pooled Paragraph Lengths (n = {len(hp_paras)})", fontweight="bold")
    ax.set_xlabel("BGE Tokens per Wikipedia Paragraph")
    ax.set_ylabel("Paragraphs")
    ax.legend()

    ax = axes[2]
    hp_box_vals = [hp_qas["q_qwen_tokens"], hp_qas["ans_qwen_tokens"]]
    bp = ax.boxplot(hp_box_vals, tick_labels=["Questions", "Gold Answers"], patch_artist=True, showfliers=False)
    for p, col in zip(bp["boxes"], ["#56b4e9", "#e69f00"]):
        p.set_facecolor(col)
        p.set_alpha(0.85)
    ax.set_title("C. Question vs. Answer Lengths (Qwen2.5)", fontweight="bold")
    ax.set_ylabel("Tokens")

    plt.tight_layout()
    fig.savefig(out_dir / "eda_hotpotqa_w4.png", bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8), dpi=200)
    q_ans_only = q_qas[q_qas["label"] != "unanswerable"]

    ax = axes[0]
    ax.hist(q_ans_only["lexical_overlap"].dropna(), bins=20, alpha=0.68, label="QASPER (answerable)", color="#2b5c8f")
    ax.hist(hp_qas["lexical_overlap"].dropna(), bins=20, alpha=0.68, label=f"HotpotQA (n = {len(hp_qas)})", color="#e69f00")
    ax.set_title("A. Query-to-Evidence Content-Word Overlap", fontweight="bold")
    ax.set_xlabel("Fraction of Query Content Words in Gold Evidence")
    ax.set_ylabel("Questions")
    ax.legend()

    ax = axes[1]
    metrics = ["Question\n(median tok)", "Answer\n(median tok)", "Lexical Overlap\n(mean %)"]
    q_vals = [
        q_qas["q_qwen_tokens"].median(),
        q_ans_only["ans_qwen_tokens"].median(),
        q_ans_only["lexical_overlap"].mean() * 100,
    ]
    hp_vals = [
        hp_qas["q_qwen_tokens"].median(),
        hp_qas["ans_qwen_tokens"].median(),
        hp_qas["lexical_overlap"].mean() * 100,
    ]
    x = np.arange(len(metrics))
    bars_q = ax.bar(x - 0.18, q_vals, 0.36, label="QASPER", color="#2b5c8f")
    bars_hp = ax.bar(x + 0.18, hp_vals, 0.36, label="HotpotQA", color="#e69f00")
    for b in bars_q:
        h = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, h + 1.2, f"{h:.1f}", ha="center", fontsize=8.5)
    for b in bars_hp:
        h = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, h + 1.2, f"{h:.1f}", ha="center", fontsize=8.5)
    ax.set_ylim(0, max(max(q_vals), max(hp_vals)) + 12)
    ax.set_xticks(x)
    ax.set_xticklabels(metrics)
    ax.set_title("B. QASPER vs. HotpotQA Structural Contrast", fontweight="bold")
    ax.set_ylabel("Tokens / Percentage")
    ax.legend()

    plt.tight_layout()
    fig.savefig(out_dir / "eda_comparison_w4.png", bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Full EDA for QASPER and HotpotQA")
    parser.add_argument("--qasper_dev_json", type=Path, default=Path("qasper-dev-v0.1.json"))
    parser.add_argument("--output_dir", type=Path, default=Path("eda_outputs"))
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    qwen_tok = AutoTokenizer.from_pretrained(GENERATOR_MODEL)
    bge_tok = AutoTokenizer.from_pretrained(EMBEDDER_MODEL)
    q_splits = load_qasper_splits(args.qasper_dev_json)
    q_res = run_qasper_eda(q_splits, qwen_tok, bge_tok)
    hp_train, hp_val = load_hotpotqa_splits()
    hp_res = run_hotpotqa_eda(hp_train, hp_val, qwen_tok, bge_tok)
    comp_df = build_cross_dataset_comparison(q_res, hp_res)
    generate_eda_plots(q_res, hp_res, args.output_dir)

    q_res["label_df"].to_csv(args.output_dir / "qasper_01_label_distribution.csv", index=False)
    q_res["length_df"].to_csv(args.output_dir / "qasper_02_length_distribution.csv", index=False)
    q_res["dups_df"].to_csv(args.output_dir / "qasper_03_duplicates_audit.csv", index=False)
    q_res["leakage_df"].to_csv(args.output_dir / "qasper_04_split_leakage.csv", index=False)

    hp_res["label_df"].to_csv(args.output_dir / "hotpotqa_01_label_distribution.csv", index=False)
    hp_res["length_df"].to_csv(args.output_dir / "hotpotqa_02_length_distribution.csv", index=False)
    hp_res["dups_df"].to_csv(args.output_dir / "hotpotqa_03_duplicates_audit.csv", index=False)
    hp_res["leakage_df"].to_csv(args.output_dir / "hotpotqa_04_split_leakage.csv", index=False)

    comp_df.to_csv(args.output_dir / "05_comparison_qasper_vs_hotpotqa.csv", index=False)
    with open(args.output_dir / "hotpotqa_dev150_seed42_ids.json", "w", encoding="utf-8") as f:
        json.dump(hp_res["qas_df"]["question_id"].tolist(), f, indent=2)

    for title, df in [
        ("QASPER: 1. LABEL DISTRIBUTION", q_res["label_df"]),
        ("QASPER: 2. LENGTH DISTRIBUTION", q_res["length_df"]),
        ("QASPER: 3. DUPLICATES AUDIT", q_res["dups_df"]),
        ("QASPER: 4. SPLIT LEAKAGE CHECK", q_res["leakage_df"]),
        ("HOTPOTQA: 1. LABEL & DIFFICULTY DISTRIBUTION", hp_res["label_df"]),
        ("HOTPOTQA: 2. LENGTH DISTRIBUTION", hp_res["length_df"]),
        ("HOTPOTQA: 3. DUPLICATES AUDIT", hp_res["dups_df"]),
        ("HOTPOTQA: 4. SPLIT LEAKAGE CHECK", hp_res["leakage_df"]),
        ("CROSS-DATASET COMPARISON: QASPER VS. HOTPOTQA", comp_df),
    ]:
        print(f"\n=== {title} ===")
        print(df.to_string(index=False))

    print(
        f"\n[DONE] Saved CSVs, 'eda_qasper_w4.png', 'eda_hotpotqa_w4.png', "
        f"and 'eda_comparison_w4.png' to: {args.output_dir.resolve()}"
    )


if __name__ == "__main__":
    main()
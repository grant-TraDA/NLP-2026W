import json
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from .config import CORPUS_PATH, RESULTS_PATH


def _normalize_text(text: str) -> str:
    return " ".join(text.lower().split())


def corpus_eda(dataset_name: str):
    base = Path(CORPUS_PATH) / dataset_name
    chunks = json.loads((base / "chunks.json").read_text(encoding="utf-8"))
    gt = json.loads((base / "ground_truth.json").read_text(encoding="utf-8"))
    docs = json.loads((base / "docs.json").read_text(encoding="utf-8"))

    clean_chunk_texts = [
        chunk["text"].removeprefix(f"Title: {chunk['title']}\n") for chunk in chunks
    ]
    chunk_lens = [len(t) for t in clean_chunk_texts]
    doc_lens = [len(doc["text"]) for doc in docs]
    q_word_lens = [len(entry["question"].split()) for entry in gt.values()]

    norm_questions = [_normalize_text(entry["question"]) for entry in gt.values()]
    dup_questions = len(norm_questions) - len(set(norm_questions))

    doc_titles = [doc.get("title", "") for doc in docs]
    dup_titles = len(doc_titles) - len(set(doc_titles))
    dup_chunk_texts = len(clean_chunk_texts) - len(set(clean_chunk_texts))

    gold_counts_per_q = []
    doc_to_q_freq = Counter()
    for entry in gt.values():
        golds = entry.get("supporting_titles")
        gold_counts_per_q.append(len(golds))
        for g in set(golds):
            doc_to_q_freq[g] += 1

    shared_gold_docs = sum(1 for count in doc_to_q_freq.values() if count >= 2)
    mean_gold_docs = float(np.mean(gold_counts_per_q)) if gold_counts_per_q else 0.0

    type_key = "type" if any("type" in e for e in gt.values()) else "answer_type"
    type_counts = Counter(
        e.get(type_key) for e in gt.values() if e.get(type_key) is not None
    )
    total_typed = sum(type_counts.values())
    type_shares = (
        {k: round(v / total_typed, 4) for k, v in type_counts.items()}
        if total_typed > 0
        else {}
    )

    stats = {
        "questions": len(gt),
        "documents": len(docs),
        "chunks": len(chunks),
        "chunk_chars_mean": round(float(np.mean(chunk_lens)), 2),
        "chunk_chars_p95": round(float(np.percentile(chunk_lens, 95)), 2),
        "doc_chars_p50": round(float(np.percentile(doc_lens, 50)), 2),
        "doc_chars_p95": round(float(np.percentile(doc_lens, 95)), 2),
        "question_words_mean": round(float(np.mean(q_word_lens)), 2),
        "question_words_p95": round(float(np.percentile(q_word_lens, 95)), 2),
        "gold_docs_per_q_mean": round(mean_gold_docs, 4),
        "type_shares": type_shares,
        "duplicate_questions": dup_questions,
        "shared_gold_docs_ge2": shared_gold_docs,
        "duplicate_doc_titles": dup_titles,
        "duplicate_chunk_texts": dup_chunk_texts,
    }

    out = Path(RESULTS_PATH)
    out = out / dataset_name
    out.mkdir(parents=True, exist_ok=True)
    (out / "corpus_stats.json").write_text(
        json.dumps(
            stats,
            ensure_ascii=False,
            indent=3,
        )
    )
    return {
        "stats": stats,
        "q_word_lens": q_word_lens,
        "doc_lens": doc_lens,
        "chunk_lens": chunk_lens,
        "type_shares": type_shares,
    }


def plot_length_distributions(results: dict, out_path: str | Path) -> None:
    datasets = [
        ("HOTPOTQA", "HotpotQA"),
        ("QASPER", "QASPER"),
        ("NQ", "Natural Questions"),
    ]
    colors = {"HOTPOTQA": "#4C72B0", "QASPER": "#DD8452", "NQ": "#55A868"}

    fig, axes = plt.subplots(3, 3, figsize=(11, 7.5), constrained_layout=True)

    col_titles = [
        "Question length (words)",
        "Document length (chars, log scale)",
        "Chunk length (chars)",
    ]

    for row_idx, (key, label) in enumerate(datasets):
        data = results[key]
        color = colors[key]

        ax = axes[row_idx, 0]
        ax.hist(
            data["q_word_lens"],
            bins=25,
            color=color,
            alpha=0.85,
            edgecolor="white",
            linewidth=0.5,
        )
        ax.axvline(
            np.mean(data["q_word_lens"]),
            color="black",
            linestyle="--",
            linewidth=1,
            label="Mean",
        )
        ax.set_ylabel(label)

        ax = axes[row_idx, 1]
        doc_lens = np.array(data["doc_lens"])
        doc_lens = doc_lens[doc_lens > 0]
        bins = np.logspace(np.log10(doc_lens.min()), np.log10(doc_lens.max()), 30)
        ax.hist(
            doc_lens,
            bins=bins,
            color=color,
            alpha=0.85,
            edgecolor="white",
            linewidth=0.5,
        )
        ax.set_xscale("log")
        ax.axvline(
            np.median(doc_lens), color="black", linestyle="--", linewidth=1, label="P50"
        )

        ax = axes[row_idx, 2]
        ax.hist(
            data["chunk_lens"],
            bins=25,
            color=color,
            alpha=0.85,
            edgecolor="white",
            linewidth=0.5,
        )
        ax.axvline(
            np.mean(data["chunk_lens"]),
            color="black",
            linestyle="--",
            linewidth=1,
            label="Mean",
        )

        for col_idx in range(3):
            a = axes[row_idx, col_idx]
            a.spines["top"].set_visible(False)
            a.spines["right"].set_visible(False)
            if row_idx == 0:
                a.set_title(col_titles[col_idx], fontsize=10)
                a.legend(frameon=False, fontsize=8, loc="upper right")

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_label_distributions(results: dict, out_path: str | Path) -> None:
    fig, axes = plt.subplots(
        1, 2, figsize=(7.2, 3.0), sharey=True, constrained_layout=True
    )

    hp_order = ["bridge", "comparison"]
    hp_shares = results["HOTPOTQA"]["type_shares"]
    hp_vals = [hp_shares.get(k, 0.0) * 100 for k in hp_order]

    bars0 = axes[0].bar(hp_order, hp_vals, color="#4C72B0", width=0.55)
    axes[0].set_title("HotpotQA (question type)", fontsize=10)
    axes[0].set_ylabel("Share of questions (%)")

    qa_order = ["extractive", "abstractive", "yes_no", "unanswerable"]
    qa_labels = ["extractive", "abstractive", "yes/no", "unanswerable"]
    qa_shares = results["QASPER"]["type_shares"]
    qa_vals = [qa_shares.get(k, 0.0) * 100 for k in qa_order]

    bars1 = axes[1].bar(qa_labels, qa_vals, color="#DD8452", width=0.6)
    axes[1].set_title("QASPER (answer type)", fontsize=10)
    axes[1].tick_params(axis="x", labelsize=8.5)

    for ax, bars in zip(axes, (bars0, bars1)):
        ax.set_ylim(0, 100)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        for bar in bars:
            h = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                h + 2,
                f"{h:.1f}%",
                ha="center",
                va="bottom",
                fontsize=8.5,
            )

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


results = {name: corpus_eda(name) for name in ("HOTPOTQA", "QASPER", "NQ")}
plot_length_distributions(results, "report/phase2/sections/figures/eda_length_distributions.pdf")
plot_label_distributions(results, "report/phase2/sections/figures/eda_label_distributions.pdf")


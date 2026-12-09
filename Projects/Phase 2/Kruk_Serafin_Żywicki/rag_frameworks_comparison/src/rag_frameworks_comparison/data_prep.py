import json
import logging
from collections import Counter, defaultdict
from pathlib import Path

from datasets import load_dataset
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from rag_frameworks_comparison.config import (
    CORPUS_PATH,
    DATASETS,
    SEED,
    BeirDataset,
    DataConfig,
)

logger = logging.getLogger(__name__)


def _get_qasper_answer_type(answers: list[dict]) -> str:
    types = []
    for ans in answers:
        if ans.get("unanswerable"):
            types.append("unanswerable")
        elif ans.get("extractive_spans"):
            types.append("extractive")
        elif ans.get("yes_no") is not None:
            types.append("yes_no")
        elif ans.get("free_form_answer"):
            types.append("abstractive")
    return Counter(types).most_common(1)[0][0] if types else "unknown"

def _build_nq(dataset: BeirDataset):
    corpus = load_dataset(dataset.path, "corpus")["corpus"]
    queries = load_dataset(dataset.path, "queries")["queries"]
    qrels = load_dataset(dataset.qrels_path)[dataset.qrels_split]

    queries_sample = queries.shuffle(seed=SEED).select(range(DataConfig.QUESTIONS_N))
    queries_dict = {row["_id"]: row["text"] for row in queries_sample}

    relevant_docs = defaultdict(set)
    for row in qrels:
        if row["query-id"] in queries_dict and row["score"] > 0:
            relevant_docs[row["query-id"]].add(row["corpus-id"])

    needed = {cid for docs in relevant_docs.values() for cid in docs}
    corpus_dict = {
        row["_id"]: row
        for row in corpus.filter(lambda x: x["_id"] in needed, num_proc=4)
    }

    seen = {
        cid: Document(
            page_content=d["text"],
            metadata={"source": dataset.path, "title": d["title"], "doc_id": cid},
        )
        for cid, d in corpus_dict.items()
    }
    ground_truth = {
        qid: {
            "question": queries_dict[qid],
            "type": "nq",
            "supporting_ids": sorted(ids),
            "supporting_titles": sorted({corpus_dict[c]["title"] for c in ids}),
        }
        for qid, ids in relevant_docs.items()
    }
    return seen, ground_truth


def build_corpus(
    corpus_dir: str | None, dataset_name: str
) -> tuple[list[Document], dict]:

    logger.info(
        f"Building corpus and saving questions + answers for dataset {dataset_name}"
    )
    dataset = DATASETS[dataset_name]
    if dataset_name == "NQ":
        seen, ground_truth = _build_nq(dataset)

    else:
        ds = load_dataset(
            path=dataset.path,
            name=dataset.name,
            split=dataset.split,
            revision=dataset.revision,
        )
        # TODO add stratified sampling for HOTPOTQA
        ds_sample = ds.shuffle(seed=SEED).select(range(DataConfig.QUESTIONS_N))

        ground_truth = {}
        source = dataset.path
        seen = {}
        if source == "hotpotqa/hotpot_qa":
            for item in ds_sample:
                q_id = item["id"]
                context = item["context"]
                ground_truth[q_id] = {
                    "question": item["question"],
                    "type": item["type"],
                    "supporting_titles": sorted(set(item["supporting_facts"]["title"])),
                }
                for title, sentences in zip(context["title"], context["sentences"]):
                    if title not in seen:
                        seen[title] = Document(
                            page_content=" ".join(sentences),
                            metadata={"source": source, "title": title},
                        )
        elif source == "allenai/qasper":
            for item in ds_sample:
                title = item["title"]
                if title in seen:
                    continue

                sections = []
                if abstract := item.get("abstract"):
                    sections.append(abstract)
                for sec_name, paragraphs in zip(
                    item["full_text"]["section_name"], item["full_text"]["paragraphs"]
                ):
                    body = "\n".join(p for p in paragraphs if p)
                    if body:
                        sections.append(f"{sec_name}\n{body}" if sec_name else body)
                seen[title] = Document(
                    page_content=" ".join(sections),
                    metadata={"source": source, "title": title},
                )

                for q_id, q, ans_block in zip(
                    item["qas"]["question_id"],
                    item["qas"]["question"],
                    item["qas"]["answers"],
                ):
                    ground_truth[q_id] = {
                        "question": q,
                        "type": _get_qasper_answer_type(ans_block["answer"]),
                        "supporting_titles": [title],
                    }
                if len(ground_truth) >= DataConfig.QUESTIONS_N:
                    break

    docs = list(seen.values())

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=DataConfig.CHUNK_SIZE,
        chunk_overlap=DataConfig.CHUNK_OVERLAP,
    )
    chunks = splitter.split_documents(docs)

    for i, c in enumerate(chunks):
        c.page_content = f"Title: {c.metadata['title']}\n{c.page_content}"
        c.metadata["chunk_id"] = i

    if corpus_dir:
        out = Path(corpus_dir)
        out = out / dataset_name
        out.mkdir(parents=True, exist_ok=True)
        (out / "chunks.json").write_text(
            json.dumps(
                [{"text": c.page_content, **c.metadata} for c in chunks],
                ensure_ascii=False,
                indent=3,
            )
        )
        (out / "ground_truth.json").write_text(
            json.dumps(ground_truth, ensure_ascii=False, indent=3)
        )
        (out / "docs.json").write_text(
            json.dumps(
                [{"text": d.page_content, "title": d.metadata["title"]} for d in docs],
                ensure_ascii=False,
                indent=2,
            )
        )
    logger.info(f"Unique paragraphs: {len(docs)}")
    logger.info(f"Chunks: {len(chunks)}")
    return chunks, ground_truth


if __name__ == "__main__":
    for name in DATASETS:
        build_corpus(CORPUS_PATH, name)

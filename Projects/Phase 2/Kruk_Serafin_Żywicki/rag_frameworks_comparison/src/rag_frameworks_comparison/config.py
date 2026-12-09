from __future__ import annotations

from dataclasses import dataclass

SEED = 42
CORPUS_PATH = "corpus"
EMBEDDING_MODEL = "alphaedge-ai/Qwen3-Embedding-eng-16384"
EMBEDDINGS_PATH = "embeddings"
RESULTS_PATH = "results"
FRAMEWORKS = ["llama_index", "langchain", "flashrag"]
BASELINES = ["numpy", "bm25"]


@dataclass
class HFDataset:
    path: str
    split: str
    name: str | None = None
    revision: str | None = None


@dataclass
class BeirDataset:
    path: str
    qrels_path: str
    qrels_split: str


DatasetConfig = HFDataset | BeirDataset

DATASETS: dict[str | DatasetConfig] = {
    "HOTPOTQA": HFDataset( 
        path="hotpotqa/hotpot_qa",
        split="train",
        name="distractor",
    ),
    "QASPER": HFDataset(
        path="allenai/qasper", split="train", revision="refs/convert/parquet"
    ),
    "NQ": BeirDataset(path="BeIR/nq", qrels_path="BeIR/nq-qrels", qrels_split="test"),
}


@dataclass
class DataConfig:
    QUESTIONS_N = 500
    CHUNK_SIZE = 300
    CHUNK_OVERLAP = 50
    CHUNK_WORDS = 100


@dataclass
class RetrieverConfig:
    K = 3
    N_CHUNKS = 9

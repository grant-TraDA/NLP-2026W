"""Detail-level BM25 and semantic retrieval over the same passage collection."""
import math
import re
from collections import Counter

QUERIES = {
    "L-a": "dedicated Limitations section heading numbered Limitation",
    "L-b": "our evaluation scope is restricted; we only tested certain languages or domains; our method fails in some settings",
    "D-a": "reused benchmark dataset corpus originally published source release citation",
    "D-b": "pretrained foundation language model checkpoint downloaded named model source repository release citation",
    "E-a": "training development validation test data split held out cross validation training fine tuning inference procedure",
    "E-b": "hyperparameter grid search sweep tuning ranges optimization trials or explicitly no hyperparameters were tuned",
    "E-c": "final configuration learning rate batch size epoch temperature decoding top-p beam maximum tokens",
    "H-a": "full instructions provided to human annotators participants raters; task prompt questionnaire label or rate each item",
}
K1 = 1.5
B = 0.75
RRF_K = 60
ENCODER = "sentence-transformers/all-MiniLM-L6-v2"
REVISION = "855bcf54d21334332f75db10bdd48970ff0ef547"
MAX_TOKENS = 256
BATCH_SIZE = 24


def tokens(text):
    return re.findall(r"[a-z0-9]+", text.lower())


class BM25:
    def __init__(self, documents):
        self.counts = [Counter(tokens(document)) for document in documents]
        frequency = Counter(token for document in self.counts for token in document)
        size = len(self.counts)
        self.idf = {
            token: math.log1p((size - count + 0.5) / (count + 0.5))
            for token, count in frequency.items()
        }
        lengths = [sum(count.values()) for count in self.counts]
        average = sum(lengths) / max(1, size) or 1
        self.norms = [K1 * (1 - B + B * length / average) for length in lengths]

    def rank(self, query, eligible):
        terms = sorted(set(tokens(query)))
        scores = []
        for index in eligible:
            counts = self.counts[index]
            score = sum(
                self.idf[token] * counts[token] * (K1 + 1) / (counts[token] + self.norms[index])
                for token in terms if counts[token]
            )
            if score:
                scores.append((index, score))
        return sorted(scores, key=lambda hit: (-hit[1], hit[0]))


class MiniLM:
    """CPU inference with attention-masked mean pooling and L2 normalisation."""

    def __init__(self, model_dir):
        import numpy as np
        import onnxruntime as ort
        from tokenizers import Tokenizer

        self.np = np
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        self.session = ort.InferenceSession(
            str(model_dir / "model.onnx"), sess_options=options, providers=["CPUExecutionProvider"]
        )
        self.input_names = {item.name for item in self.session.get_inputs()}
        self.tokenizer = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
        self.tokenizer.enable_truncation(max_length=MAX_TOKENS)
        self.tokenizer.enable_padding()
        self.query_vectors = dict(zip(QUERIES, self.encode(list(QUERIES.values()))))

    def encode(self, texts):
        np = self.np
        embeddings = []
        for start in range(0, len(texts), BATCH_SIZE):
            batch = self.tokenizer.encode_batch(texts[start:start + BATCH_SIZE])
            mask = np.array([item.attention_mask for item in batch], dtype=np.int64)
            inputs = {
                "input_ids": np.array([item.ids for item in batch], dtype=np.int64),
                "attention_mask": mask,
                "token_type_ids": np.array([item.type_ids for item in batch], dtype=np.int64),
            }
            states = self.session.run(None, {key: inputs[key] for key in self.input_names})[0]
            weighted = (states * mask[:, :, None]).sum(axis=1)
            embeddings.append(weighted / np.maximum(np.linalg.norm(weighted, axis=1, keepdims=True), 1e-12))
        return np.concatenate(embeddings)


def fuse(*rankings):
    scores = Counter()
    for ranking in rankings:
        for rank, (index, _) in enumerate(ranking, 1):
            scores[index] += 1 / (RRF_K + rank)
    return sorted(scores.items(), key=lambda hit: (-hit[1], hit[0]))


def select(ranking, passages, top_k):
    selected = []
    for index, score in ranking:
        passage = passages[index]
        # Consecutive windows can overlap. Keep the highest ranked copy of that span.
        if any(old.page == passage.page and old.start < passage.end and passage.start < old.end
               for old, _ in selected):
            continue
        selected.append((passage, score))
        if len(selected) == top_k:
            break
    return [{"passage_id": passage.passage_id, "score": round(float(score), 6)}
            for passage, score in selected]


def retrieve(passages, top_k, encoder=None):
    if not passages:
        raise ValueError("No passages to retrieve")
    indexed = [f"{p.section}\n{p.normalized}" for p in passages]
    bm25 = BM25(indexed)
    vectors = encoder.encode(indexed) if encoder else None
    methods = {"bm25": {}}
    if encoder:
        methods["hybrid"] = {}
    for detail, query in QUERIES.items():
        eligible = [
            i for i, p in enumerate(passages)
            if p.kind == "heading" or (detail != "L-a" and p.kind != "references")
        ]
        lexical = bm25.rank(query, eligible)
        methods["bm25"][detail] = select(lexical, passages, top_k)
        if encoder:
            scores = vectors @ encoder.query_vectors[detail]
            semantic = sorted(((i, scores[i]) for i in eligible), key=lambda hit: (-hit[1], hit[0]))
            # Equal depth per channel. A poor long-tail match should not get a fusion bonus.
            depth = max(20, top_k * 4)
            methods["hybrid"][detail] = select(fuse(lexical[:depth], semantic[:depth]), passages, top_k)
    return methods

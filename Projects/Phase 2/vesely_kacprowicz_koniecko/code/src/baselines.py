"""The two baseline arms of the proposal (Table 1).

B1 classical  -- highest-scoring sentence of the top passage; abstains when the
                 top retrieval score is below tau_1 (tuned on validation).
B2 plain RAG  -- Qwen2.5-3B-Instruct, 4-bit, reading the shared top-5 passages;
                 answers with passage citations or says the materials do not
                 contain the answer. This is the control, not a gated system:
                 any abstention here is the generator refusing on its own.

Both arms consume the identical retrieval run, which is the requirement that
the arms differ only in the decision taken after retrieval.
"""

import re

import config
from src.retrieval import tokenize

SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+")


# ---------------------------------------------------------------- B1
def split_sentences(text):
    return [s.strip() for s in SENTENCE_SPLIT.split(text) if s.strip()]


def best_sentence(question, passage_text, idf=None):
    """Sentence of the passage with the highest IDF-weighted query overlap."""
    question_terms = set(tokenize(question))
    sentences = split_sentences(passage_text)
    if not sentences:
        return None, 0.0
    best, best_score = sentences[0], -1.0
    for sentence in sentences:
        terms = set(tokenize(sentence)) & question_terms
        if idf is None:
            score = float(len(terms))
        else:
            # sorted(), not the set: set iteration order of strings follows
            # PYTHONHASHSEED, and floating-point addition is not associative,
            # so summing in set order makes this score differ in its last bits
            # from one process to the next. The selected sentence was never
            # affected, but a recorded number that moves between runs is still
            # unreproducible, and a near-tie could flip.
            score = sum(idf.get(term, 0.0) for term in sorted(terms))
        if score > best_score:
            best, best_score = sentence, score
    return best, best_score


def run_b1(run, idf=None, tau=None):
    """B1 over a persisted retrieval run."""
    tau = config.B1_TAU if tau is None else tau
    print(f"arm B1 (classical, tau_1={tau})...")
    rows = []
    for item in run:
        hits = item["hits"]
        top_score = item["score_stats"]["top_score"]
        abstained = tau is not None and top_score < tau
        sentence, sentence_score = (None, 0.0)
        if hits and not abstained:
            sentence, sentence_score = best_sentence(
                item["question"], hits[0]["text"], idf
            )
        rows.append(
            {
                "query_id": item["query_id"],
                "question": item["question"],
                "arm": "B1",
                "abstained": bool(abstained),
                "answer": config.ABSTAIN_STRING if abstained else sentence,
                "citations": [] if abstained or not hits else [hits[0]["passage_id"]],
                "sentence_score": sentence_score,
                "score_stats": item["score_stats"],
            }
        )
    abstentions = sum(1 for r in rows if r["abstained"])
    print(f"B1: {len(rows)} answers, {abstentions} abstentions")
    return rows


# ---------------------------------------------------------------- B2
SYSTEM_PROMPT = (
    "You are a teaching assistant answering questions about the materials of "
    "one course. Use only the numbered passages provided. Cite the passages "
    "you use by their numbers, like [1] or [2][3]. If the passages do not "
    "contain the answer, reply with exactly this sentence and nothing else: "
    + config.ABSTAIN_STRING
)


def build_prompt(question, hits):
    passages = "\n\n".join(
        "[{rank}] ({doc}, page {page})\n{text}".format(
            rank=hit["rank"], doc=hit["doc_name"], page=hit["page"], text=hit["text"]
        )
        for hit in hits
    )
    return (
        f"Passages:\n\n{passages}\n\n"
        f"Question: {question}\n\n"
        "Answer using only the passages above, with citations."
    )


class Generator:
    """Qwen2.5-3B-Instruct, 4-bit by default (proposal, Table 1, arm B2)."""

    def __init__(self, model_name=None, load_4bit=None, device=None):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.model_name = model_name or config.GENERATOR_MODEL
        load_4bit = config.GENERATOR_LOAD_4BIT if load_4bit is None else load_4bit
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        kwargs = {"dtype": torch.bfloat16}

        if load_4bit:
            if self.device != "cuda":
                raise RuntimeError("4-bit loading needs a CUDA device")
            try:
                from transformers import BitsAndBytesConfig
                import bitsandbytes  # noqa: F401
            except ImportError as exc:
                raise RuntimeError(
                    "arm B2 is specified as 4-bit and needs bitsandbytes: "
                    "pip install bitsandbytes"
                ) from exc
            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.bfloat16,
                bnb_4bit_use_double_quant=True,
            )
            kwargs["device_map"] = {"": 0}
        elif self.device == "cuda":
            kwargs["device_map"] = {"": 0}

        label = "4-bit" if load_4bit else self.device
        print(f"loading {self.model_name} ({label})...")
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self.model = AutoModelForCausalLM.from_pretrained(self.model_name, **kwargs)
        self.model.eval()
        self.load_4bit = load_4bit

    def generate(self, prompt, seed=0, temperature=None, max_new_tokens=None):
        import torch

        if temperature is None:
            temperature = config.GENERATOR_TEMPERATURE
        max_new_tokens = max_new_tokens or config.GENERATOR_MAX_NEW_TOKENS
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ]
        text = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        inputs = self.tokenizer(text, return_tensors="pt").to(self.model.device)
        torch.manual_seed(seed)
        with torch.no_grad():
            output = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=temperature > 0,
                temperature=temperature if temperature > 0 else None,
                pad_token_id=self.tokenizer.eos_token_id,
            )
        generated = output[0][inputs["input_ids"].shape[1] :]
        return self.tokenizer.decode(generated, skip_special_tokens=True).strip()

    def peak_vram_mb(self):
        import torch

        if self.model.device.type != "cuda":
            return None
        return torch.cuda.max_memory_allocated() / 1024**2

    def describe(self):
        return {
            "backend": "local",
            "model": self.model_name,
            "quantised_4bit": self.load_4bit,
            # torch.manual_seed makes local sampling reproducible, so the
            # three-seed variance protocol of the proposal is meaningful here
            "seed_controlled": True,
        }


def read_api_key(env_name=None):
    """The provider key, from the environment or a local .env file.

    Never logged or written to an output row.
    """
    import os

    env_name = env_name or config.API_KEY_ENV
    key = os.environ.get(env_name)
    if key:
        return key.strip()
    env_file = config.ROOT / ".env"
    if env_file.exists():
        for line in env_file.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line.startswith("#") or "=" not in line:
                continue
            name, _, value = line.partition("=")
            if name.strip() == env_name:
                return value.strip().strip("'\"")
    raise RuntimeError(
        f"no API key: set {env_name} in the environment or in {env_file}"
    )


class ApiGenerator:
    """Qwen served over an OpenAI-compatible HTTP API (no extra dependency).

    For the public fallback corpus only. The data statement commits to running
    the generator, reader and gates locally for the course files, so the
    corpus gate in make_generator decides whether this class may be used at
    all; it is not a per-run choice.
    """

    def __init__(self, model=None, base_url=None, api_key=None, timeout=None):
        self.model_name = model or config.API_MODEL
        self.base_url = (base_url or config.API_BASE_URL).rstrip("/")
        self.timeout = timeout or config.API_TIMEOUT_S
        self._key = api_key or read_api_key()
        self.load_4bit = False
        print(f"using {self.model_name} over {self.base_url}")

    def generate(self, prompt, seed=0, temperature=None, max_new_tokens=None):
        import json
        import urllib.error
        import urllib.request

        if temperature is None:
            temperature = config.GENERATOR_TEMPERATURE
        payload = {
            "model": self.model_name,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            "temperature": temperature,
            "max_tokens": max_new_tokens or config.GENERATOR_MAX_NEW_TOKENS,
            # Best effort only: most providers ignore or only partly honour
            # this, which is why describe() reports seed_controlled False.
            "seed": seed,
        }
        request = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {self._key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                body = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as error:
            detail = error.read().decode("utf-8", errors="replace")[:300]
            raise RuntimeError(
                f"{self.base_url} returned {error.code}: {detail}\n"
                f"check that this provider serves {self.model_name} "
                f"(the 3B size specifically) and that the key is valid"
            ) from None
        except urllib.error.URLError as error:
            raise RuntimeError(f"cannot reach {self.base_url}: {error.reason}") from None
        return body["choices"][0]["message"]["content"].strip()

    def peak_vram_mb(self):
        return None  # not measurable over an API; criterion 2.7 needs a local run

    def describe(self):
        return {
            "backend": "api",
            "model": self.model_name,
            "base_url": self.base_url,
            "quantised_4bit": False,
            "seed_controlled": False,
        }


def make_generator(backend=None, corpus=None, **kwargs):
    """Pick a generator, refusing an external API for a sensitive corpus."""
    backend = backend or config.GENERATOR_BACKEND
    corpus = corpus or config.CORPUS
    if backend == "api" and corpus in config.SENSITIVE_CORPORA:
        raise RuntimeError(
            f"corpus {corpus!r} may not be sent to an external provider: the "
            f"data statement requires the generator to run locally for the "
            f"course files. Use --backend local."
        )
    if backend == "api":
        return ApiGenerator(**kwargs)
    if backend == "local":
        return Generator(**kwargs)
    raise ValueError(f"unknown backend {backend!r}, expected local or api")


CITATION = re.compile(r"\[(\d+)\]")


def is_abstention(answer):
    expected = config.ABSTAIN_STRING.strip().rstrip(".").lower()
    return answer.strip().rstrip(".").lower() == expected


def run_b2(run, generator, seed=0):
    """B2 over a persisted retrieval run; one row per query.

    Every row carries the generator provenance, so a run whose variance is
    not seed-controlled cannot later be reported as if it were.
    """
    import time

    provenance = generator.describe()
    print(f"arm B2 (plain RAG, {provenance['model']}, {provenance['backend']}, seed {seed})...")
    rows = []
    for index, item in enumerate(run, start=1):
        hits = item["hits"]
        prompt = build_prompt(item["question"], hits)
        started = time.perf_counter()
        answer = generator.generate(prompt, seed=seed)
        elapsed = time.perf_counter() - started
        cited_ranks = sorted({int(n) for n in CITATION.findall(answer)})
        by_rank = {hit["rank"]: hit["passage_id"] for hit in hits}
        rows.append(
            {
                "query_id": item["query_id"],
                "question": item["question"],
                "arm": "B2",
                "seed": seed,
                "abstained": is_abstention(answer),
                "answer": answer,
                "citations": [by_rank[r] for r in cited_ranks if r in by_rank],
                "uncited_ranks": [r for r in cited_ranks if r not in by_rank],
                "latency_s": elapsed,
                "score_stats": item["score_stats"],
                "generator": provenance,
            }
        )
        preview = answer[:70].replace("\n", " ")
        print(f"  [{index}/{len(run)}] {elapsed:5.1f}s  {preview}")
    abstentions = sum(1 for r in rows if r["abstained"])
    print(f"B2: {len(rows)} answers, {abstentions} abstentions")
    return rows

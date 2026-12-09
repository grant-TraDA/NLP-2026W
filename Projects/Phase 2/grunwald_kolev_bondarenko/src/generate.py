"""Shared reader/generator (GPT-5.4-mini) with an on-disk cache.

gpt-5.4-mini-2026-03-17, reasoning effort "none", temperature 0, max 32 output
tokens, seed 2026. gpt-4o-mini-2024-07-18 (the Phase 1 reader) is still supported
with --model. Needs OPENAI_API_KEY (environment variable or a .env file in the
repository root).

Every call is cached in results/cache/openai.jsonl, keyed by a hash of
(model, prompt), so re-running a condition costs nothing and gives identical output.
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import threading
import time
from concurrent.futures import ThreadPoolExecutor

from common import RESULTS, ROOT

SYSTEM = ("You answer questions using the given passages. Reply with the shortest possible "
          "answer (an entity, a date, a number, or yes/no). Do not explain.")
CLOSED_SYSTEM = ("Answer the question from your own knowledge. Reply with the shortest possible "
                 "answer (an entity, a date, a number, or yes/no). Do not explain.")


DEFAULT_MODEL = "gpt-5.4-mini-2026-03-17"
# USD per 1M tokens (input, output), from the OpenAI model pages
PRICES = {"gpt-5.4-mini-2026-03-17": (0.75, 4.50), "gpt-4o-mini-2024-07-18": (0.15, 0.60)}


def request_kwargs(model: str) -> dict:
    if model.startswith("gpt-5"):
        # GPT-5 family: reasoning off, so it reads like a non-reasoning reader
        return dict(reasoning_effort="none", temperature=0, max_completion_tokens=32, seed=2026)
    return dict(temperature=0, max_tokens=32, seed=2026)


def build_prompt(question: str, passages: list[dict] | None) -> tuple[str, str]:
    if passages is None:
        return CLOSED_SYSTEM, f"Question: {question}\nAnswer:"
    ctx = "\n\n".join(f"[{i+1}] {p['title']}: {p['text']}" for i, p in enumerate(passages))
    return SYSTEM, f"Passages:\n{ctx}\n\nQuestion: {question}\nAnswer:"


def _load_env():
    f = ROOT / ".env"
    if f.exists():
        for line in f.read_text().splitlines():
            if "=" in line and not line.strip().startswith("#"):
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


class Generator:
    def __init__(self, model: str | None = None):
        _load_env()
        from openai import OpenAI
        self.model = model or DEFAULT_MODEL
        self.client = OpenAI()
        self._lock = threading.Lock()
        self.usage = {"calls": 0, "cached": 0, "prompt_tokens": 0, "completion_tokens": 0, "seconds": 0.0}
        self.cache_path = RESULTS / "cache" / "openai.jsonl"
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        self.cache = {}
        if self.cache_path.exists():
            for line in self.cache_path.read_text(encoding="utf-8").splitlines():
                r = json.loads(line)
                self.cache[r["key"]] = r

    def __call__(self, system: str, user: str) -> str:
        key = hashlib.sha256(f"{self.model}\n{system}\n{user}".encode()).hexdigest()
        if key in self.cache:
            with self._lock:
                self.usage["cached"] += 1
            return self.cache[key]["answer"]
        t0 = time.perf_counter()
        import openai
        for attempt in range(10):
            try:
                r = self.client.chat.completions.create(
                    model=self.model, **request_kwargs(self.model),
                    messages=[{"role": "system", "content": system}, {"role": "user", "content": user}])
                break
            except (openai.BadRequestError, openai.AuthenticationError, openai.PermissionDeniedError,
                    openai.NotFoundError):
                raise  # wrong parameters, key or model: retrying will not help
            except Exception:  # rate limit (429) / transient error: back off with jitter
                time.sleep(min(30.0, 2 ** attempt) * (0.5 + random.random()))
        else:
            raise RuntimeError("OpenAI call failed 10 times")
        ans = (r.choices[0].message.content or "").strip()
        pt, ct = r.usage.prompt_tokens, r.usage.completion_tokens
        dt = time.perf_counter() - t0
        rec = {"key": key, "answer": ans, "prompt_tokens": pt, "completion_tokens": ct, "seconds": round(dt, 3)}
        with self._lock:
            self.usage["calls"] += 1
            self.usage["prompt_tokens"] += pt
            self.usage["completion_tokens"] += ct
            self.usage["seconds"] += dt
            self.cache[key] = rec
            with open(self.cache_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
        return ans

    def batch(self, prompts: list[tuple[str, str]], workers: int = 32) -> list[str]:
        """Answer many prompts with parallel API calls; order is preserved.

        32 workers stays under the 2M tokens/min limit of our key (~750 tokens per call,
        ~0.65 s latency); more workers only add rate-limit retries."""
        with ThreadPoolExecutor(workers) as ex:
            return list(ex.map(lambda p: self(*p), prompts))

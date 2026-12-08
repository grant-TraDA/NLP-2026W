"""OpenRouter client and LLM config: request building, response parsing, retries (no network)."""

import io
import json
import os
import tempfile
import unittest
import urllib.error
from pathlib import Path

from emnlp_audit import env
from emnlp_audit.evaluators import llm
from emnlp_audit.evaluators.llm_config import load_llm_config
from emnlp_audit.evaluators.openrouter import (OpenRouterError, RetryableError, build_payload, chat_json,
                                               extract_json, parse_response)

RUBRIC = {"items": [{"item_id": "I1_limitations_section", "policy_mandate_years": [2024]},
                    {"item_id": "I4_computational_budget", "policy_mandate_years": [2024]}]}

CONTENT = json.dumps({"evaluations": [
    {"item_id": "I1_limitations_section", "practice_applies": "true", "evidence_status": "adequately_reported",
     "evidence_quote": "Limitations", "location": "Page 9", "justification": "Heading present."},
    {"item_id": "I4_computational_budget", "practice_applies": "false", "evidence_status": "not_applicable",
     "evidence_quote": "", "location": "", "justification": "Position paper."},
]})


def ok_body(content=CONTENT):
    return {
        "id": "gen-123", "model": "meta/muse-ember", "provider": "Google", "system_fingerprint": None,
        "choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": content}}],
        "usage": {"prompt_tokens": 1000, "completion_tokens": 200, "total_tokens": 1200, "cost": 0.0002,
                  "completion_tokens_details": {"reasoning_tokens": 80},
                  "prompt_tokens_details": {"cached_tokens": 0}},
    }


class ConfigTest(unittest.TestCase):
    def test_defaults_and_per_model_settings(self):
        cfg = load_llm_config()
        self.assertEqual(cfg["model"], "meta/muse-ember")
        self.assertEqual(cfg["generation"]["temperature"], 0.0)
        self.assertEqual(cfg["generation"]["reasoning_effort"], "medium")
        self.assertTrue(cfg["input"]["anonymize"])
        self.assertTrue(cfg["routing"]["zdr"])
        self.assertEqual(cfg["routing"]["data_collection"], "deny")

    def test_cli_overrides_win(self):
        cfg = load_llm_config(model="deepseek/deepseek-v4.1-flash", reasoning_effort="low", anonymize=False)
        self.assertEqual(cfg["model"], "deepseek/deepseek-v4.1-flash")
        self.assertEqual(cfg["generation"]["reasoning_effort"], "low")
        self.assertFalse(cfg["input"]["anonymize"])
        self.assertEqual(cfg["routing"]["quantizations"], ["fp8", "bf16"])
        self.assertIn("September", cfg["model_checkpoint"])

    def test_only_deepseek_is_secondary_and_quantization_only_there(self):
        cfg = load_llm_config()
        self.assertEqual(cfg["secondary_models"], ["deepseek/deepseek-v4.1-flash"])
        self.assertNotIn("quantizations", cfg["routing"])  # muse-ember runs on Vertex (quantisation "unknown")
        self.assertFalse(any("gemini" in m for m in [cfg["default_model"], *cfg["secondary_models"],
                                                     *cfg.get("models", {}), *cfg.get("pricing", {})]))

    def test_bad_effort_rejected(self):
        with self.assertRaises(SystemExit):
            load_llm_config(reasoning_effort="maximal")


class PayloadTest(unittest.TestCase):
    def test_payload_contains_schema_seed_routing_and_no_top_p(self):
        cfg = load_llm_config()
        payload = build_payload("hi", cfg["model"], cfg, llm.response_json_schema(RUBRIC))
        self.assertEqual(payload["seed"], 42)
        self.assertEqual(payload["temperature"], 0.0)
        self.assertNotIn("top_p", payload)
        self.assertEqual(payload["reasoning"], {"effort": "medium", "exclude": True})
        self.assertEqual(payload["response_format"]["type"], "json_schema")
        self.assertTrue(payload["response_format"]["json_schema"]["strict"])
        self.assertEqual(payload["provider"]["zdr"], True)
        self.assertEqual(payload["usage"], {"include": True})
        enum = payload["response_format"]["json_schema"]["schema"]["properties"]["evaluations"]["items"][
            "properties"]["item_id"]["enum"]
        self.assertEqual(enum, ["I1_limitations_section", "I4_computational_budget"])

    def test_effort_none_omits_reasoning(self):
        cfg = load_llm_config(reasoning_effort="none")
        self.assertNotIn("reasoning", build_payload("hi", cfg["model"], cfg, None))


class ResponseParsingTest(unittest.TestCase):
    def test_parse_usage_provider_and_model(self):
        r = parse_response(ok_body())
        self.assertEqual(r["model_returned"], "meta/muse-ember")
        self.assertEqual(r["provider"], "Google")
        self.assertEqual(r["usage"]["reasoning_tokens"], 80)
        self.assertEqual(r["usage"]["cost"], 0.0002)
        self.assertEqual(r["generation_id"], "gen-123")

    def test_embedded_error_is_retryable_or_fatal(self):
        with self.assertRaises(RetryableError):
            parse_response({"error": {"code": 502, "message": "upstream"}})
        with self.assertRaises(OpenRouterError):
            parse_response({"error": {"code": 400, "message": "bad schema"}})
        with self.assertRaises(RetryableError):
            parse_response({"choices": []})

    def test_extract_json_tolerates_fences_and_prose(self):
        self.assertEqual(extract_json('```json\n{"a": 1}\n```'), {"a": 1})
        self.assertEqual(extract_json('Here you go: {"a": 2} done'), {"a": 2})
        with self.assertRaises(ValueError):
            extract_json("no json at all")


class ChatRetryTest(unittest.TestCase):
    def setUp(self):
        self.cfg = load_llm_config()
        self.sleeps = []

    def test_success_first_try(self):
        r = chat_json("p", "meta/muse-ember", "k", self.cfg, post=lambda *a: ok_body(), sleep=self.sleeps.append)
        self.assertEqual(r["attempts"], 1)
        self.assertEqual(len(r["parsed_json"]["evaluations"]), 2)

    def test_retries_on_transient_error_then_succeeds(self):
        calls = []

        def post(*a):
            calls.append(1)
            if len(calls) < 3:
                raise RetryableError("HTTP 429")
            return ok_body()

        r = chat_json("p", "m", "k", self.cfg, post=post, sleep=self.sleeps.append)
        self.assertEqual(r["attempts"], 3)
        self.assertEqual(self.sleeps, [5.0, 10.0])  # exponential backoff from config

    def test_invalid_json_is_retried_and_finally_returned_with_error(self):
        r = chat_json("p", "m", "k", self.cfg, post=lambda *a: ok_body("not json"), sleep=self.sleeps.append)
        self.assertIsNone(r["parsed_json"])
        self.assertIsNotNone(r["json_error"])
        self.assertEqual(r["attempts"], self.cfg["request"]["max_retries"] + 1)

    def test_billed_usage_is_summed_over_invalid_json_retries(self):
        bodies = [ok_body("not json"), ok_body("still not json"), ok_body()]
        r = chat_json("p", "m", "k", self.cfg, post=lambda *a: bodies.pop(0), sleep=self.sleeps.append)
        self.assertEqual(r["attempts"], 3)
        self.assertEqual(r["usage"]["cost"], 0.0002)  # last attempt, as returned by OpenRouter
        self.assertAlmostEqual(r["usage"]["cost_all_attempts"], 0.0006)
        self.assertEqual(r["usage"]["prompt_tokens_all_attempts"], 3000)
        self.assertEqual(r["usage"]["completion_tokens_all_attempts"], 600)

    def test_fatal_http_error_raises_without_retry(self):
        def post(*a):
            raise OpenRouterError("HTTP 401 (invalid OPENROUTER_API_KEY?)")

        with self.assertRaises(OpenRouterError):
            chat_json("p", "m", "k", self.cfg, post=post, sleep=self.sleeps.append)
        self.assertEqual(self.sleeps, [])

    def test_http_error_body_never_contains_key(self):
        from emnlp_audit.evaluators import openrouter

        secret = "sk-or-SECRET"

        def fake_urlopen(req, timeout):
            raise urllib.error.HTTPError(req.full_url, 401, "Unauthorized", {}, io.BytesIO(f"bad key {secret}".encode()))

        orig = openrouter.urllib.request.urlopen
        openrouter.urllib.request.urlopen = fake_urlopen
        try:
            with self.assertRaises(OpenRouterError) as ctx:
                openrouter._post("https://x", {}, secret, 1)
        finally:
            openrouter.urllib.request.urlopen = orig
        self.assertNotIn(secret, str(ctx.exception))


class RecordsTest(unittest.TestCase):
    def test_string_practice_applies_and_missing_items(self):
        paper = {"anthology_id": "2024.emnlp-main.1", "year": 2024, "track": "Main"}
        resp = json.loads(CONTENT)
        resp["evaluations"] = resp["evaluations"][:1]
        recs = {r["item_id"]: r for r in llm.to_records(paper, resp, "--- [PAGE 9] ---\nLimitations\n", RUBRIC, "m")}
        self.assertIs(recs["I1_limitations_section"]["practice_applies"], True)
        self.assertEqual(recs["I1_limitations_section"]["evidence_status"], "adequately_reported")
        self.assertEqual(recs["I4_computational_budget"]["evidence_status"], "uncertain")

    def test_suspect_parse_turns_not_reported_into_uncertain(self):
        paper = {"anthology_id": "2020.emnlp-main.1", "year": 2020, "track": "Main"}
        resp = {"evaluations": [{"item_id": "I4_computational_budget", "practice_applies": "true",
                                 "evidence_status": "not_reported", "evidence_quote": "", "location": "",
                                 "justification": ""}]}
        rec = [r for r in llm.to_records(paper, resp, "text", RUBRIC, "m", parse_flag="suspect_low_text")
               if r["item_id"] == "I4_computational_budget"][0]
        self.assertEqual(rec["evidence_status"], "uncertain")
        rec_ok = [r for r in llm.to_records(paper, resp, "text", RUBRIC, "m", parse_flag="ok")
                  if r["item_id"] == "I4_computational_budget"][0]
        self.assertEqual(rec_ok["evidence_status"], "not_reported")


class DotenvTest(unittest.TestCase):
    def test_parse_env_file(self):
        parsed = env.parse_env_file('# c\nexport A=1\nB="two words"\nC=3 # note\n\nbad line\n')
        self.assertEqual(parsed, {"A": "1", "B": "two words", "C": "3"})

    def test_existing_environment_wins_and_missing_key_exits(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / ".env"
            p.write_text("EMNLP_AUDIT_TEST_VAR=from_file\n")
            os.environ["EMNLP_AUDIT_TEST_VAR"] = "from_env"
            try:
                env.load_dotenv(p)
                self.assertEqual(os.environ["EMNLP_AUDIT_TEST_VAR"], "from_env")
            finally:
                del os.environ["EMNLP_AUDIT_TEST_VAR"]
        saved = os.environ.pop(env.OPENROUTER_KEY_VAR, None)
        orig = env.paths.ENV_PATH
        env.paths.ENV_PATH = Path("/nonexistent/.env")
        try:
            with self.assertRaises(SystemExit) as ctx:
                env.require_openrouter_key()
            self.assertIn("OPENROUTER_API_KEY is not set", str(ctx.exception.code))
        finally:
            env.paths.ENV_PATH = orig
            if saved is not None:
                os.environ[env.OPENROUTER_KEY_VAR] = saved


if __name__ == "__main__":
    unittest.main()

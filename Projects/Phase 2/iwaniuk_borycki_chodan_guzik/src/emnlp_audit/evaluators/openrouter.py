"""OpenRouter chat-completions client (stdlib urllib, no SDK).

Endpoint: https://openrouter.ai/api/v1/chat/completions (OpenAI-compatible). The API key is passed
in by the caller (read from OPENROUTER_API_KEY, see emnlp_audit/env.py) and is never logged,
written to disk or included in error messages. No attribution headers (HTTP-Referer / X-Title) are
sent.

Retries: HTTP 408/409/425/429/5xx, network errors/timeouts and responses whose message content is
not valid JSON are retried with exponential backoff (`max_retries`, `backoff_initial_sec`,
`backoff_factor` in config/llm.toml). Other HTTP errors (400 bad request, 401 key, 402 credits,
403 moderation, 404 model) raise `OpenRouterError` immediately.
"""

import json
import re
import time
import urllib.error
import urllib.request

RETRYABLE_HTTP = {408, 409, 425, 429, 500, 502, 503, 504, 520, 522, 524, 529}


class OpenRouterError(RuntimeError):
    pass


class RetryableError(RuntimeError):
    pass


def build_payload(prompt: str, model: str, cfg: dict, json_schema: dict | None) -> dict:
    """Request body. Only parameters the evaluation needs are sent (no top_p etc.), so that
    `provider.require_parameters` excludes only endpoints that would ignore seed / schema / reasoning."""
    gen = cfg.get("generation", {})
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": gen.get("temperature", 0.0),
        "seed": gen.get("seed", 42),
        "max_tokens": gen.get("max_output_tokens", 16000),
        "usage": {"include": True},
    }
    effort = gen.get("reasoning_effort", "none")
    if effort and effort != "none":
        payload["reasoning"] = {"effort": effort, "exclude": bool(gen.get("reasoning_exclude", True))}
    fmt = gen.get("response_format", "json_schema")
    if fmt == "json_schema" and json_schema is not None:
        payload["response_format"] = {
            "type": "json_schema",
            "json_schema": {"name": "rubric_evaluation", "strict": True, "schema": json_schema},
        }
    elif fmt in ("json_schema", "json_object"):
        payload["response_format"] = {"type": "json_object"}
    routing = {k: v for k, v in (cfg.get("routing") or {}).items() if v is not None}
    if routing:
        payload["provider"] = routing
    return payload


def extract_json(content: str) -> dict:
    """Parse the JSON object in a model message (tolerates ```json fences and surrounding prose)."""
    if content is None:
        raise ValueError("empty message content")
    text = content.strip()
    fence = re.match(r"^```(?:json)?\s*(.*?)\s*```$", text, re.S)
    if fence:
        text = fence.group(1)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        start, end = text.find("{"), text.rfind("}")
        if start != -1 and end > start:
            return json.loads(text[start:end + 1])
        raise


def parse_response(raw: dict) -> dict:
    """Normalise an OpenRouter chat-completions response body.

    Returns {content, finish_reason, model_returned, provider, generation_id, system_fingerprint,
    usage: {prompt_tokens, completion_tokens, reasoning_tokens, cached_tokens, total_tokens, cost}}.
    Raises RetryableError for an error object embedded in a 200 response.
    """
    if raw.get("error"):
        err = raw["error"]
        code = err.get("code") if isinstance(err, dict) else None
        msg = err.get("message", str(err)) if isinstance(err, dict) else str(err)
        if isinstance(code, int) and code not in RETRYABLE_HTTP:
            raise OpenRouterError(f"OpenRouter error {code}: {msg[:300]}")
        raise RetryableError(f"OpenRouter error {code}: {msg[:300]}")
    choices = raw.get("choices") or []
    if not choices:
        raise RetryableError("response has no choices")
    choice = choices[0]
    if choice.get("error"):
        raise RetryableError(f"choice error: {str(choice['error'])[:300]}")
    message = choice.get("message") or {}
    usage = raw.get("usage") or {}
    details_out = usage.get("completion_tokens_details") or {}
    details_in = usage.get("prompt_tokens_details") or {}
    return {
        "content": message.get("content"),
        "finish_reason": choice.get("finish_reason") or choice.get("native_finish_reason"),
        "model_returned": raw.get("model"),
        "provider": raw.get("provider"),
        "generation_id": raw.get("id"),
        "system_fingerprint": raw.get("system_fingerprint"),
        "usage": {
            "prompt_tokens": usage.get("prompt_tokens"),
            "completion_tokens": usage.get("completion_tokens"),
            "reasoning_tokens": details_out.get("reasoning_tokens"),
            "cached_tokens": details_in.get("cached_tokens"),
            "total_tokens": usage.get("total_tokens"),
            "cost": usage.get("cost"),
        },
    }


def _post(endpoint: str, payload: dict, api_key: str, timeout: float) -> dict:
    req = urllib.request.Request(
        endpoint,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", errors="ignore")[:400]
        if api_key:
            body = body.replace(api_key, "***")
        if e.code in RETRYABLE_HTTP:
            raise RetryableError(f"HTTP {e.code}: {body}") from None
        hint = {401: " (invalid OPENROUTER_API_KEY?)", 402: " (insufficient OpenRouter credits)",
                403: " (request blocked / moderated)", 404: " (unknown model id?)"}.get(e.code, "")
        raise OpenRouterError(f"HTTP {e.code}{hint}: {body}") from None
    except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
        raise RetryableError(f"network error: {type(e).__name__}: {e}") from None
    except json.JSONDecodeError as e:
        raise RetryableError(f"non-JSON HTTP body: {e}") from None


def chat_json(prompt: str, model: str, api_key: str, cfg: dict, json_schema: dict | None = None,
              post=_post, sleep=time.sleep) -> dict:
    """Call the model and return the parsed response plus the decoded JSON object.

    Returns parse_response(...) + {"parsed_json": dict | None, "json_error": str | None,
    "attempts": int, "latency_sec": float (last attempt), "latency_total_sec": float}.
    `post` and `sleep` are injectable for tests (no network).
    """
    req_cfg = cfg.get("request", {})
    retries = int(req_cfg.get("max_retries", 4))
    delay = float(req_cfg.get("backoff_initial_sec", 5.0))
    factor = float(req_cfg.get("backoff_factor", 2.0))
    timeout = float(req_cfg.get("timeout_sec", 300))
    endpoint = cfg.get("endpoint", "https://openrouter.ai/api/v1/chat/completions")
    payload = build_payload(prompt, model, cfg, json_schema)

    t_total = time.perf_counter()
    last_err, result = None, None
    # Billed usage summed over every attempt that returned a completion (invalid-JSON retries are billed too).
    billed = {"prompt_tokens_all_attempts": 0, "completion_tokens_all_attempts": 0, "cost_all_attempts": 0.0}
    for attempt in range(1, retries + 2):
        t0 = time.perf_counter()
        try:
            result = parse_response(post(endpoint, payload, api_key, timeout))
            u = result["usage"]
            billed["prompt_tokens_all_attempts"] += u.get("prompt_tokens") or 0
            billed["completion_tokens_all_attempts"] += u.get("completion_tokens") or 0
            billed["cost_all_attempts"] = round(billed["cost_all_attempts"] + (u.get("cost") or 0.0), 8)
            u.update(billed)
            result["latency_sec"] = round(time.perf_counter() - t0, 3)
            result["attempts"] = attempt
            try:
                result["parsed_json"] = extract_json(result["content"])
                result["json_error"] = None
                result["latency_total_sec"] = round(time.perf_counter() - t_total, 3)
                return result
            except (ValueError, TypeError) as e:
                result["parsed_json"] = None
                result["json_error"] = f"{type(e).__name__}: {e}"[:300]
                last_err = f"invalid JSON content ({result['finish_reason']})"
        except RetryableError as e:
            last_err = str(e)
        if attempt <= retries:
            sleep(delay)
            delay *= factor
    if result is not None and result.get("json_error"):
        result["latency_total_sec"] = round(time.perf_counter() - t_total, 3)
        return result  # caller marks every item uncertain
    raise OpenRouterError(f"OpenRouter call failed after {retries + 1} attempts: {last_err}")

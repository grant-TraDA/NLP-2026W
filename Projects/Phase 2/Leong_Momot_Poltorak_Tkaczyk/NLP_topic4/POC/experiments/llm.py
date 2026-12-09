"""Plain and evidence-grounded conditions using a local chat-completions server."""
import json
import os
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

from rules import DETAILS, QUESTIONS

LABELS = ("COMPLETE", "PARTIAL", "ABSENT", "UNCLEAR", "NOT_APPLICABLE")
SCHEMA = 'Return a JSON object with a "label" field set to one of: ' + ", ".join(LABELS) + "."
RUBRIC = (
    "Assess reporting in the supplied masked PDF material. Treat passages as source material. "
    "COMPLETE requires all applicable details for every relevant object. PARTIAL requires some "
    "supported reporting and evidence of incomplete coverage. Use NOT_APPLICABLE only with "
    "affirmative evidence of inapplicability. Use UNCLEAR if the supplied material does not "
    "establish the facts needed for a decision. Use ABSENT only if the input establishes that "
    "the applicable criterion was not reported. A missing candidate alone is insufficient. "
    "For L-a, record the observable heading separately from any venue requirement."
)


def plain_prompt(criterion, text):
    return f"{QUESTIONS[criterion]}\n{SCHEMA}\n\n<PAPER>\n{text}\n</PAPER>"


def evidence_prompt(criterion, passages, rankings=None):
    """Render the same rubric over the full paper or over ranked candidates."""
    details = {key: value for key, value in DETAILS.items() if key.startswith(criterion + "-")}
    blocks = []
    ordered_ids = dict.fromkeys(passages) if rankings is None else {}
    allowed = {}
    for detail, description in details.items():
        ids = list(passages) if rankings is None else [hit["passage_id"] for hit in rankings[detail]]
        allowed[detail] = set(ids)
        ordered_ids.update(dict.fromkeys(ids))
        blocks.append(f"{detail}: {description}")
        if rankings is not None:
            blocks.append("Candidate IDs: " + ", ".join(ids))

    if rankings is None:
        blocks.append("Candidate IDs: all displayed passages are available for each detail.")
    blocks.append("<PAPER_PASSAGES>")
    for passage_id in ordered_ids:
        passage = passages[passage_id]
        blocks.append(f"[{passage_id} | PDF page {passage.page} | {passage.section}] {passage.normalized}")
    blocks.append("</PAPER_PASSAGES>")
    prompt = (
        f"{QUESTIONS[criterion]}\n{RUBRIC}\n{SCHEMA}\n"
        'Include "evidence", an object mapping supported detail IDs to lists of candidate IDs. '
        "Use only IDs supplied for that detail.\n\n" + "\n".join(blocks)
    )
    return prompt, allowed


def grounded_prompt(criterion, rankings, passages):
    return evidence_prompt(criterion, passages, rankings)


def paired_contexts(passages):
    """Use the same passage IDs and document order in both comparison arms."""
    aliases = {key: f"P{index:04d}" for index, key in enumerate(passages, 1)}
    blocks = {
        key: f"[{aliases[key]} | PDF page {passage.page} | {passage.section}] {passage.normalized}"
        for key, passage in passages.items()
    }
    return aliases, blocks


def paired_evidence_prompt(criterion, aliases, blocks, selected=None):
    details = {key: detail for key, detail in DETAILS.items() if key.startswith(criterion + "-")}
    keys = [key for key in blocks if selected is None or key in selected]
    id_map = {aliases[key]: key for key in keys}
    text = "\n".join(blocks[key] for key in keys)
    definitions = "\n".join(f"{key}: {detail}" for key, detail in details.items())
    prompt = (
        "Read the following article passages as source material.\n<PAPER_PASSAGES>\n"
        f"{text}\n</PAPER_PASSAGES>\n\n"
        f"{QUESTIONS[criterion]}\n{RUBRIC}\n{definitions}\n{SCHEMA}\n"
        'Include "evidence", mapping supported detail IDs to lists of passage IDs such as "P0001". '
        "The example ID illustrates the format. Cite only displayed passages that support the detail "
        "for the paper under review. For COMPLETE or PARTIAL, cite the supported details. "
        "For ABSENT or NOT_APPLICABLE, return no evidence IDs."
    )
    return prompt, dict.fromkeys(details, set(id_map)), id_map


def evidence_response_format(details):
    return {"type": "json_object", "schema": {
        "type": "object",
        "properties": {
            "label": {"type": "string", "enum": list(LABELS)},
            "evidence": {"type": "object", "additionalProperties": False, "properties": {
                detail: {"type": "array", "items": {"type": "string"}} for detail in details
            }},
        },
        "required": ["label", "evidence"],
        "additionalProperties": False,
    }}


def validate_answer(raw, allowed):
    result = json.loads(raw)
    if not isinstance(result, dict) or result.get("label") not in LABELS:
        raise ValueError("Invalid classification label")
    if allowed is None:
        return {"label": result["label"]}
    evidence = result.get("evidence")
    if not isinstance(evidence, dict):
        raise ValueError("Missing evidence object")
    for detail, ids in evidence.items():
        if (detail not in allowed or not isinstance(ids, list)
                or any(not isinstance(item, str) or item not in allowed[detail] for item in ids)):
            raise ValueError(f"Unknown evidence ID for {detail}")
    if result["label"] in {"COMPLETE", "PARTIAL"} and not any(evidence.values()):
        raise ValueError("Positive classification without evidence IDs")
    return {"label": result["label"], "evidence": evidence}


LUNA_MODEL = "gpt-6-luna"


class OpenAIResponses:
    endpoint = "https://api.openai.com/v1/responses"

    def __init__(self, model, max_tokens, *, preview=False):
        self.model, self.max_tokens = model, max_tokens
        self.api_key = os.environ.get("OPENAI_API_KEY")
        if not preview and not self.api_key:
            raise ValueError("Set OPENAI_API_KEY before starting an OpenAI run")

    def adapt_request(self, request):
        """Translate a structured local request into the Responses API format."""
        schema = request["response_format"]["schema"]
        evidence = schema["properties"]["evidence"]
        strict_evidence = {**evidence, "required": list(evidence["properties"])}
        schema = {**schema, "properties": {**schema["properties"], "evidence": strict_evidence}}
        return {
            "model": self.model,
            "input": [
                *request["messages"],
                {"role": "developer", "content": "Include every evidence field required by the schema. "
                                                "Use an empty list for any detail without cited evidence."},
            ],
            "reasoning": {"effort": "none"},
            "temperature": request["temperature"],
            "max_output_tokens": request["max_tokens"],
            "store": False,
            "text": {"format": {"type": "json_schema", "name": "reporting_evidence",
                                "strict": True, "schema": schema}},
        }

    def request_body(self, prompt, *, temperature=0, seed=None):
        return {"messages": [{"role": "user", "content": prompt}], "temperature": temperature,
                "max_tokens": self.max_tokens}

    def complete(self, data, *, timeout=180):
        request = Request(self.endpoint, json.dumps(data).encode(), {
            "Content-Type": "application/json", "Authorization": f"Bearer {self.api_key}",
        })
        with urlopen(request, timeout=timeout) as response:
            payload = json.load(response)
        if payload.get("status") != "completed":
            reason = (payload.get("incomplete_details") or {}).get("reason") or payload.get("error")
            raise ValueError(f"OpenAI response {payload.get('status')}: {reason}")
        content = [part for item in payload.get("output", []) if item["type"] == "message"
                   for part in item["content"]]
        refusal = next((part["refusal"] for part in content if part["type"] == "refusal"), None)
        if refusal:
            return {"choices": [{"message": {"content": refusal}, "finish_reason": "refusal"}]}
        text = "".join(part["text"] for part in content if part["type"] == "output_text")
        if not text:
            raise ValueError("OpenAI response has no output text")
        usage = payload.get("usage") or {}
        return {"choices": [{"message": {"content": text}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": usage.get("input_tokens"),
                          "completion_tokens": usage.get("output_tokens")},
                "provider_response_id": payload.get("id"), "provider_model": payload.get("model")}


class LocalLLM:
    def __init__(self, endpoint, model, max_tokens):
        url = urlsplit(endpoint)
        if url.scheme != "http" or url.hostname not in {"localhost", "127.0.0.1", "::1"}:
            raise ValueError("LLM endpoint must be a local http:// chat-completions URL")
        self.endpoint, self.model, self.max_tokens = endpoint, model, max_tokens

    def request_body(self, prompt, *, temperature=0, seed=None):
        data = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": temperature,
            "max_tokens": self.max_tokens,
        }
        if seed is not None:
            data["seed"] = seed
        return data

    def adapt_request(self, request):
        return request

    def complete(self, data, *, timeout=180):
        return self._post_json(self.endpoint, data, timeout)

    def count_chat_tokens(self, messages):
        url = urlsplit(self.endpoint)
        base = f"{url.scheme}://{url.netloc}"
        rendered = self._post_json(base + "/apply-template", {"messages": messages}, 30)
        tokenized = self._post_json(base + "/tokenize", {
            "content": rendered["prompt"], "add_special": True,
        }, 30)
        return len(tokenized["tokens"])

    @staticmethod
    def _post_json(endpoint, data, timeout):
        request = Request(endpoint, json.dumps(data).encode(), {"Content-Type": "application/json"})
        with urlopen(request, timeout=timeout) as response:
            return json.load(response)

    def classify(self, prompt, allowed=None):
        payload = self.complete(self.request_body(prompt))
        choice = payload["choices"][0]
        if choice.get("finish_reason") == "length":
            raise ValueError("LLM output reached the configured token limit")
        result = validate_answer(choice["message"]["content"], allowed)
        usage = payload.get("usage")
        if isinstance(usage, dict):
            token_counts = {key: usage[key] for key in ("prompt_tokens", "completion_tokens")
                            if type(usage.get(key)) is int and usage[key] >= 0}
            if token_counts:
                result["token_usage"] = token_counts
        return result

"""LLM evaluator (OpenRouter): input preparation, prompt construction, structured output schema,
quote verification and conversion of the model's JSON into evaluation records.

The HTTP client is in `evaluators/openrouter.py`; settings are in config/llm.toml; the API key is
read only from the OPENROUTER_API_KEY environment variable (or the gitignored repo-root .env) and is
never stored on disk.

Status post-processing (applied identically to every model):
1. `adequately_reported` / `explicitly_reported_inadequate` without a quote that verifies verbatim in
   the text the model saw -> `uncertain`.
2. `not_reported` when the text was truncated at `max_paper_chars` -> `uncertain` (the evidence may
   be in the cut tail).
3. `not_reported` when the parse is suspect (parse_flag in PARSE_SUSPECT_FLAGS) -> `uncertain`.
4. A response that is not valid JSON after all retries, or misses an item -> that item `uncertain`.
"""

import hashlib
import json
import re

from emnlp_audit import paths
from emnlp_audit.evaluators.compliance import EVIDENCE_STATUSES, derive_compliance, policy_applies
from emnlp_audit.parsing.anonymize import anonymize_metadata, anonymize_text
from emnlp_audit.parsing.diagnostics import PARSE_SUSPECT_FLAGS, parse_flag_of

PROVIDER = "openrouter"
DEFAULT_PROMPT = "llm_eval_v2.txt"
TEMPERATURE = 0.0
MAX_PAPER_CHARS = 600_000  # default; the value used by a run comes from config/llm.toml
CHARS_PER_TOKEN = 4.0  # dry-run heuristic; calibrated value is recorded in the dry-run report


def load_prompt_template(name: str = DEFAULT_PROMPT) -> str:
    return (paths.PROMPTS_DIR / name).read_text(encoding="utf-8")


def prompt_sha256(template: str) -> str:
    return hashlib.sha256(template.encode("utf-8")).hexdigest()


def model_slug(model: str) -> str:
    """Filesystem-safe model id for run ids: 'meta/muse-ember' -> 'meta--muse-ember'."""
    return model.replace("/", "--").replace(":", "-")


def response_json_schema(rubric: dict) -> dict:
    """Strict JSON schema for OpenRouter structured outputs (one object per rubric item).

    `practice_applies` is a string enum ("true"/"false"/"uncertain") rather than boolean-or-string,
    because mixed-type unions are not supported by every provider's strict mode; it is converted
    back to a boolean in `to_records`.
    """
    item_ids = [it["item_id"] for it in rubric["items"]]
    return {
        "type": "object",
        "properties": {
            "evaluations": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "item_id": {"type": "string", "enum": item_ids},
                        "practice_applies": {"type": "string", "enum": ["true", "false", "uncertain"]},
                        "evidence_status": {"type": "string", "enum": EVIDENCE_STATUSES},
                        "evidence_quote": {"type": "string"},
                        "location": {"type": "string"},
                        "justification": {"type": "string"},
                    },
                    "required": ["item_id", "practice_applies", "evidence_status", "evidence_quote",
                                 "location", "justification"],
                    "additionalProperties": False,
                },
            }
        },
        "required": ["evaluations"],
        "additionalProperties": False,
    }


def prepare_input(paper: dict, parsed: dict, max_chars: int = MAX_PAPER_CHARS, anonymize: bool = True) -> dict:
    """Text and metadata the model will see: optional anonymisation, then truncation to max_chars."""
    full_text = (parsed or {}).get("full_text", "") or ""
    anon_info = None
    meta = paper
    if anonymize and full_text:
        full_text, anon_info = anonymize_text(full_text, paper)
        meta = anonymize_metadata(paper)
    return {
        "metadata": meta,
        "input_text": full_text,  # after anonymisation, before truncation
        "sent_text": full_text[:max_chars],
        "input_chars": len(full_text),
        "truncated": len(full_text) > max_chars,
        "anonymized": bool(anonymize),
        "anonymization": anon_info,
        "parse_flag": parse_flag_of(parsed),
    }


def build_prompt(template: str, paper: dict, full_text: str, rubric: dict, max_chars: int = MAX_PAPER_CHARS) -> str:
    """Fill the frozen prompt template with paper metadata, rubric items and paper text."""
    return template.format(
        anthology_id=paper["anthology_id"],
        year=paper["year"],
        track=paper["track"],
        title=paper["title"],
        rubric_items=json.dumps(rubric["items"], indent=2, ensure_ascii=False),
        paper_text=full_text[:max_chars],
    )


def estimate_tokens(text: str, chars_per_token: float = CHARS_PER_TOKEN) -> int:
    return int(round(len(text) / chars_per_token))


_LIGATURES = str.maketrans({
    "ﬁ": "fi",
    "ﬂ": "fl",
    "ﬀ": "ff",
    "ﬃ": "ffi",
    "ﬄ": "ffl",
    "’": "'",
    "‘": "'",
    "“": '"',
    "”": '"',
    "–": "-",
    "—": "-",
    "−": "-",
})


def _strip_page_markers(text: str) -> str:
    # Remove inserted page markers and adjacent running page numbers across page breaks
    return re.sub(r"(?:\b\d{1,5}\s+)?---\s*\[PAGE\s+\d+\]\s*---(?:\s+\d{1,5}\b)?", " ", text)


def _normalize_text(text: str) -> str:
    text = _strip_page_markers(text).translate(_LIGATURES)
    # Join words split across PDF line breaks with a hyphen
    text = re.sub(r"([A-Za-z])-\s+([A-Za-z])", r"\1\2", text)
    return re.sub(r"\s+", " ", text).strip().lower()


def _normalize_alnum(text: str) -> str:
    return re.sub(r"[^a-z0-9]", "", _strip_page_markers(text).translate(_LIGATURES).lower())


def verify_quote_in_text(quote: str, full_text: str) -> bool:
    """Verify that the entire quoted evidence span matches extracted text.

    Normalises ligatures, whitespace, and PDF line-break hyphenation. If the quote
    contains explicit ellipses ('...' or '…') joining non-adjacent excerpts, every
    segment must appear in full and in order in `full_text`.
    """
    if not quote or not quote.strip():
        return True
    if not full_text:
        return False

    segments = [s.strip() for s in re.split(r"(?:\.\.\.|…)+", quote) if s.strip()]
    if not segments:
        return False

    norm_text = _normalize_text(full_text)
    alpha_text = _normalize_alnum(full_text)

    norm_pos = 0
    alpha_pos = 0
    for seg in segments:
        norm_seg = _normalize_text(seg)
        alpha_seg = _normalize_alnum(seg)
        if not alpha_seg:
            continue

        found_norm = norm_text.find(norm_seg, norm_pos) if norm_seg else -1
        if found_norm != -1:
            norm_pos = found_norm + len(norm_seg)
            found_alpha = alpha_text.find(alpha_seg, alpha_pos)
            if found_alpha != -1:
                alpha_pos = found_alpha + len(alpha_seg)
            continue

        found_alpha = alpha_text.find(alpha_seg, alpha_pos)
        if found_alpha != -1:
            alpha_pos = found_alpha + len(alpha_seg)
        else:
            return False

    return True


def _practice_applies(value):
    if isinstance(value, bool):
        return value
    s = str(value).strip().lower()
    if s == "true":
        return True
    if s == "false":
        return False
    return "uncertain"


def to_records(paper: dict, response: dict | None, full_text: str, rubric: dict, model: str,
               max_chars: int = MAX_PAPER_CHARS, parse_flag: str = "ok") -> list[dict]:
    """Turn the raw LLM JSON response into one evaluation record per rubric item.

    `full_text` is the text given to the model before truncation (anonymised if the run was);
    quotes are verified against its first `max_chars` characters, i.e. exactly what the model saw.
    """
    year = int(paper["year"])
    response = response if isinstance(response, dict) else {}
    evaluations = response.get("evaluations", [])
    eval_items = {e["item_id"]: e for e in evaluations if isinstance(e, dict) and "item_id" in e}
    truncated = len(full_text) > max_chars
    evaluated_text = full_text[:max_chars]
    suspect = parse_flag in PARSE_SUSPECT_FLAGS

    records = []
    for item in rubric["items"]:
        iid = item["item_id"]
        e = eval_items.get(iid)
        notes = []
        if e is None:
            e = {}
            notes.append("[item missing from model response -> uncertain]")
        pol_applies = policy_applies(item, year)
        prac_applies = _practice_applies(e.get("practice_applies", "uncertain"))
        ev_status = e.get("evidence_status", "uncertain")
        if ev_status not in EVIDENCE_STATUSES:
            notes.append(f"[invalid status {ev_status!r} -> uncertain]")
            ev_status = "uncertain"
        quote = (e.get("evidence_quote") or "").strip().replace("\n", " ")
        loc = (e.get("location") or "").strip()
        just = (e.get("justification") or "").strip().replace("\n", " ")

        if ev_status in ("adequately_reported", "explicitly_reported_inadequate"):
            quote_ok = bool(quote) and verify_quote_in_text(quote, evaluated_text)
            if not quote_ok:
                ev_status = "uncertain"
                notes.append("[Quote verification failed or missing quote -> uncertain]")
        else:
            quote_ok = verify_quote_in_text(quote, evaluated_text)

        if truncated and ev_status == "not_reported":
            ev_status = "uncertain"
            notes.append(f"[Paper text truncated at {max_chars} chars; absence in truncated tail "
                         "cannot be ruled out -> uncertain]")
        if suspect and ev_status == "not_reported":
            ev_status = "uncertain"
            notes.append(f"[Suspect parse ({parse_flag}); absence of evidence not trusted -> uncertain]")

        records.append({
            "anthology_id": paper["anthology_id"],
            "year": year,
            "track": paper["track"],
            "item_id": iid,
            "policy_applies": pol_applies,
            "practice_applies": prac_applies,
            "evidence_status": ev_status,
            "derived_compliance": derive_compliance(pol_applies, prac_applies, ev_status),
            "evidence_quote": quote,
            "quote_verified_in_text": quote_ok,
            "text_truncated": truncated,
            "parse_flag": parse_flag,
            "location": loc,
            "justification": " ".join([just, *notes]).strip(),
            "evaluator": model,
        })
    return records

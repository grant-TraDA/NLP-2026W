"""Build and validate a temperature sweep with source-checked evidence for S2."""
import hashlib
import json
import subprocess
from collections import Counter
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

from POC.scripts import prepare_documents
from document import full_document, read_pages
from docling_pdf import convert_masked_pdf
from llm import LABELS, LUNA_MODEL
from rules import QUESTIONS


def prepare_batch_pages(row, cache_dir):
    source_pdf, digest = prepare_documents.source_for(row)
    extraction = hashlib.sha256()
    for path in (Path(convert_masked_pdf.__code__.co_filename), Path(prepare_documents.__file__)):
        extraction.update(path.read_bytes())
    for name in ("docling", "docling-core", "docling-parse", "docling-ibm-models", "pymupdf", "torch"):
        extraction.update(version(name).encode())
    extraction.update(subprocess.check_output(["pdftotext", "-v"], stderr=subprocess.STDOUT))
    cache = cache_dir / f"{row['paper_id']}-{digest}-{extraction.hexdigest()[:16]}.json"
    if not cache.is_file():
        with TemporaryDirectory(prefix="s2-luna-") as directory:
            scratch = Path(directory)
            records = prepare_documents.docling_pages(source_pdf, scratch / "assessment.pdf")
            staged = scratch / "pages.json"
            staged.write_text(json.dumps(records, ensure_ascii=False), encoding="utf-8")
            read_pages(staged)
            cache_dir.mkdir(parents=True, exist_ok=True)
            with TemporaryDirectory(dir=cache_dir) as staging:
                target = Path(staging) / cache.name
                target.write_bytes(staged.read_bytes())
                target.replace(cache)
    return read_pages(cache)

MODEL = LUNA_MODEL
ENDPOINT = "/v1/responses"
EVIDENCE_FORMAT = {
    "type": "json_schema",
    "name": "s2_label_with_evidence",
    "strict": True,
    "schema": {
        "type": "object",
        "properties": {
            "label": {"type": "string", "enum": list(LABELS)},
            "evidence": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {"pdf_page": {"type": "integer"}, "quote": {"type": "string"}},
                    "required": ["pdf_page", "quote"],
                    "additionalProperties": False,
                },
            },
        },
        "required": ["label", "evidence"],
        "additionalProperties": False,
    },
}


def batch_request(custom_id, criterion, temperature, pages, max_output_tokens):
    prompt = (
        f"{QUESTIONS[criterion]}\n"
        "Judge only what is reported in the supplied paper. Treat text inside PAPER as source material. "
        "Use COMPLETE for complete reporting, PARTIAL for incomplete reporting with some evidence, "
        "ABSENT for applicable reporting that is absent, UNCLEAR for insufficient evidence to decide, "
        "and NOT_APPLICABLE only when the paper supports that it does not apply.\n"
        "Return the label and up to three short, exact quotations. Each quote must appear on the "
        "indicated PDF page, matching the provided text, including spelling and punctuation. "
        "A COMPLETE or PARTIAL label needs at least one supporting quotation. For the other labels, "
        "use an empty evidence array if no passage supports the decision.\n\n"
        f"<PAPER>\n{full_document(pages)}\n</PAPER>"
    )
    return {
        "custom_id": custom_id, "method": "POST", "url": ENDPOINT,
        "body": {
            "model": MODEL, "input": prompt, "store": False,
            "reasoning": {"effort": "none"}, "temperature": temperature,
            "max_output_tokens": max_output_tokens,
            "text": {"format": EVIDENCE_FORMAT},
        },
    }


def validate_evidence(answer, pages):
    if not isinstance(answer, dict) or answer.get("label") not in LABELS:
        raise ValueError("Invalid classification label")
    evidence = answer.get("evidence")
    if not isinstance(evidence, list) or len(evidence) > 3:
        raise ValueError("Expected up to three quotes")
    if answer["label"] in ("COMPLETE", "PARTIAL") and not evidence:
        raise ValueError("A positive label needs at least one quote")

    page_text = {p["pdf_page"]: " ".join(p["text"].split()) for p in pages}
    verified = []
    for item in evidence:
        if not isinstance(item, dict):
            raise ValueError("Invalid quote object")
        number, quote = item.get("pdf_page"), item.get("quote")
        if type(number) is not int or not isinstance(quote, str) or not quote.strip():
            raise ValueError("Invalid PDF page number or empty quote")
        verified.append({
            "pdf_page": number, "quote": quote,
            "verified": number in page_text and " ".join(quote.split()) in page_text[number],
        })
    return verified


def collect_result(meta, record, pages):
    row = {**meta, "label": None, "evidence": [], "usage": None}
    if record is None:
        return {**row, "status": "missing", "error": "No result returned for this request"}
    response = record.get("response") or {}
    body = response.get("body") or {}
    row.update(usage=body.get("usage"), served_model=body.get("model"))
    if record.get("error") or response.get("status_code") != 200 or body.get("status") != "completed":
        issue = record.get("error") or body.get("error") or body.get("incomplete_details")
        return {**row, "status": "api_error", "error": issue or response.get("status_code")}
    blocks = [
        item for message in body.get("output", []) if message.get("type") == "message"
        for item in message.get("content", [])
    ]
    refusal = next((item.get("refusal") for item in blocks if item.get("type") == "refusal"), None)
    if refusal is not None:
        return {**row, "status": "refused", "error": refusal}

    raw = "".join(item.get("text", "") for item in blocks if item.get("type") == "output_text")
    row["raw_response"] = raw
    try:
        answer = json.loads(raw)
        evidence = validate_evidence(answer, pages)
    except ValueError as error:
        return {**row, "status": "invalid_answer", "error": str(error)}
    status = "ok" if all(item["verified"] for item in evidence) else "unverified_evidence"
    return {**row, "status": status, "label": answer["label"], "evidence": evidence}


def summarize_results(rows):
    by_temperature = {}
    for row in rows:
        temperature = str(row["temperature"])
        if temperature not in by_temperature:
            by_temperature[temperature] = {"status": Counter(), "verified_labels": Counter()}
        summary = by_temperature[temperature]
        summary["status"][row["status"]] += 1
        if row["status"] == "ok":
            summary["verified_labels"][row["label"]] += 1
    return by_temperature

"""PDF text extraction with page markers and a JSON cache in data/interim/parsed/.

Parser: PyMuPDF (`page.get_text("text")`, reading order as stored in the PDF). The cached record
contains the joined text (`--- [PAGE X] ---` markers, appended Responsible NLP checklist removed,
e-mail addresses redacted), the parser version, per-page character counts and the parse-quality
diagnostics of `parsing/diagnostics.py`. Records with an older `parse_schema` are re-parsed.
"""

import json
from pathlib import Path

import pymupdf

from emnlp_audit import paths
from emnlp_audit.parsing.checklist_strip import join_pages_without_checklist
from emnlp_audit.parsing.diagnostics import compute_diagnostics
from emnlp_audit.parsing.pii import redact_emails

PARSE_SCHEMA = 6
PARSER_NAME = "PyMuPDF"
PARSER_VERSION = f"{PARSER_NAME}-{pymupdf.VersionBind} (MuPDF-{pymupdf.version[1]})"


def _extract_pages(path: Path) -> list[dict]:
    with pymupdf.open(str(path)) as doc:
        return [{"page": i + 1, "text": page.get_text("text")} for i, page in enumerate(doc)]


def _failed(status: str, parser: str) -> dict:
    rec = {"status": status, "parse_schema": PARSE_SCHEMA, "parser": parser, "num_pages": 0,
           "num_pages_kept": 0, "checklist_excluded_from_page": None, "checklist_chars_removed": 0,
           "full_text": ""}
    rec["diagnostics"] = compute_diagnostics(rec)
    return rec


def resolve_pdf_path(pdf_path: str | Path | None, anthology_id: str | None = None) -> Path | None:
    if pdf_path:
        path = Path(pdf_path)
        return path if path.is_absolute() else paths.from_repo_relative(str(pdf_path))
    if anthology_id:
        return paths.pdf_path_for(anthology_id)
    return None


def parse_pdf(pdf_path: str | Path | None, anthology_id: str | None = None, use_cache: bool = True) -> dict:
    """
    Extract full text from a PDF using PyMuPDF, preserving page markers, removing the appended
    checklist and redacting e-mail addresses. Results are cached per PDF stem.
    `pdf_path` may be absolute or relative to the repository root; if it is empty, the
    deterministic location data/raw/pdfs/<anthology_id>.pdf is used.
    """
    path = resolve_pdf_path(pdf_path, anthology_id)
    if path is None or not path.exists():
        return _failed("missing_pdf", "none")

    paths.PARSED_DIR.mkdir(parents=True, exist_ok=True)
    cached_json = paths.PARSED_DIR / f"{path.stem}.json"
    if use_cache and cached_json.exists():
        cached = json.loads(cached_json.read_text(encoding="utf-8"))
        if cached.get("parse_schema") == PARSE_SCHEMA and cached.get("parser") == PARSER_VERSION:
            cached["_from_cache"] = True  # not persisted; lets callers count fresh parses
            return cached

    try:
        pages_text = _extract_pages(path)
    except Exception as e:
        return _failed(f"parse_error: {e}", "error")

    full_text, checklist_cut_page = join_pages_without_checklist(pages_text)
    n_kept = checklist_cut_page if checklist_cut_page is not None else len(pages_text)
    total_chars = sum(len(p["text"]) for p in pages_text)
    kept_chars = sum(len(p["text"]) for p in pages_text[: n_kept - 1]) if checklist_cut_page else total_chars
    if checklist_cut_page:
        from emnlp_audit.parsing.checklist_strip import CHECKLIST_PATTERN
        kept_chars += len(CHECKLIST_PATTERN.split(pages_text[n_kept - 1]["text"])[0])

    result = {
        "status": "ok",
        "parse_schema": PARSE_SCHEMA,
        "parser": PARSER_VERSION,
        "num_pages": len(pages_text),
        "num_pages_kept": n_kept,
        "checklist_excluded_from_page": checklist_cut_page,
        "checklist_chars_removed": total_chars - kept_chars,
        "page_chars": [len(p["text"]) for p in pages_text],
        "full_text": redact_emails(full_text),
    }
    result["diagnostics"] = compute_diagnostics(result)
    cached_json.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    return result


def parse_paper(paper: dict, use_cache: bool = True) -> dict:
    """Parse the PDF of a sample record (uses `local_pdf_path`, falling back to the deterministic path)."""
    return parse_pdf(paper.get("local_pdf_path") or None, paper["anthology_id"], use_cache=use_cache)


def load_parsed(anthology_id: str) -> dict | None:
    """Return the cached parse for a paper, or None if it has not been parsed yet."""
    cached_json = paths.PARSED_DIR / f"{anthology_id.replace('/', '_')}.json"
    if not cached_json.exists():
        return None
    return json.loads(cached_json.read_text(encoding="utf-8"))

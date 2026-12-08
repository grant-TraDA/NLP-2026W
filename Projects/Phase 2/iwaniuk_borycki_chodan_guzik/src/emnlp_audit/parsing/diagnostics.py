"""Parse-quality diagnostics and the rule-based `parse_flag` (detects silent parse failures).

All diagnostics are computed on the text the evaluators see (after checklist removal and e-mail
redaction), with the inserted `--- [PAGE X] ---` markers removed.

Flags, checked in this priority order (the first that fires is `parse_flag`; all that fire are
listed in `parse_warnings`):

| flag                 | condition (thresholds are the constants below)                                  |
|----------------------|----------------------------------------------------------------------------------|
| `failed`             | parser error, missing PDF, or 0 extracted characters                             |
| `suspect_low_text`   | chars < MIN_CHARS (8,000) or chars/page < MIN_CHARS_PER_PAGE (1,500)            |
| `suspect_garbled`    | U+FFFD share > MAX_REPLACEMENT_FRAC (0.1 %) or non-alphanumeric share of the     |
|                      | non-space characters > MAX_NON_ALNUM_FRAC (25 %) or word-like token share        |
|                      | < MIN_WORDLIKE_FRAC (50 %) or English stop-word share of tokens                  |
|                      | < MIN_STOPWORD_FRAC (10 %; 17-31 % measured on dev_70; garbled ~0 %)      |
| `suspect_partial`    | >= MIN_NEAR_EMPTY_PAGES (3) pages with < 100 chars AND they are >= 15 % of the   |
|                      | kept pages (text of whole pages lost, e.g. outlined fonts or image-only pages)   |
| `missing_references` | no `References`/`Bibliography` heading line                                     |
| `missing_abstract`   | no `Abstract` heading in the first two pages                                     |
| `ok`                 | none of the above                                                                |

`PARSE_SUSPECT_FLAGS` (failed, suspect_low_text, suspect_garbled, suspect_partial, missing_references) mark texts
whose *absence* of evidence cannot be trusted: every evaluator turns `not_reported` into `uncertain`
for such papers (positive evidence that was found is kept). `missing_references` is included because
an undetected References heading usually means the extraction lost or reordered the end of the paper
(where Limitations, Ethics and the appendices are). `missing_abstract` is informational only. One or two near-empty pages (a full-page figure) are
normal and do not trigger `suspect_partial`.
"""

import re
import unicodedata

NEAR_EMPTY_PAGE_CHARS = 100
MIN_NEAR_EMPTY_PAGES = 3
MIN_NEAR_EMPTY_SHARE = 0.15
MIN_CHARS = 8_000
MIN_CHARS_PER_PAGE = 1_500
MAX_REPLACEMENT_FRAC = 0.001
MAX_NON_ALNUM_FRAC = 0.25
MIN_WORDLIKE_FRAC = 0.50
MIN_STOPWORD_FRAC = 0.10
STOPWORDS = frozenset(
    "the of and to in a is that for we on with as are by this be an from our which it at not or can "
    "these each than their more also has have was were both its such using used".split()
)

PARSE_FLAGS = ["failed", "suspect_low_text", "suspect_garbled", "suspect_partial", "missing_references",
               "missing_abstract", "ok"]
PARSE_SUSPECT_FLAGS = {"failed", "suspect_low_text", "suspect_garbled", "suspect_partial", "missing_references"}

PAGE_MARKER = re.compile(r"\n?--- \[PAGE (\d+)\] ---\n?")
ABSTRACT_RE = re.compile(r"(?im)^\s*abstract\b")
REFERENCES_RE = re.compile(r"(?im)^\s*(?:\d{1,2}\.?\s*)?(?:references|bibliography|reference)\s*$")
LIMITATIONS_RE = re.compile(r"(?im)^\s*(?:\d{1,2}(?:\.\d{1,2})?\.?\s+)?limitations?(?:\s+(?:and|&)\s+[^\n]{1,40})?\s*:?\s*$")
# A numbered heading on one line ("3.1 Experimental Setup") or the number alone followed by the title
# on the next line (PyMuPDF often splits them).
NUMBERED_HEADING_RE = re.compile(
    r"(?m)^\s*(\d{1,2}(?:\.\d{1,2}){0,2})\.?(?:\s+|\s*\n\s*)([A-Z][A-Za-z][^\n]{0,70})$"
)
UNNUMBERED_HEADINGS = re.compile(
    r"(?im)^\s*(abstract|introduction|related work|background|conclusions?|discussion|limitations|"
    r"ethics statement|ethical considerations|broader impact|acknowledge?ments?|references|appendix|appendices)\s*$"
)
APPENDIX_RE = re.compile(
    r"(?m)^\s*(?:appendix|appendices|supplementary material|supplemental material)\b|"
    r"^\s*A(?:\.1)?\s*\n?\s*[A-Z][A-Za-z][^\n]{2,70}$",
    re.I,
)
WORDLIKE_RE = re.compile(r"^[^\W\d_]{2,}[.,;:!?)\]'\"]*$")


def strip_page_markers(text: str) -> str:
    return PAGE_MARKER.sub("\n", text)


def _first_pages(text: str, n: int) -> str:
    m = re.search(rf"--- \[PAGE {n + 1}\] ---", text)
    return text[: m.start()] if m else text


def count_section_headings(text: str) -> int:
    found = set()
    for m in NUMBERED_HEADING_RE.finditer(text):
        num, title = m.group(1), m.group(2).strip()
        if len(title.split()) <= 10 and not title.endswith("."):
            found.add((num, title.lower()))
    for m in UNNUMBERED_HEADINGS.finditer(text):
        found.add(("", m.group(1).lower()))
    return len(found)


def compute_diagnostics(parsed: dict) -> dict:
    """Return per-paper diagnostics + parse_flag for a parse record from `pdf_parser.parse_pdf`."""
    raw = parsed.get("full_text", "") or ""
    text = strip_page_markers(raw)
    status = parsed.get("status", "missing")
    n_pages_pdf = parsed.get("num_pages") or 0
    n_pages_kept = parsed.get("num_pages_kept") or n_pages_pdf
    chars = len(text.strip())
    non_space = [c for c in text if not c.isspace()]
    n_non_space = len(non_space) or 1
    tokens = text.split()
    n_tokens = len(tokens) or 1
    replacement = text.count("�")
    non_alnum = sum(1 for c in non_space if not unicodedata.category(c).startswith(("L", "N")))
    wordlike = sum(1 for t in tokens if WORDLIKE_RE.match(t))
    stop = sum(1 for t in tokens if t.lower().strip(".,;:()[]") in STOPWORDS)

    ref_match = None
    for ref_match in REFERENCES_RE.finditer(text):
        pass  # keep the last References heading (the bibliography, not a mention in the TOC)
    after_refs = text[ref_match.end():] if ref_match else ""

    d = {
        "parse_status": status,
        "parser": parsed.get("parser", ""),
        "pages_pdf": n_pages_pdf,
        "pages_kept": n_pages_kept,
        "chars": chars,
        "words": len(tokens),
        "chars_per_page": round(chars / n_pages_kept, 1) if n_pages_kept else 0.0,
        "n_near_empty_pages": sum(1 for c in (parsed.get("page_chars") or [])[:n_pages_kept]
                                  if c < NEAR_EMPTY_PAGE_CHARS),
        "frac_replacement_char": round(replacement / max(chars, 1), 6),
        "frac_non_alnum": round(non_alnum / n_non_space, 4),
        "frac_wordlike_tokens": round(wordlike / n_tokens, 4) if tokens else 0.0,
        "frac_stopword_tokens": round(stop / n_tokens, 4) if tokens else 0.0,
        "has_abstract": bool(ABSTRACT_RE.search(strip_page_markers(_first_pages(raw, 2)))),
        "has_references": bool(ref_match),
        "n_section_headings": count_section_headings(text),
        "has_limitations_heading": bool(LIMITATIONS_RE.search(text)),
        "has_appendix": bool(APPENDIX_RE.search(after_refs)) if after_refs else False,
        "checklist_stripped": parsed.get("checklist_excluded_from_page") is not None,
        "checklist_start_page": parsed.get("checklist_excluded_from_page"),
        "checklist_chars_removed": parsed.get("checklist_chars_removed", 0),
    }

    warnings = []
    if status != "ok" or chars == 0:
        warnings.append("failed")
    else:
        if chars < MIN_CHARS or d["chars_per_page"] < MIN_CHARS_PER_PAGE:
            warnings.append("suspect_low_text")
        if (d["frac_replacement_char"] > MAX_REPLACEMENT_FRAC or d["frac_non_alnum"] > MAX_NON_ALNUM_FRAC
                or d["frac_wordlike_tokens"] < MIN_WORDLIKE_FRAC or d["frac_stopword_tokens"] < MIN_STOPWORD_FRAC):
            warnings.append("suspect_garbled")
        if (d["n_near_empty_pages"] >= MIN_NEAR_EMPTY_PAGES
                and d["n_near_empty_pages"] >= MIN_NEAR_EMPTY_SHARE * max(n_pages_kept, 1)):
            warnings.append("suspect_partial")
        if not d["has_references"]:
            warnings.append("missing_references")
        if not d["has_abstract"]:
            warnings.append("missing_abstract")
    d["parse_warnings"] = ";".join(warnings)
    d["parse_flag"] = next((f for f in PARSE_FLAGS if f in warnings), "ok")
    d["parse_suspect"] = d["parse_flag"] in PARSE_SUSPECT_FLAGS
    return d


def is_parse_suspect(parsed: dict | None) -> bool:
    """True when absence of evidence in this parse cannot be trusted (see module docstring)."""
    if not parsed:
        return True
    diag = parsed.get("diagnostics") or compute_diagnostics(parsed)
    return diag["parse_flag"] in PARSE_SUSPECT_FLAGS


def parse_flag_of(parsed: dict | None) -> str:
    if not parsed:
        return "failed"
    return (parsed.get("diagnostics") or compute_diagnostics(parsed))["parse_flag"]

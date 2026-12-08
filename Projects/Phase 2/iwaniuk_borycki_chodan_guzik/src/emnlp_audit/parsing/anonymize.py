"""Anonymised LLM input (guards against parametric memory of older, published papers).

Exact redaction rule, applied to the cached parse text (which already has e-mails redacted) when
`anonymize = true` (default for new LLM runs, see config/llm.toml):

1. **First-page header block.** Within page 1 (text between `--- [PAGE 1] ---` and the next page
   marker), everything before the first line that starts with the word ``Abstract``
   (case-insensitive) is replaced by ``[TITLE, AUTHORS AND AFFILIATIONS REDACTED]``.
   If page 1 has no such line, the cut point is the first line that is an Introduction heading
   (``1 Introduction``, ``1. Introduction`` or ``Introduction``). If neither exists, the first
   ``FALLBACK_HEADER_LINES`` (15) non-empty lines of page 1 are redacted. The method used is
   recorded (`header_method`).
2. **Proceedings footer.** On page 1, the ACL footer from ``Proceedings of the`` or ``Findings of the
   Association for Computational Linguistics`` up to ``<year> Association for Computational
   Linguistics`` (which carries the page range of the paper in the proceedings) is replaced by
   ``[PROCEEDINGS FOOTER REDACTED]``.
3. **Remaining mentions.** Anywhere in the text, case-insensitive whole-string matches (whitespace
   tolerant) of each author's full name from the manifest are replaced by ``[AUTHOR]``, of the
   paper title by ``[TITLE]`` and of the anthology id by ``[ID]``. This also hits page-1
   affiliation footnotes that name authors and self-citations in the reference list.
4. **Prompt metadata.** The `{anthology_id}` and `{title}` fields of the prompt are replaced by
   ``[REDACTED]``. Year and track stay (policy applicability is computed in code, not by the LLM,
   but the year is part of the frozen v2 prompt).

Not removed (known limitations): affiliations or acknowledgements that do not name an author,
project/repository names in URLs (needed for I5/A1 evidence), running page numbers, and the
paper's content itself - a model may still recognise a well-known paper from its text.
"""

import re

HEADER_PLACEHOLDER = "[TITLE, AUTHORS AND AFFILIATIONS REDACTED]"
FOOTER_PLACEHOLDER = "[PROCEEDINGS FOOTER REDACTED]"
METADATA_PLACEHOLDER = "[REDACTED]"
FALLBACK_HEADER_LINES = 15

PAGE1_RE = re.compile(r"--- \[PAGE 1\] ---\n?")
NEXT_PAGE_RE = re.compile(r"--- \[PAGE 2\] ---")
ABSTRACT_LINE_RE = re.compile(r"(?im)^[ \t]*abstract\b")
INTRO_LINE_RE = re.compile(r"(?im)^[ \t]*(?:1\.?[ \t]*\n?[ \t]*)?introduction[ \t]*$")
FOOTER_RE = re.compile(
    r"(?:Proceedings\s+of\s+the|Findings\s+of\s+the\s+Association\s+for\s+Computational\s+Linguistics)"
    r"[\s\S]{0,400}?\d{4}\s+Association\s+for\s+Computational\s+Linguistics",
    re.I,
)


def _flexible(s: str) -> re.Pattern | None:
    words = [re.escape(w) for w in s.split()]
    if not words:
        return None
    return re.compile(r"(?<!\w)" + r"[\s\-]*".join(words) + r"(?!\w)", re.I)


def redact_header(page1: str) -> tuple[str, str, int]:
    """Return (redacted page-1 text, method, number of characters removed)."""
    m = ABSTRACT_LINE_RE.search(page1)
    method = "abstract_heading"
    if not m:
        m = INTRO_LINE_RE.search(page1)
        method = "introduction_heading"
    if m:
        cut = m.start()
    else:
        method = "fallback_first_lines"
        lines, count, cut = page1.splitlines(keepends=True), 0, 0
        for line in lines:
            cut += len(line)
            if line.strip():
                count += 1
            if count >= FALLBACK_HEADER_LINES:
                break
    return f"{HEADER_PLACEHOLDER}\n" + page1[cut:], method, cut


def anonymize_text(full_text: str, paper: dict) -> tuple[str, dict]:
    """Apply the redaction rule of the module docstring; return (text, info)."""
    info = {"header_method": "no_page1_marker", "header_chars_removed": 0, "footer_redacted": False,
            "author_mentions_redacted": 0, "title_mentions_redacted": 0, "id_mentions_redacted": 0}
    text = full_text
    m1 = PAGE1_RE.search(text)
    if m1:
        start = m1.end()
        m2 = NEXT_PAGE_RE.search(text, start)
        end = m2.start() if m2 else len(text)
        page1 = text[start:end]
        page1, n_footer = FOOTER_RE.subn(FOOTER_PLACEHOLDER, page1)
        info["footer_redacted"] = n_footer > 0
        page1, method, removed = redact_header(page1)
        info["header_method"], info["header_chars_removed"] = method, removed
        text = text[:start] + page1 + text[end:]

    authors = [a.strip() for a in str(paper.get("authors", "")).split(";") if len(a.strip()) > 3]
    for name in sorted(set(authors), key=len, reverse=True):
        pat = _flexible(name)
        if pat:
            text, n = pat.subn("[AUTHOR]", text)
            info["author_mentions_redacted"] += n
    title = str(paper.get("title", "")).strip()
    if len(title) > 10:
        pat = _flexible(title)
        if pat:
            text, n = pat.subn("[TITLE]", text)
            info["title_mentions_redacted"] = n
    aid = str(paper.get("anthology_id", ""))
    if len(aid) >= 8:  # real ids look like 2020.emnlp-main.656
        text, n = re.subn(r"(?<![\w.])" + re.escape(aid) + r"(?![\w])", "[ID]", text)
        info["id_mentions_redacted"] = n
    return text, info


def anonymize_metadata(paper: dict) -> dict:
    """Prompt metadata with identifying fields replaced (year and track kept)."""
    out = dict(paper)
    out["anthology_id"] = METADATA_PLACEHOLDER
    out["title"] = METADATA_PLACEHOLDER
    out["authors"] = METADATA_PLACEHOLDER
    return out

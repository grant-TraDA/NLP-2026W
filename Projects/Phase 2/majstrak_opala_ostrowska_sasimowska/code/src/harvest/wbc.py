"""Głos Wielkopolski in the Wielkopolska Digital Library (dLibra): search, OAI record, PDF text."""
import html
import re
import time

import requests

BASE = "https://www.wbc.poznan.pl"
PAUSE_S = 3.0
HEADERS = {"User-Agent": "four-press-regimes research (NLP course, WUT)"}
RESULT = re.compile(r'href="[^"]*/edition/(\d+)"\s+title="([^"]*)"')


def _get(url, **kw) -> requests.Response:
    r = requests.get(url, headers=HEADERS, timeout=kw.pop("timeout", 90), **kw)
    r.raise_for_status()
    time.sleep(PAUSE_S)
    return r


def find_issue(title: str, date) -> tuple[str, str] | None:
    """(edition id, full title) of the issue of `title` on `date`; edition A preferred."""
    q = f'"{title}. {date:%Y.%m.%d}"'
    r = _get(f"{BASE}/dlibra/results", params={"q": q, "action": "SimpleSearchAction",
                                                 "type": "-6", "p": "0"})
    if not r.encoding or r.encoding.lower() == "iso-8859-1":
        r.encoding = r.apparent_encoding
    hits = [(e, html.unescape(t)) for e, t in RESULT.findall(r.text)]
    prefix = f"{title}. {date:%Y.%m.%d}"
    hits = [(e, t) for e, t in hits if t.startswith(prefix)]
    if not hits:
        return None
    hits.sort(key=lambda h: (not h[1].endswith("Wyd.A"), h[1]))
    return hits[0]


def record(edition: str) -> dict:
    """Dublin Core fields of an edition (lists), e.g. identifier, date, rights."""
    r = _get(f"{BASE}/dlibra/oai-pmh-repository.xml",
             params={"verb": "GetRecord", "metadataPrefix": "oai_dc",
                     "identifier": f"oai:www.wbc.poznan.pl:{edition}"})
    r.encoding = "utf-8"
    out = {}
    for tag, value in re.findall(r"<dc:(\w+)[^>]*>(.*?)</dc:\1>", r.text, re.S):
        value = re.sub(r"^<!\[CDATA\[|\]\]>$", "", value.strip())
        out.setdefault(tag, []).append(html.unescape(value))
    return out


def pdf_url(rec: dict) -> str | None:
    for ident in rec.get("identifier", []):
        if ident.lower().endswith(".pdf"):
            return ident.replace("http://", "https://", 1)
    return None


def download(url: str, dest) -> int:
    r = _get(url, timeout=300)
    if not r.headers.get("content-type", "").startswith("application/pdf"):
        raise ValueError(f"not a PDF: {r.headers.get('content-type')}")
    with open(dest, "wb") as f:
        f.write(r.content)
    return len(r.content)


def pdf_lines(path, page: int = 0):
    """Text lines of one PDF page as alto.Line objects (height = line box height).

    A line ending in a hyphen after a letter is marked as hyphenated, so that
    line_headline_candidates joins it with the next line.
    """
    import fitz  # PyMuPDF

    from src.harvest.alto import Line

    with fitz.open(path) as doc:
        if page >= len(doc):
            return []
        blocks = doc[page].get_text("dict")["blocks"]
    lines = []
    for bi, b in enumerate(blocks):
        for ln in b.get("lines", []):
            text = " ".join(" ".join(s["text"] for s in ln["spans"]).split())
            if not text:
                continue
            hyphen = len(text) > 1 and text.endswith("-") and text[-2].isalpha()
            x0, y0, x1, y1 = ln["bbox"]
            lines.append(Line(bi, text[:-1] if hyphen else text, y1 - y0, x0, y0, x1 - x0,
                              hyphen))
    return lines

"""Wayback Machine home pages: capture lookup (CDX), download and headline candidates."""
import datetime as dt
import re
import time

import requests
from bs4 import BeautifulSoup, UnicodeDammit

from src.harvest.articles import absolute, is_article_url

CDX = "https://web.archive.org/cdx/search/cdx"
PAUSE_S = 4.0  # seconds between requests
HEADERS = {"User-Agent": "four-press-regimes research (NLP course, WUT)"}

HINT = re.compile(r"title|head|lead|main|top|news|teaser|hero|art", re.IGNORECASE)
NAV = re.compile(r"^(więcej|zobacz|czytaj|komentarz|zaloguj|poczta|szukaj|pogoda|"
                 r"horoskop|reklama|regulamin|kontakt|newsletter|prenumerata)\b",
                 re.IGNORECASE)


def snapshot(site: str, date, days: int = 3) -> tuple[str, str] | None:
    """(timestamp, original url) of the first good capture of the home page in
    [date, date + days), or None."""
    start = date.strftime("%Y%m%d")
    end = (date + dt.timedelta(days=days)).strftime("%Y%m%d")
    r = requests.get(CDX, params={"url": f"{site}/", "from": start, "to": end,
                                  "output": "json", "filter": ["statuscode:[23]..",
                                                               "mimetype:text/html"],
                                  "limit": 1, "fl": "timestamp,original"},
                     headers=HEADERS, timeout=90)
    r.raise_for_status()
    time.sleep(PAUSE_S)
    rows = r.json() if r.text.strip() else []
    return (rows[1][0], rows[1][1]) if len(rows) > 1 else None


def fetch(timestamp: str, original: str) -> str:
    """Original HTML of a capture, decoded (old Polish sites use ISO-8859-2)."""
    r = requests.get(f"https://web.archive.org/web/{timestamp}id_/{original}",
                     headers=HEADERS, timeout=120)
    r.raise_for_status()
    time.sleep(PAUSE_S)
    return UnicodeDammit(r.content, ["utf-8", "iso-8859-2", "windows-1250"]).unicode_markup


def _clean(text: str) -> str:
    return " ".join(text.split())


def _href(el) -> str:
    """Link of a headline element: itself, a link inside it, or a link around it."""
    if el.name == "a":
        return el.get("href") or ""
    inner = el.find("a", href=True)
    if inner:
        return inner["href"]
    outer = el.find_parent("a", href=True)
    return outer["href"] if outer else ""


def headline_candidates(html: str, top_k: int = 15, min_words: int = 3,
                        max_chars: int = 200, base_url: str | None = None) -> list[dict]:
    """Likely headlines of a home page, most prominent first.

    Score: heading tag (h1-h3) +2, class/id hinting a headline +1, and earlier on
    the page is better. Navigation, short labels and duplicates are dropped.
    With base_url, only links to articles of the same site are kept (no adverts,
    sections or services) and each candidate gets its article "url". Old pages whose
    links are opaque redirects ("href=df2", Onet 2004-06) have no article links at all;
    they are then kept unfiltered, without urls.
    """
    if base_url:
        found = _candidates(html, top_k, min_words, max_chars, base_url)
        return found or _candidates(html, top_k, min_words, max_chars, None)
    return _candidates(html, top_k, min_words, max_chars, None)


def _candidates(html, top_k, min_words, max_chars, base_url) -> list[dict]:
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style", "noscript", "nav", "footer", "form"]):
        tag.decompose()
    seen, scored = set(), []
    elements = soup.find_all(["h1", "h2", "h3", "a"])
    for pos, el in enumerate(elements):
        text = _clean(el.get_text(" "))
        words = text.split()
        if len(words) < min_words or len(text) > max_chars or NAV.search(text):
            continue
        if sum(c.isalpha() for c in text) < 0.6 * len(text):
            continue  # dates, scores, prices
        url = ""
        if base_url:
            url = absolute(_href(el), base_url)
            if not is_article_url(url, base_url):
                continue
        key = text.casefold()
        if key in seen:
            continue
        seen.add(key)
        attrs = " ".join([*(el.get("class") or []), el.get("id") or ""])
        parent = el.parent
        if parent is not None:
            attrs += " " + " ".join([*(parent.get("class") or []), parent.get("id") or ""])
        heading = el.name in ("h1", "h2", "h3") or (parent is not None and parent.name in ("h1", "h2", "h3"))
        score = 2 * heading + bool(HINT.search(attrs)) + (1 - pos / max(len(elements), 1))
        scored.append({"text": text, "score": round(score, 3), "tag": el.name, "url": url})
    scored.sort(key=lambda d: -d["score"])
    return scored[:top_k]

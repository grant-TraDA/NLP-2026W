"""Links of news home pages from the GDELT Global Frontpage Graph (hourly, since 2018)."""
import gzip
import re

import requests

from src.harvest.articles import is_article_url

URL = "https://data.gdeltproject.org/gdeltv3/gfg/alpha/{:%Y%m%d%H}0000.LINKS.TXT.gz"
HEADERS = {"User-Agent": "four-press-regimes research (NLP course, WUT)"}

SPONSORED = re.compile(r"sponsorowan|materiał partnera|materiał reklamowy|artykuł partnerski",
                       re.IGNORECASE)
NAV = re.compile(r"^(więcej|zobacz|czytaj|komentarz|zaloguj|poczta|szukaj|pogoda|horoskop|"
                 r"reklama|regulamin|kontakt|newsletter|prenumerat|program tv|subskryb|"
                 r"kalkulator|logo)\b", re.IGNORECASE)
MOJIBAKE = re.compile(r"[³¹¿¶æñêœŸ±¬£¥¦¯]")


def fix_mojibake(text: str) -> str:
    """Repair ISO-8859-2 text that was read as Latin-1 ("firmê" -> "firmę")."""
    if not MOJIBAKE.search(text):
        return text
    try:
        return text.encode("latin-1").decode("iso-8859-2")
    except (UnicodeEncodeError, UnicodeDecodeError):
        return text


def clean_link_text(text: str) -> str:
    """Drop page furniture glued to link texts: a leading counter ("16 Kiedy...")
    and a trailing video length ("...na granicy00:39")."""
    text = re.sub(r"^\d{1,2}/\d{1,2}/\d{4}\s*", "", text)          # "11/21/2022Michniewicz"
    text = re.sub(r"^\d{1,2}:\d{2}\s*", "", text)                    # "13:10 Ojciec Dudy"
    text = re.sub(r"^\d{1,3}\s+(?=[A-ZŁŚŻŹĆŃÓĘĄ\"„])", "", text)
    text = re.sub(r"^Wideo\s*(?=[A-ZŁŚŻŹĆŃÓĘĄ])", "", text)
    # A label in capitals glued to the title: "PILNETak się pisze historię!"
    text = re.sub(r"^(PILNE|NA ŻYWO|TYLKO U NAS|WIDEO|ZDJĘCIA|RELACJA|OPINIA|WYWIAD)\s*(?=[A-ZŁŚŻŹĆŃÓ\"„])",
                  "", text)
    # An author name glued to the title: "Żaneta GotowalskaZaczynał w kryminale..."
    text = re.sub(r"^[A-ZŁŚŻŹĆ][a-ząćęłńóśźż]+ [A-ZŁŚŻŹĆ][a-ząćęłńóśźż]+(?=[A-ZŁŚŻŹĆŃÓ][a-ząćęłńóśźż])",
                  "", text)
    text = re.sub(r"\s+[-|–]\s+[\w .]*\.(pl|com|eu)$", "", text, flags=re.IGNORECASE)  # "... - PolsatNews.pl"
    text = re.sub(r"^.{0,60}?\b\d+\s+(minut|godzin\w*|dni)\s+temu\s+", "", text)  # "... NEWSWEEK 17 godzin temu"
    text = re.sub(r"^[^|]{2,30}\s\|\s+", "", text)                                 # "Upały | Styl życia..."
    text = re.sub(r"\s*TVN24 Biznes$", "", text)
    text = re.sub(r"\s*\d{1,2}:\d{2}$", "", text)
    text = re.sub(r"(\s+\d+){1,2}$", "", text)                       # "... 145 540" (comment counters)
    return text.strip()


def is_headline(text: str, min_words: int = 4, max_chars: int = 200) -> bool:
    words = text.split()
    return (len(words) >= min_words and len(text) <= max_chars and not NAV.search(text)
            and not SPONSORED.search(text)
            and sum(c.isalpha() for c in text) >= 0.6 * len(text))


def stream_links(hour, sites: set[str]):
    """Yield (site, link_id, text, url) for links on the given home pages in one hourly file."""
    r = requests.get(URL.format(hour), stream=True, timeout=300, headers=HEADERS)
    r.raise_for_status()
    r.raw.decode_content = True  # undo the transport (brotli) layer; gzip stays
    with gzip.GzipFile(fileobj=r.raw) as g:
        for raw in g:
            cols = raw.decode("utf-8", "replace").rstrip("\n").split("\t")
            if len(cols) >= 6 and cols[1] in sites:
                try:
                    link_id = int(cols[2])
                except ValueError:
                    continue
                yield (cols[1], link_id, clean_link_text(fix_mojibake(" ".join(cols[5].split()))),
                       cols[4])


def headlines_by_site(links, top_k: int = 15, articles_only: bool = False) -> dict[str, list[tuple]]:
    """First `top_k` headline-like, distinct link texts per home page, in page order.

    links: (site, link_id, text[, url]); with articles_only, a link must point to an
    article of the same portal (drops adverts, sections and services).
    """
    out: dict[str, list[tuple]] = {}
    seen: dict[str, set] = {}
    for site, link_id, text, *url in sorted(links, key=lambda x: (x[0], x[1])):
        if not is_headline(text):
            continue
        if articles_only and not (url and is_article_url(url[0], site)):
            continue
        key = text.casefold()
        if key in seen.setdefault(site, set()) or len(out.get(site, [])) >= top_k:
            continue
        seen[site].add(key)
        out.setdefault(site, []).append((link_id, text, *url))
    return out

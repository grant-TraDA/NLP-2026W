"""Client for the Polona search API (polona.pl/api/search-service)."""
import time

import requests

SEARCH_URL = "https://polona.pl/api/search-service/search/simple"
NEWSPAPERS = {"keywordFilters": {"category": ["Czasopisma"]}}
PAUSE_S = 3.0  # seconds between requests


def _field(hit: dict, group: str, name: str):
    values = hit.get(group, {}).get(name, {}).get("values") or []
    return values[0] if values else None


def _attr(hit: dict, name: str):
    a = hit.get("attributes", {}).get(name) or {}
    for key in ("stringValue", "boolValue", "longValue", "stringArrValues"):
        if a.get(key) is not None:
            return a[key]
    return None


def parse_hit(hit: dict) -> dict:
    return {
        "object_id": hit.get("objectId"),
        "title": _field(hit, "basicFields", "title"),
        "date": _field(hit, "hiddenFields", "date"),
        "license": _attr(hit, "licenseName"),
        "has_ocr_alto": _attr(hit, "hasOcrAlto"),
        "institution": _attr(hit, "instanceName"),
    }


def search(query: str, page: int = 0, page_size: int = 50) -> tuple[int, list[dict]]:
    """Search newspaper issues; returns (total hits, parsed hits on this page).

    Retries with a growing pause, since Polona times out under many quick requests.
    """
    for attempt in range(4):
        try:
            r = requests.post(
                SEARCH_URL,
                params={"query": query, "page": page, "pageSize": page_size,
                        "sort": "RELEVANCE"},
                json=NEWSPAPERS,
                timeout=30,
            )
            r.raise_for_status()
            break
        except requests.RequestException:
            if attempt == 3:
                raise
            time.sleep(30 * (attempt + 1))
    time.sleep(PAUSE_S)
    data = r.json()
    return data.get("totalElements", 0), [parse_hit(h) for h in data.get("hits", [])]


ALTO_URL = "https://polona.pl/api/search-service/download/library-objects/{}/ocr_alto"
PUBLIC_DOMAIN = "Domena Publiczna"


def download_alto(object_id: str, dest) -> int:
    """Save the issue's ALTO zip (pages/page0.xml = front page); returns its size in bytes."""
    r = requests.get(ALTO_URL.format(object_id), timeout=120)
    r.raise_for_status()
    if not r.headers.get("content-type", "").startswith("application/zip"):
        raise ValueError(f"not a zip: {r.headers.get('content-type')}")
    with open(dest, "wb") as f:
        f.write(r.content)
    time.sleep(PAUSE_S)
    return len(r.content)


MONTHS_GEN = ["stycznia", "lutego", "marca", "kwietnia", "maja", "czerwca", "lipca",
               "sierpnia", "września", "października", "listopada", "grudnia"]


def issues_on_date(title: str, date) -> list[dict]:
    """Issues of `title` dated exactly `date`.

    Issue titles look like "Kurjer Warszawski R.105, nr 141 (21 maja 1925)", so the
    Polish date in the query ranks the right issue first; the date is then checked
    exactly on hiddenFields.date.
    """
    query = f"{title} {date.day} {MONTHS_GEN[date.month - 1]} {date.year}"
    _, hits = search(query, page_size=50)
    return [h for h in hits if h["date"] == date.isoformat()
            and title.lower() in (h["title"] or "").lower()]

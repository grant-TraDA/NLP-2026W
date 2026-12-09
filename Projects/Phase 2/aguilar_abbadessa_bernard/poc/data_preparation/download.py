"""Download PDFs from the ACL Anthology into a local cache (idempotent)."""
from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests

from .config import PDF_DIR, USER_AGENT


def fetch_pdf(anthology_id: str, url: str, retries: int = 3) -> Path | None:
    PDF_DIR.mkdir(parents=True, exist_ok=True)
    path = PDF_DIR / f"{anthology_id}.pdf"
    if path.exists() and path.stat().st_size > 1000:
        return path
    for attempt in range(retries):
        try:
            r = requests.get(url, headers={"User-Agent": USER_AGENT}, timeout=60)
            if r.status_code == 200 and r.content[:4] == b"%PDF":
                path.write_bytes(r.content)
                return path
        except requests.RequestException:
            pass
        time.sleep(2 * (attempt + 1))
    return None


def fetch_all(papers, workers: int = 4, progress=None) -> dict:
    """Download every paper, returning {anthology_id: path or None}.

    `progress`, if given, is called as progress(done, total) every 100 papers
    and at the end.
    """
    paths = {}
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futures = {ex.submit(fetch_pdf, p.anthology_id, p.pdf_url): p for p in papers}
        for done, fut in enumerate(as_completed(futures), 1):
            p = futures[fut]
            paths[p.anthology_id] = fut.result()
            if progress and (done % 100 == 0 or done == len(papers)):
                progress(done, len(papers))
    return paths

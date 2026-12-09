"""PDF -> text. `Extractor` is the plug-in point (pypdf now, Docling in Phase 2)."""
from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

from .config import TEXT_DIR

logging.getLogger("pypdf").setLevel(logging.ERROR)


@dataclass
class Document:
    text: str                 # full text, pages joined with "\n\f\n"
    n_pages: int
    link_uris: list[str] = field(default_factory=list)  # PDF hyperlink annotations


class Extractor(Protocol):
    name: str

    def extract(self, pdf_path: Path) -> Document: ...


class PypdfExtractor:
    name = "pypdf"

    def extract(self, pdf_path: Path) -> Document:
        from pypdf import PdfReader

        reader = PdfReader(str(pdf_path))
        pages, uris = [], []
        for page in reader.pages:
            pages.append(page.extract_text() or "")
            for annot in page.get("/Annots") or []:
                try:
                    a = annot.get_object().get("/A")
                    if a is not None and a.get("/URI"):
                        uris.append(str(a["/URI"]))
                except Exception:
                    continue
        text = "\n\f\n".join(pages)
        text = _SURROGATES.sub("", text)  # pypdf can emit lone surrogates (bad font maps)
        return Document(text, len(pages), [_SURROGATES.sub("", u) for u in uris])


_SURROGATES = re.compile(r"[\ud800-\udfff]")


class DoclingExtractor:
    """TODO (Phase 2): structured extraction via Docling. Must return a Document
    (e.g. text = Markdown export with '#' headings) so that rules and the LLM
    judge can use real section boundaries instead of heading regexes."""
    name = "docling"

    def extract(self, pdf_path: Path) -> Document:
        raise NotImplementedError("Docling extractor is planned for Phase 2")


EXTRACTORS = {"pypdf": PypdfExtractor, "docling": DoclingExtractor}


def extract_cached(extractor: Extractor, anthology_id: str, pdf_path: Path) -> Document:
    cache_dir = TEXT_DIR / extractor.name
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache = cache_dir / f"{anthology_id}.json"
    if cache.exists():
        d = json.loads(cache.read_text(encoding="utf-8"))
        return Document(d["text"], d["n_pages"], d["link_uris"])
    doc = extractor.extract(pdf_path)
    tmp = cache.with_suffix(".tmp")
    tmp.write_text(json.dumps(doc.__dict__, ensure_ascii=False), encoding="utf-8")
    tmp.replace(cache)  # atomic: no half-written cache on failure
    return doc

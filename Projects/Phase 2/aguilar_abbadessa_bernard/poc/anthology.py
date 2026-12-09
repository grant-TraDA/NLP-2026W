"""Read ACL Anthology XML (cached locally) and draw a stratified random sample."""
from __future__ import annotations

import random
import xml.etree.ElementTree as ET
from dataclasses import dataclass, asdict

import requests

from .data_preparation.config import XML_DIR, ANTHOLOGY_XML_URL, ANTHOLOGY_PDF_URL, USER_AGENT, EDITIONS


@dataclass
class Paper:
    anthology_id: str
    year: int
    track: str      # "main" | "findings"
    volume: str     # e.g. 2024.naacl-long
    title: str

    @property
    def pdf_url(self) -> str:
        return ANTHOLOGY_PDF_URL.format(anthology_id=self.anthology_id)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["pdf_url"] = self.pdf_url
        return d


def _xml_path(name: str):
    XML_DIR.mkdir(parents=True, exist_ok=True)
    path = XML_DIR / f"{name}.xml"
    if not path.exists():
        r = requests.get(ANTHOLOGY_XML_URL.format(name=name),
                         headers={"User-Agent": USER_AGENT}, timeout=60)
        r.raise_for_status()
        path.write_bytes(r.content)
    return path


def load_volume(xml_name: str, volume_id: str, year: int, track: str) -> list[Paper]:
    root = ET.parse(_xml_path(xml_name)).getroot()
    coll = root.get("id")
    for vol in root.findall("volume"):
        if vol.get("id") != volume_id:
            continue
        vol_full = f"{coll}-{volume_id}"
        papers = []
        for p in vol.findall("paper"):
            if p.get("id") == "0":  # frontmatter
                continue
            title_el = p.find("title")
            title = " ".join("".join(title_el.itertext()).split()) if title_el is not None else ""
            papers.append(Paper(f"{vol_full}.{p.get('id')}", year, track, vol_full, title))
        return papers
    raise ValueError(f"volume {volume_id} not found in {xml_name}.xml")


def population(include_findings: bool = False) -> list[Paper]:
    out = []
    for year, tracks in EDITIONS.items():
        for track, vols in tracks.items():
            if track == "findings" and not include_findings:
                continue
            for xml_name, vol in vols:
                out.extend(load_volume(xml_name, vol, year, track))
    return out


def stratified_sample(papers: list[Paper], n_per_stratum: int, seed: int) -> list[Paper]:
    """n papers per (year, track). Inside a stratum, the n are allocated across
    volumes (e.g. long/short) proportionally, largest-remainder rounding.
    Deterministic for a given seed (papers are sorted before sampling). Each
    stratum has its own RNG, so adding Findings does not change the main sample."""
    strata: dict[tuple, dict[str, list[Paper]]] = {}
    for p in sorted(papers, key=lambda p: p.anthology_id):
        strata.setdefault((p.year, p.track), {}).setdefault(p.volume, []).append(p)

    sample = []
    for key in sorted(strata):
        vols = strata[key]
        total = sum(len(v) for v in vols.values())
        n = min(n_per_stratum, total)
        quotas = {v: n * len(ps) / total for v, ps in vols.items()}
        alloc = {v: int(q) for v, q in quotas.items()}
        leftover = n - sum(alloc.values())
        for v in sorted(quotas, key=lambda v: quotas[v] - alloc[v], reverse=True)[:leftover]:
            alloc[v] += 1
        rng = random.Random(f"{seed}-{key[0]}-{key[1]}")  # str seeds are deterministic
        for v in sorted(vols):
            sample.extend(rng.sample(vols[v], alloc[v]))
    return sample

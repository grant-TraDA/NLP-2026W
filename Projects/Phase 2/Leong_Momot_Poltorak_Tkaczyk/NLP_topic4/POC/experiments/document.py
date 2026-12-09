"""Load masked paper text and preserve traceable passage boundaries."""
import csv
import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path

POC_ROOT = Path(__file__).resolve().parents[1]
PILOT_MANIFEST = POC_ROOT / "data/manifest.csv"
PILOT_CACHE = POC_ROOT / "data/assessment"
SCOPE = "masked_pdf_with_embedded_appendices"
PILOT_ROLES = {"development", "development_H", "pilot"}
ID_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*")
NUMBER = r"(?:\d+(?:\.\d+)*\.?\s+)?"
HEADINGS = re.compile(
    rf"{NUMBER}(?P<name>Abstract|Introduction|Related Work|Background|Methods?|Methodology|"
    r"Experiments?|Experimental (?:Setup|Settings)|Implementation Details|Training Details|"
    r"Evaluation|Results|Discussion|Conclusion[s]?|Limitations?|Ethics Statement|"
    r"Acknowledg[e]?ments|References|Bibliography|(?:Appendix|Supplementary Material)(?:\s+.{1,90})?)",
    re.I,
)
LETTERED_APPENDIX = re.compile(r"[A-Z](?:\.\d+)*\.?\s+[A-Z][\w /:()&-]{2,75}")
LIMITATION_HEADINGS = re.compile(
    rf"{NUMBER}(?P<name>(?:\w+[ &:/-]+){{0,8}}"
    r"(?:limitations?|weakness(?:es)?|strengths?|discussion|conclusions?|future work)"
    r"(?:[ &:/-]+[\w-]+){0,8})[ :]*",
    re.I,
)


@dataclass(frozen=True)
class Paper:
    paper_id: str
    sample_role: str
    cache_path: Path


@dataclass(frozen=True)
class Passage:
    passage_id: str
    page: int
    start: int
    end: int
    section: str
    kind: str
    text: str

    @property
    def normalized(self):
        return " ".join(self.text.split())


def _rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def load_manifest(path, cache_root, roles=()):
    known_pilot = {row["paper_id"] for row in _rows(PILOT_MANIFEST)}
    papers = {}
    for row in _rows(path):
        paper_id = row.get("paper_id", "").strip()
        role = row.get("sample_role", "").strip()
        if not ID_PATTERN.fullmatch(paper_id) or not role:
            raise ValueError(f"{path}: every row needs a valid paper_id and sample_role")
        if paper_id in papers:
            raise ValueError(f"{path}: duplicate paper_id {paper_id}")
        if paper_id in known_pilot and role not in PILOT_ROLES:
            raise ValueError(f"{paper_id} is a known development paper and cannot be held out")
        custom_path = row.get("pages_file", "").strip()
        cache_path = path.parent / custom_path if custom_path else cache_root / paper_id / "pages.json"
        papers[paper_id] = Paper(paper_id, role, cache_path)
    selected = [paper for paper in papers.values() if not roles or paper.sample_role in roles]
    if not selected:
        raise ValueError(f"{path}: no papers match the role filter")
    return selected


def unmasked_pages(pages):
    return [page for page in pages if not page.get("checklist_masked", False)]


def read_pages(path):
    payload = path.read_bytes()
    pages = json.loads(payload)
    if not isinstance(pages, list) or not pages:
        raise ValueError(f"{path}: expected a nonempty page list")
    for number, page in enumerate(pages, 1):
        if (page["pdf_page"] != number or type(page["checklist_masked"]) is not bool
                or not isinstance(page["text"], str)):
            raise ValueError(f"{path}: invalid PDF page record at position {number}")
    usable = unmasked_pages(pages)
    if not any(page["text"].strip() for page in usable):
        raise ValueError(f"{path}: no extractable unmasked text")
    return usable, hashlib.sha256(payload).hexdigest()


def document_blocks(pages, *, limitation_headings=False):
    """Yield page-local blocks delimited by section headings."""
    section, kind = "Front matter", "body"
    for page in pages:
        number, raw = page["pdf_page"], page["text"]
        start = 0

        def block(first, last, block_kind):
            return Passage(f"p{number}:{first}-{last}", number, first, last, section, block_kind,
                           raw[first:last])

        for line in re.finditer(r"[^\n]+", raw):
            heading = re.sub(r"^#{1,6}[ \t]+", "", line.group().strip())
            match = HEADINGS.fullmatch(heading)
            if not match and limitation_headings:
                # Require a numbered title or an unnumbered title starting with a section keyword.
                extended = LIMITATION_HEADINGS.fullmatch(heading)
                if extended and (heading[0].isdigit() or re.match(
                    r"(?:limitations?|weakness(?:es)?|strengths?|discussion|conclusions?|future work)\b",
                    heading, re.I,
                )):
                    match = extended
            lettered = kind in {"references", "appendix"} and LETTERED_APPENDIX.fullmatch(heading)
            if not (match or lettered):
                continue
            if start < line.start():
                yield block(start, line.start(), kind)
            section = match["name"] if match else heading
            name = section.casefold()
            if name in {"references", "bibliography"}:
                kind = "references"
            elif lettered or name.startswith(("appendix", "supplementary material")):
                kind = "appendix"
            elif kind == "references":
                kind = "body"
            yield block(*line.span(), "heading")
            start = line.end()
        if start < len(raw):
            yield block(start, len(raw), kind)


def document_passages(pages, *, stride_words=70):
    if not 1 <= stride_words <= 90:
        raise ValueError("Passage stride must be between 1 and 90 words")
    for block in document_blocks(pages):
        if block.kind == "heading":
            yield block
            continue
        words = list(re.finditer(r"\S+", block.text))
        for index in range(0, len(words), stride_words):
            first = words[index].start()
            last = words[min(index + 89, len(words) - 1)].end()
            start, end = block.start + first, block.start + last
            yield Passage(f"p{block.page}:{start}-{end}", block.page, start, end,
                          block.section, block.kind, block.text[first:last])
            if index + 90 >= len(words):
                break


def full_document(pages):
    return "\n\n".join(f"[PDF page {page['pdf_page']}]\n{page['text']}" for page in pages)

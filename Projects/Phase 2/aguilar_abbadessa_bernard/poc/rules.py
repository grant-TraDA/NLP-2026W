"""Rule-based compliance detectors (baseline).

Each detector returns (score, evidence) with the 0/1/2 scale of the Phase 1
report:  0 = absent, 1 = partially present (inline mention, combined section,
no formal structure), 2 = present (dedicated section / explicit statement).

The exact 0/1/2 operationalisation per dimension is documented in docs/POC.md.
These rules are deliberately simple: they are the baseline the LLM judge
(Phase 2) must beat.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from .data_preparation.extract import Document

# --------------------------------------------------------------------------
# Regions: body / references / appendix
# --------------------------------------------------------------------------
REF_HEAD = re.compile(r"^\s*(?:\d+\.?\s+)?(?:References|Bibliography|REFERENCES)\s*$")
APPENDIX_HEAD = re.compile(
    r"^\s*(?:(?:Appendix|APPENDIX)\b.*|(?:Appendices|Supplementary Material)\s*"
    r"|A(?:\.1)?\.?\s+[A-Z][A-Za-z\-]+(?:\s+[A-Za-z\-&]+){0,8})\s*$")


@dataclass
class Regions:
    body: str
    refs: str
    appendix: str

    @property
    def no_refs(self) -> str:
        return self.body + "\n" + self.appendix


def split_regions(text: str) -> Regions:
    lines = text.split("\n")
    ref_idx = None
    for i, line in enumerate(lines):
        if REF_HEAD.match(line):
            ref_idx = i            # keep the last "References" heading
    if ref_idx is None:
        return Regions(text, "", "")
    app_idx = len(lines)
    for j in range(ref_idx + 1, len(lines)):
        if APPENDIX_HEAD.match(lines[j]):
            app_idx = j
            break
    return Regions("\n".join(lines[:ref_idx]),
                   "\n".join(lines[ref_idx:app_idx]),
                   "\n".join(lines[app_idx:]))


def _snip(text: str, start: int, end: int, pad: int = 70) -> str:
    s = text[max(0, start - pad): end + pad]
    return " ".join(s.split())[:220]


def _sentences(text: str) -> list[str]:
    flat = re.sub(r"-\n(?=[a-z])", "", text)          # de-hyphenate line breaks
    flat = " ".join(flat.split())
    return re.split(r"(?<=[.!?])\s+(?=[A-Z(\[])", flat)


# --------------------------------------------------------------------------
# Headings
# --------------------------------------------------------------------------
NUM_PREFIX = r"(?:(?:\d{1,2}(?:\.\d{1,2})*|[A-Z](?:\.\d{1,2})*)\.?\s+)?"  # "7 ", "A.1 ", "J " (appendix)
HEADING_LINE = re.compile(rf"^\s*{NUM_PREFIX}([A-Z][^.!?;:=]{{2,90}}?)\s*:?\s*$")
LIM_KW = re.compile(r"\blimitations?\b", re.I)
ETH_KW = re.compile(r"\b(?:ethic(?:s|al)?|broader\s+impacts?|societal\s+impacts?|impact\s+statement"
                    r"|potential\s+risks)\b", re.I)
MIXED_KW = re.compile(r"\b(?:conclusions?|discussion|results|analysis|summary|introduction)\b", re.I)


def headings(text: str) -> list[str]:
    out = []
    for line in text.split("\n"):
        m = HEADING_LINE.match(line)
        if m and len(m.group(1).split()) <= 8:
            out.append(m.group(1).strip())
    return out


def _heading_score(heads: list[str], kw: re.Pattern) -> tuple[int, str]:
    best, ev = 0, ""
    for h in heads:
        if not kw.search(h):
            continue
        # the keyword must start the heading or follow "and/&" (avoid
        # "Probing Ethical Behaviour of LLMs"-type section titles)
        first_ok = kw.match(h) is not None
        joined_ok = re.search(rf"(?:and|&)\s+{kw.pattern}", h, re.I) is not None
        if not (first_ok or joined_ok):
            continue
        score = 1 if MIXED_KW.search(h) else 2
        if score > best:
            best, ev = score, f"heading: '{h}'"
    return best, ev


# --------------------------------------------------------------------------
# 1. Limitations
# --------------------------------------------------------------------------
LIM_RUNIN = re.compile(r"^\s*Limitations?\s*[.:]\s+[A-Z]", re.M)
LIM_SENT = re.compile(
    r"\b(?:(?:a|one|the|main|several|some|key|major|primary|other)\s+(?:main\s+|key\s+|major\s+|potential\s+)?"
    r"limitations?\s+of\s+(?:this|our)\s+(?:work|study|approach|method|paper|analysis|framework|model)"
    r"|our\s+(?:work|study|approach|method)\s+has\s+(?:several\s+|some\s+|a\s+few\s+)?limitations?)", re.I)


def detect_limitations(reg: Regions, heads: list[str]) -> tuple[int, str]:
    s, ev = _heading_score(heads, LIM_KW)
    if s == 2:
        return s, ev
    if s == 1:
        return 1, ev
    m = LIM_RUNIN.search(reg.no_refs) or LIM_SENT.search(reg.no_refs)
    if m:
        return 1, "inline: " + _snip(reg.no_refs, m.start(), m.end())
    return 0, ""


# --------------------------------------------------------------------------
# 2. Ethics / Broader impact
# --------------------------------------------------------------------------
ETH_RUNIN = re.compile(r"^\s*(?:Ethic(?:s|al)(?:\s+(?:Statement|Considerations?))?|Broader\s+Impacts?)\s*[.:]\s+[A-Z]", re.M)
ETH_SENT = re.compile(
    r"\b(?:IRB|institutional\s+review\s+board|ethics?\s+(?:review\s+)?(?:board|committee)|ethical\s+approval"
    r"|informed\s+consent|we\s+do\s+not\s+(?:foresee|anticipate|see)\s+any\s+(?:\w+\s+){0,2}(?:ethical|risks?|concerns?|harms?))\b",
    re.I)


def detect_ethics(reg: Regions, heads: list[str]) -> tuple[int, str]:
    s, ev = _heading_score(heads, ETH_KW)
    if s:
        return s, ev
    m = ETH_RUNIN.search(reg.no_refs) or ETH_SENT.search(reg.no_refs)
    if m:
        return 1, "inline: " + _snip(reg.no_refs, m.start(), m.end())
    return 0, ""


# --------------------------------------------------------------------------
# 3. Code / data availability
# --------------------------------------------------------------------------
REPO = re.compile(
    r"(?:https?://)?(?:www\.)?(?:github\.com|gitlab\.com|huggingface\.co|bitbucket\.org|zenodo\.org"
    r"|osf\.io|anonymous\.4open\.science|codeocean\.com|figshare\.com|kaggle\.com/datasets)"
    r"(?:/\s?[\w.\-]+){1,2}", re.I)
RELEASE = re.compile(
    # (?<![A-Za-z]) instead of \b: footnote markers stick to words ("1Our code", "1Code:", "2Codes is")
    r"(?<![A-Za-z])(?:our|the|all)\s+(?:source\s+)?(?:code|codes|implementation|data(?:sets?)?|models?|resources?|benchmark|corpus"
    r"|scripts?|annotations?|checkpoints?|artifacts?)\b[^.]{0,80}?\b(?:available|release[ds]?|publicly|open[- ]sourced?"
    r"|can\s+be\s+found|accessible|hosted)"
    r"|(?<![A-Za-z])(?:codes?|data(?:set)?s?|implementations?|resources?)\s+(?:is|are|will\s+be|have\s+been)\s+(?:publicly\s+|made\s+|freely\s+|openly\s+)*(?:available|released)"
    r"|(?<![A-Za-z])(?:source\s+)?(?:code|data|dataset|implementation)(?:\s*(?:&|and)\s*(?:code|data|implementation|models?))?\s*:\s*(?:https?://|www\.|github|huggingface)"
    r"|\bavailable\s+(?:at|on|from|here|online)\b|(?<![A-Za-z])we\s+(?:will\s+)?(?:release|open[- ]source|publicly\s+release|make\s+\w+(?:\s+\w+)?\s+(?:publicly\s+)?available)\b",
    re.I)
PROMISE = re.compile(r"\b(?:will\s+be\s+(?:made\s+)?(?:publicly\s+)?(?:available|released)|upon\s+(?:reasonable\s+)?request"
                     r"|will\s+(?:publicly\s+)?release)\b", re.I)


def _repo_key(url: str) -> str:
    u = re.sub(r"^(?:https?://)?(?:www\.)?", "", url.lower()).replace(" ", "")
    return "/".join(u.split("/")[:3]).rstrip(".")


def detect_code(reg: Regions, doc: Document) -> tuple[int, str]:
    text = re.sub(r"(?<=[a-z])-\n(?=[a-z])", "", reg.no_refs)  # "avail-\nable" -> "available"
    text = re.sub(r"(?<=[/\-_.])\n", "", text)                 # re-join URLs broken at line end
    refs_lower = reg.refs.lower().replace("\n", "")
    best, ev = 0, ""
    for m in REPO.finditer(text):
        window = text[max(0, m.start() - 350): m.end() + 150]
        if RELEASE.search(window):
            return 2, f"repo link + release statement: {_snip(text, m.start(), m.end())}"
        if best < 1:
            best, ev = 1, f"repo link (no release context): {_snip(text, m.start(), m.end())}"
    # hidden hyperlinks (\href{...}{here}) that are not citations
    annot = [u for u in doc.link_uris if REPO.search(u) and _repo_key(u) not in refs_lower]
    if annot:
        m = RELEASE.search(reg.no_refs)
        if m:
            return 2, f"hyperlink {annot[0]} + '{_snip(reg.no_refs, m.start(), m.end(), 40)}'"
        if best < 1:
            best, ev = 1, f"hyperlink only: {annot[0]}"
    if best == 0:
        m = PROMISE.search(reg.no_refs)
        if m:
            best, ev = 1, "promise, no link: " + _snip(reg.no_refs, m.start(), m.end())
    return best, ev


# --------------------------------------------------------------------------
# 4. Computational budget
# --------------------------------------------------------------------------
HW = re.compile(r"\b(?:GPUs?|TPUs?(?:\s?v\d)?|A100s?|V100s?|H100s?|H200s?|A6000s?|A40s?|A10G?s?|L40S?|P100s?|"
                r"T4s?|K80s?|RTX\s?\w+|GTX\s?\w+|TITAN\s?\w*|Tesla\s?\w+|NVIDIA|Quadro)\b")
GPU_HOURS = re.compile(r"\b(?:GPU|TPU|compute|node|core)[\s-]?hours?\b|\bpetaflops?(?:/s)?[\s-]days?\b"
                       r"|\b\d+(?:\.\d+)?\s*(?:[x×]\s*10\^?\s*\d+|e\d+)\s*FLOPs\b", re.I)
TIME_QTY = re.compile(r"\b\d+(?:[.,]\d+)?\s*(?:hours?|hrs?|days?|minutes?|mins?|weeks?)\b", re.I)
TRAIN_CTX = re.compile(r"\b(?:train(?:ing|ed)?|fine-?tun\w*|pre-?train\w*|inference|experiments?|runtime|run\s+time"
                       r"|compute|computational)\b", re.I)
COST = re.compile(r"(?:\$|USD\s?)\s?\d[\d,.]*\s?[kK]?\b")
# money only counts as compute when tied to model usage (not salaries, economics, auctions...)
COST_CTX = re.compile(r"\b(?:API|OpenAI|GPT-?\d\w*|Gemini|tokens?|queries|inference|compute|GPUs?|cloud)\b")
COMPUTE_VAGUE = re.compile(r"\b(?:computational|compute)\s+(?:budget|cost|resources|requirements)\b"
                           r"|\bcarbon\s+(?:footprint|emissions?)\b", re.I)


def detect_compute(reg: Regions) -> tuple[int, str]:
    weak = ""
    for s in _sentences(reg.no_refs):
        if len(s) > 600:
            continue
        if GPU_HOURS.search(s) or (TIME_QTY.search(s) and (HW.search(s) or TRAIN_CTX.search(s))) \
                or (COST.search(s) and COST_CTX.search(s)):
            return 2, s[:220]
        if not weak and (HW.search(s) or COMPUTE_VAGUE.search(s)):
            weak = s[:220]
    return (1, weak) if weak else (0, "")


# --------------------------------------------------------------------------
# 5. Responsible NLP checklist
# --------------------------------------------------------------------------
CHK_TITLE = re.compile(r"Responsible\s+NLP\s+(?:Research\s+)?Checklist", re.I)
CHK_ITEM = re.compile(r"(?:^|\s)(?:[A-E]\s?\d{1,2}\.?|□|☐|✓|✗)\s*(?:Did|Have|Was|Were|Is|Are|If)\s+you\b", re.M)


def detect_checklist(doc: Document) -> tuple[int, str]:
    t = doc.text
    title = CHK_TITLE.search(t)
    n_items = len(CHK_ITEM.findall(t))
    if n_items >= 3:
        return 2, f"{n_items} checklist items" + (" + title" if title else "")
    if title:
        return 1, "mention: " + _snip(t, title.start(), title.end())
    return 0, ""


# --------------------------------------------------------------------------
def score_document(doc: Document) -> dict:
    reg = split_regions(doc.text)
    heads = headings(reg.body + "\n" + reg.appendix)
    res = {
        "limitations": detect_limitations(reg, heads),
        "ethics": detect_ethics(reg, heads),
        "code": detect_code(reg, doc),
        "compute": detect_compute(reg),
        "checklist": detect_checklist(doc),
    }
    row = {"n_pages": doc.n_pages, "n_chars": len(doc.text), "has_refs_heading": bool(reg.refs)}
    for dim, (score, ev) in res.items():
        row[f"{dim}_score"] = score
        row[f"{dim}_evidence"] = ev
    return row

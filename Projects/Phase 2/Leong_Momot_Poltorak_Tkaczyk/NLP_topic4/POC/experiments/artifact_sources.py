"""Bibliography and in-text source pointers from the existing PDF text."""
from collections import defaultdict
import re

YEAR = r"(?:19|20)\d{2}[a-z]?"
NAME = r"[A-Z][\w’'-]+"
AUTHORS = rf"{NAME}(?:(?:\s+et\s+al\.?)|(?:\s+(?:and|&)\s+{NAME}))?"
NUMBERED = re.compile(r"^\s*(?:\[(?P<bracket>\d+)\]|(?P<period>\d+)\.)\s+")
AUTHOR_ENTRY = re.compile(rf"^(?P<names>[A-Z][^\d]{{0,350}}?)[,. (]+(?P<year>{YEAR})(?=[. ),:]|$)")
POINTERS = re.compile(
    rf"(?P<url>https?://[^\s<>\[\]]+)|(?P<doi>\b10\.\d{{4,9}}/[^\s<>\[\]]+)"
    rf"|(?P<numeric>\[\s*\d+(?:\s*[,;–-]\s*\d+)*\s*\])"
    rf"|(?P<parenthetical>\((?:{AUTHORS},?\s+{YEAR})(?:;\s*{AUTHORS},?\s+{YEAR})*\))"
    rf"|(?P<narrative>\b{AUTHORS}\s*\({YEAR}\))"
)
AUTHOR_YEAR = re.compile(rf"(?P<name>{NAME})(?:\s+et\s+al\.?|\s+(?:and|&)\s+{NAME})?,?\s*\(?(?P<year>{YEAR})")
RELEASE = re.compile(r"\b(?:official|named|public) (?:release|distribution)\s+(?:of\s+)?", re.I)
VERSION_TOKEN = r"(?:v(?:ersion\s*)?\s*\d+(?:\.\d+)*[a-z]?|\d+\.\d+(?:\.\d+)*[a-z]?|checkpoint[-\s]+[\w.-]+)"
SUPPLEMENT = r"(?:supplement(?:ary material|ary files?)?|external appendix)"
DETAIL = r"(?:details?|sources?|checkpoints?|releases?|versions?)"
DEPENDS_ON_SUPPLEMENT = re.compile(
    rf"\b{DETAIL}\b.{{0,100}}\b{SUPPLEMENT}\b|\bsee\b.{{0,30}}\b{SUPPLEMENT}\b.{{0,60}}\b{DETAIL}\b", re.I
)


def entry_key(text):
    author = AUTHOR_ENTRY.match(text)
    if not author:
        return None
    # Index the first author's surname in both comma and conjunction lists.
    names = re.split(r",|\s+(?:and|&)\s+", author["names"], maxsplit=1)[0].split()
    if not names:
        return None
    surname = names[-3] if len(names) >= 3 and names[-2:] == ["et", "al"] else names[-1]
    return (surname.casefold().rstrip("."), author["year"].casefold())


def bibliography(document):
    """Index numbered and common author–year entries, allowing wrapped lines."""
    index = defaultdict(list)
    entries = []
    references = [block for block in document.blocks if block.kind == "references"]
    for block in references:
        starts = []
        last_number = None
        lines = list(re.finditer(r"(?m)^[^\n]+", block.text))
        for i, line in enumerate(lines):
            text = line[0].strip()
            numbered = NUMBERED.match(text)
            if numbered:
                last_number = int(numbered["bracket"] or numbered["period"])
                starts.append((line.start(), last_number))
            elif last_number is None:
                # A year at the start of the next line also occurs in the PDF cache.
                following = lines[i + 1][0].strip() if i + 1 < len(lines) else ""
                if entry_key(text) or re.match(rf"^{YEAR}\.", following) and re.search(r"[,.]$", text):
                    starts.append((line.start(), None))
        for i, (offset, number) in enumerate(starts):
            end = starts[i + 1][0] if i + 1 < len(starts) else len(block.text)
            raw = block.text[offset:end].rstrip()
            text = " ".join(raw.split())
            stripped = NUMBERED.sub("", text)
            if len(stripped.split()) < 2:
                continue
            start = block.start + offset
            end = start + len(raw)
            item = {"reference_id": f"p{block.page}:{start}-{end}", "text": text,
                    "spans": [{"page": block.page, "start": start, "end": end}]}
            entries.append(item)
            if number is not None:
                index[("NUMBER", number)].append(item)
            if key := entry_key(stripped):
                index[("AUTHOR_YEAR", key)].append(item)
    return entries, index, bool(references)


def numeric_keys(text):
    for part in re.split(r"\s*[,;]\s*", text.strip("[] ")):
        bounds = re.split(r"\s*[–-]\s*", part)
        if len(bounds) == 1:
            yield ("NUMBER", int(bounds[0]))
        elif 0 <= int(bounds[1]) - int(bounds[0]) <= 100:
            for number in range(int(bounds[0]), int(bounds[1]) + 1):
                yield ("NUMBER", number)


def pointers(text):
    for match in POINTERS.finditer(text):
        value = match[0].rstrip(".,;:") if match.lastgroup in {"doi", "url"} else match[0]
        if match.lastgroup in {"doi", "url"} and value.endswith(")") and value.count(")") > value.count("("):
            value = value.rstrip(")")
        if match.lastgroup == "numeric":
            keys = tuple(numeric_keys(value))
            kind = "NUMBER"
        elif match.lastgroup in {"parenthetical", "narrative"}:
            keys = tuple(("AUTHOR_YEAR", (item["name"].casefold(), item["year"].casefold()))
                         for item in AUTHOR_YEAR.finditer(value))
            kind = "AUTHOR_YEAR"
        else:
            keys, kind = (), match.lastgroup.upper()
        yield match.start(), match.start() + len(value), kind, keys


def resolve_pointer(kind, keys, index, has_references):
    if kind in {"DOI", "URL", "NAMED_RELEASE"}:
        return "ASSIGNED", [], "DA_EXPLICIT_POINTER"
    matches = [index.get(key, []) for key in keys]
    references = [item["reference_id"] for group in matches for item in group]
    if any(len(group) > 1 for group in matches):
        return "AMBIGUOUS", references, "DA_MULTIPLE_REFERENCE_ENTRIES"
    if matches and all(matches):
        return "ASSIGNED", references, "DA_REFERENCE_MATCH"
    if not has_references:
        return "UNAVAILABLE", references, "DA_REFERENCE_SECTION_UNAVAILABLE"
    return "UNRESOLVED", references, "DA_REFERENCE_ENTRY_NOT_FOUND"

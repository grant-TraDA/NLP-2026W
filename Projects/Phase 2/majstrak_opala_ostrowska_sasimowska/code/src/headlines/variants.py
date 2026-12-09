"""Alternative versions of a headline found on a scanned page, for review."""
import re
import statistics

import pandas as pd

from src.harvest.alto import Block, Line, is_boilerplate, line_headline_candidates, merge_adjacent

VERSIONS = list("ABCDEFGH")  # described in the guide tab of scripts/make_review_sheet.py
OTHER_VERSIONS = VERSIONS[1:]


def covered(a: Block, b: Block) -> float:
    """Share of a's area covered by b."""
    ix = max(0.0, min(a.hpos + a.width, b.hpos + b.width) - max(a.hpos, b.hpos))
    iy = max(0.0, min(a.vpos + a.height, b.vpos + b.height) - max(a.vpos, b.vpos))
    return ix * iy / max(a.width * a.height, 1e-9)


def best_match(box: Block, blocks: list[Block], min_cover: float = 0.5) -> Block | None:
    """The block that overlaps `box` best (as a share of either), if any."""
    def score(b):
        return max(covered(box, b), covered(b, box))
    hits = [b for b in blocks if score(b) >= min_cover]
    return max(hits, key=lambda b: (score(b), -b.width * b.height)) if hits else None


def ocr_blocks(lines: list[Line], max_chars: int = 300) -> list[Block]:
    """Whole OCR text blocks, rebuilt from their lines (short ones only)."""
    out = []
    for _, g in pd.Series(lines, dtype=object).groupby([ln.block for ln in lines]):
        g = list(g)
        text = ""
        for i, ln in enumerate(g):
            text = text + ln.text if i and g[i - 1].hyphen else " ".join(filter(None, [text, ln.text]))
        if len(text) > max_chars or is_boilerplate(text):
            continue
        x0, y0 = min(ln.hpos for ln in g), min(ln.vpos for ln in g)
        x1 = max(ln.hpos + ln.width for ln in g)
        y1 = max(ln.vpos + ln.height for ln in g)
        out.append(Block(text, 0, x0, y0, x1 - x0, y1 - y0))
    return out


# A line that ends like this continues on the next one ("Tramwaj runął do").
OPEN_END = re.compile(r"([a-ząćęłńóśźż]-|[,:;—–-]|\b(w|we|na|i|z|ze|do|dla|o|że|od|po|przez|pod|nad|"
                      r"za|oraz|a|lub|u|się|jest|nie|by|aby|który|która|które|jak|co))$", re.IGNORECASE)


def lines_in(box: Block, lines: list[Line], tol: float = 5, min_ratio: float = 1.2) -> list[Line]:
    """Headline-sized lines (>= min_ratio x the page's median line) whose centre lies
    inside `box`, top to bottom. The size limit keeps out body text that a box over
    several columns also covers."""
    big = min_ratio * statistics.median(ln.height for ln in lines) if lines else 0
    inside = [ln for ln in lines if ln.height >= big
              and box.hpos - tol <= ln.hpos + ln.width / 2 <= box.hpos + box.width + tol
              and box.vpos - tol <= ln.vpos + ln.height / 2 <= box.vpos + box.height + tol]
    return sorted(inside, key=lambda ln: (round(ln.vpos), ln.hpos))


def _join(lines: list[Line]) -> str:
    text = ""
    for i, ln in enumerate(lines):
        text = text + ln.text if i and lines[i - 1].hyphen else " ".join(filter(None, [text, ln.text]))
    return text


def split_title(lines: list[Line], ratio: float = 0.8) -> tuple[str, str]:
    """(title, subtitle) of a headline from its lines.

    The title is the run of lines at least `ratio` x the tallest line. A smaller line
    stays in the title when the title is not finished: the line before it ends with a
    hyphen, a comma or a function word, or the smaller line starts lowercase.
    """
    if not lines:
        return "", ""
    tall = max(ln.height for ln in lines)
    first = next(i for i, ln in enumerate(lines) if ln.height >= ratio * tall)
    end = first + 1
    while end < len(lines):
        ln, prev = lines[end], lines[end - 1]
        big = ln.height >= ratio * tall
        unfinished = OPEN_END.search(prev.text.strip()) or ln.text[:1].islower()
        if not (big or unfinished):
            break
        end += 1
    title = _join(lines[first:end])
    rest = _join(lines[:first] + lines[end:])
    return title, rest


def page_detections(lines: list[Line]) -> dict[str, list[Block]]:
    """The C, D and G detections of one page (compute once per page)."""
    return {
        "C": merge_adjacent(line_headline_candidates(lines, continue_ratio=1.1, bridge=True)),
        "D": ocr_blocks(lines),
        "G": merge_adjacent(line_headline_candidates(lines), max_gap=1.5, max_size_ratio=3.0),
    }


def line_above(box: Block, lines: list[Line], min_ratio: float = 1.5) -> str:
    """Text of up to two headline-sized lines directly above `box` in the same column."""
    if not lines:
        return ""
    big = min_ratio * statistics.median(ln.height for ln in lines)
    above, top = [], box.vpos
    for ln in sorted(lines, key=lambda ln: -ln.vpos):
        if ln.height < big or ln.vpos + ln.height > top + 0.3 * ln.height:
            continue
        overlap = min(ln.hpos + ln.width, box.hpos + box.width) - max(ln.hpos, box.hpos)
        gap = top - (ln.vpos + ln.height)
        if overlap >= 0.5 * min(ln.width, box.width) and gap <= 1.0 * ln.height:
            above.insert(0, ln)
            top = ln.vpos
            if len(above) == 2:
                break
        elif gap > 1.0 * ln.height and above:
            break
    return _join(above)


def _norm(s: str) -> str:
    return " ".join(str(s).split()).casefold()


def scan_versions(box: Block, a_text: str, detected: str, lines: list[Line],
                  detections: dict[str, list[Block]]) -> dict[str, str]:
    """{"B": ..., ..., "H": ...}; a version equal to an earlier one is ''.

    B-G come straight from the OCR (the caller may correct them); H is the raw
    OCR of the title, shown only when the OCR correction changed A.
    """
    inside = lines_in(box, lines)
    raw_title = split_title(inside)[0] or detected
    above = line_above(box, lines)
    texts = {
        "B": detected,
        "C": (best_match(box, detections["C"]) or Block("", 0, 0, 0, 0, 0)).text,
        "D": (best_match(box, detections["D"]) or Block("", 0, 0, 0, 0, 0)).text,
        "E": f"{above} {raw_title}" if above else "",
        "F": split_title(inside, ratio=0.6)[0],
        "G": (best_match(box, detections["G"]) or Block("", 0, 0, 0, 0, 0)).text,
        "H": raw_title,
    }
    out, seen = {}, {_norm(a_text)}
    for key in OTHER_VERSIONS:
        text = texts[key]
        out[key] = "" if not text or _norm(text) in seen else text
        seen.add(_norm(text))
    return out

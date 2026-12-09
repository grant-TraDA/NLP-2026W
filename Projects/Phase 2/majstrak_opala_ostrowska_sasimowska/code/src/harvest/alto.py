"""Headline candidates from an ALTO OCR file: text blocks with the largest type."""
import re
import statistics
import xml.etree.ElementTree as ET
from dataclasses import dataclass


@dataclass
class Block:
    text: str
    size: float         # median line height (or font size) of the block
    hpos: float
    vpos: float
    width: float
    height: float


def _local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _num(el, name: str) -> float:
    try:
        return float(el.get(name, 0))
    except ValueError:
        return 0.0


def page_size(xml: bytes | str) -> tuple[float, float]:
    """(width, height) of the ALTO coordinate space (Page, else PrintSpace)."""
    root = ET.fromstring(xml)
    for name in ("Page", "PrintSpace"):
        for el in root.iter():
            if _local(el.tag) == name and _num(el, "WIDTH") and _num(el, "HEIGHT"):
                return _num(el, "WIDTH"), _num(el, "HEIGHT")
    raise ValueError("no page size in ALTO")


def parse_blocks(xml: bytes | str, size_from: str = "style") -> list[Block]:
    """All TextBlocks of an ALTO page (any ALTO version: namespaces are ignored).

    size_from: "style" = font size of the line or block style (points; ABBYY sets
    a style on every block), "height" = median TextLine height (pixels).
    """
    if size_from not in ("style", "height"):
        raise ValueError(size_from)
    root = ET.fromstring(xml)
    font_sizes = {el.get("ID"): _num(el, "FONTSIZE")
                  for el in root.iter() if _local(el.tag) == "TextStyle"}

    def style_size(*elements):
        # STYLEREFS may list several IDs ("font3 par1"); the first with a font size wins.
        for el in elements:
            for ref in (el.get("STYLEREFS") or "").split():
                if font_sizes.get(ref):
                    return font_sizes[ref]
        return None

    parsed = []  # (text, style sizes, line heights, block element)
    for tb in root.iter():
        if _local(tb.tag) != "TextBlock":
            continue
        text, styles, heights, hyphen = "", [], [], False
        for line in tb:
            if _local(line.tag) != "TextLine":
                continue
            words = [el.get("CONTENT", "") for el in line if _local(el.tag) == "String"]
            line_text = " ".join(w for w in words if w)
            if not line_text:
                continue
            # A word split by HYP at the end of the previous line is joined back.
            text = (text + line_text) if hyphen else " ".join(filter(None, [text, line_text]))
            hyphen = any(_local(el.tag) == "HYP" for el in line)
            styles.append(style_size(line, tb))
            heights.append(_num(line, "HEIGHT"))
        if text:
            parsed.append((text, styles, heights, tb))

    # One unit per page: points only if every line has a style, else pixels.
    use_style = size_from == "style" and all(s for _, styles, _, _ in parsed for s in styles)
    return [Block(text, statistics.median(styles if use_style else heights),
                  _num(tb, "HPOS"), _num(tb, "VPOS"), _num(tb, "WIDTH"), _num(tb, "HEIGHT"))
            for text, styles, heights, tb in parsed]


def scale_block(b: Block, sx: float, sy: float) -> Block:
    """Block in image pixels: ALTO and image sizes differ slightly (scan crops)."""
    return Block(b.text, b.size, b.hpos * sx, b.vpos * sy, b.width * sx, b.height * sy)


MONTHS = ("stycz|lut|marc|kwie|maj|czerw|lip|sierp|wrze|pa[zź]dz|listop|grud")
# Front-page furniture that is set in large type but is not a headline.
BOILERPLATE = re.compile(
    r"^\s*(cena\b|dzi[sś]\s*\d+\s*str|nr\.?\s*\d|numer\b|rok\s+[\divxlc]|r\.\s*[\divxlc]+\b"
    r"|wydanie\b|\d+\s*(gr|groszy|z[łl])\b"
    r"|(warszawa|krak[oó]w|lw[oó]w|pozna[nń]|wilno|[łl][oó]d[zź])\s*,"
    r"|(poniedzia|wtor|[sś]rod|czwart|pi[aą]t|sobot|niedziel)\w*\b.*\b(" + MONTHS + r"))",
    re.IGNORECASE,
)
# A date line anywhere in the text: weekday ... month ... year (OCR may split "Warsz awa").
DATE_LINE = re.compile(
    r"\b(poniedzia|wtor|[sś]rod|czwart|pi[aą]t|sobot|niedziel)\w*\b.*\b(" + MONTHS
    + r")\w*.*\b(18|19|20)\d\d\b",
    re.IGNORECASE,
)


def is_boilerplate(text: str) -> bool:
    letters = sum(ch.isalpha() for ch in text)
    return letters < 4 or bool(BOILERPLATE.search(text)) or bool(DATE_LINE.search(text))


def headline_candidates(blocks: list[Block], top_k: int | None = 25, min_ratio: float = 1.5,
                        max_chars: int = 200) -> list[Block]:
    """Blocks whose type is at least `min_ratio` x the page's median, largest first.

    Drops date lines, prices, page counts and fragments under 4 letters (masthead
    pieces, OCR noise). The masthead itself may remain; it is removed in review,
    because its wording differs between titles.
    """
    if not blocks:
        return []
    body = statistics.median(b.size for b in blocks)
    big = [b for b in blocks if b.size >= min_ratio * body and len(b.text) <= max_chars
           and not is_boilerplate(b.text)]
    big = sorted(big, key=lambda b: (-b.size, b.vpos))
    return big[:top_k] if top_k else big


@dataclass
class Line:
    block: int          # index of the TextBlock on the page
    text: str
    height: float       # TextLine HEIGHT (pixels)
    hpos: float
    vpos: float
    width: float
    hyphen: bool = False


def parse_lines(xml: bytes | str) -> list[Line]:
    """All TextLines of an ALTO page with their block index, in reading order."""
    root = ET.fromstring(xml)
    lines, block = [], -1
    for tb in root.iter():
        if _local(tb.tag) != "TextBlock":
            continue
        block += 1
        for line in tb:
            if _local(line.tag) != "TextLine":
                continue
            words = [el.get("CONTENT", "") for el in line if _local(el.tag) == "String"]
            text = " ".join(w for w in words if w)
            if text:
                lines.append(Line(block, text, _num(line, "HEIGHT"), _num(line, "HPOS"),
                                  _num(line, "VPOS"), _num(line, "WIDTH"),
                                  any(_local(el.tag) == "HYP" for el in line)))
    return lines


def line_headline_candidates(lines: list[Line], min_ratio: float = 1.6, max_chars: int = 200,
                             continue_ratio: float | None = 1.25, bridge: bool = False) -> list[Block]:
    """Headlines from line heights: consecutive tall lines of one block form one headline.

    Finds headlines that the OCR put in one block with their article, where the
    block-level size is the body size. A headline starts at a line >= min_ratio x
    the page's median line height; following lines of the same block join it while
    they are >= continue_ratio x median (subtitles set smaller than the title).
    bridge: also keep one smaller line between two tall ones (a word set in a
    smaller italic inside a headline). `size` of a result is its median line height.
    """
    if not lines:
        return []
    body = statistics.median(ln.height for ln in lines)
    keep_going = (continue_ratio or min_ratio) * body
    groups, current = [], []
    for i, ln in enumerate(lines):
        if current and current[-1].block == ln.block and ln.height >= keep_going:
            current.append(ln)
            continue
        nxt = lines[i + 1] if i + 1 < len(lines) else None
        if (bridge and current and current[-1].block == ln.block and nxt is not None
                and nxt.block == ln.block and len(ln.text) <= 30 and ln.height < current[-1].height
                and nxt.height >= max(min_ratio * body, 0.85 * current[0].height)):
            current.append(ln)
            continue
        if current:
            groups.append(current)
        current = [ln] if ln.height >= min_ratio * body else []
    if current:
        groups.append(current)

    out = []
    for g in groups:
        text, kept = "", []
        for i, ln in enumerate(g):
            joined = i > 0 and g[i - 1].hyphen
            longer = text + ln.text if joined else " ".join(filter(None, [text, ln.text]))
            if kept and len(longer) > max_chars:
                break  # cut a run that ran on into body text; keep its first lines
            text = longer
            kept.append(ln)
        g = kept
        if len(text) > max_chars or is_boilerplate(text):
            continue
        x0 = min(ln.hpos for ln in g)
        y0 = min(ln.vpos for ln in g)
        x1 = max(ln.hpos + ln.width for ln in g)
        y1 = max(ln.vpos + ln.height for ln in g)
        out.append(Block(text, statistics.median(ln.height for ln in g), x0, y0, x1 - x0, y1 - y0))
    return sorted(out, key=lambda b: (-b.size, b.vpos))


def merge_adjacent(blocks: list[Block], max_gap: float = 0.6, min_overlap: float = 0.5,
                   max_size_ratio: float = 1.8) -> list[Block]:
    """Join headline pieces that sit directly under each other.

    Two candidates merge when the vertical gap is under `max_gap` x the smaller
    line size, they overlap horizontally by `min_overlap` of the narrower one and
    their sizes differ by less than `max_size_ratio`. Needed for PDF text layers,
    where the lines of one headline often land in separate blocks.
    """
    items = sorted(blocks, key=lambda b: (b.vpos, b.hpos))
    merged = True
    while merged:
        merged = False
        for i, a in enumerate(items):
            for j in range(i + 1, len(items)):
                b = items[j]
                upper, lower = (a, b) if a.vpos <= b.vpos else (b, a)
                gap = lower.vpos - (upper.vpos + upper.height)
                overlap = min(a.hpos + a.width, b.hpos + b.width) - max(a.hpos, b.hpos)
                small, big = sorted((a.size, b.size))
                if (gap <= max_gap * small and gap >= -0.5 * small
                        and overlap >= min_overlap * min(a.width, b.width)
                        and small > 0 and big / small <= max_size_ratio):
                    x0, y0 = min(a.hpos, b.hpos), min(a.vpos, b.vpos)
                    x1 = max(a.hpos + a.width, b.hpos + b.width)
                    y1 = max(a.vpos + a.height, b.vpos + b.height)
                    items[i] = Block(f"{upper.text} {lower.text}", max(a.size, b.size),
                                     x0, y0, x1 - x0, y1 - y0)
                    del items[j]
                    merged = True
                    break
            if merged:
                break
    return sorted(items, key=lambda b: (-b.size, b.vpos))

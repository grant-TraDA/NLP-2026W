"""Headline boxes in image pixels from the ALTO layout."""
from dataclasses import dataclass

from src.harvest.alto import (headline_candidates, line_headline_candidates, page_size,
                              parse_blocks, parse_lines, scale_block)


@dataclass
class Box:
    x: float
    y: float
    w: float
    h: float
    score: float = 1.0
    text: str = ""

    @property
    def area(self) -> float:
        return max(self.w, 0) * max(self.h, 0)


def alto_boxes(xml: bytes, img_w: int, img_h: int, size_from: str = "style",
               top_k: int | None = 25, min_ratio: float = 1.5, level: str = "block") -> list[Box]:
    """ALTO heuristic, rescaled from ALTO coordinates to the image size.

    level "block": whole TextBlocks with large type; "line": runs of tall lines
    (size_from is then always line height).
    """
    alto_w, alto_h = page_size(xml)
    sx, sy = img_w / alto_w, img_h / alto_h
    if level == "line":
        blocks = line_headline_candidates(parse_lines(xml), min_ratio=min_ratio)
        blocks = blocks[:top_k] if top_k else blocks
    elif level == "block":
        blocks = headline_candidates(parse_blocks(xml, size_from=size_from),
                                     top_k=top_k, min_ratio=min_ratio)
    else:
        raise ValueError(level)
    out = []
    for rank, b in enumerate(blocks):
        s = scale_block(b, sx, sy)
        out.append(Box(s.hpos, s.vpos, s.width, s.height, score=1 - rank / (len(blocks) + 1),
                       text=b.text))
    return out

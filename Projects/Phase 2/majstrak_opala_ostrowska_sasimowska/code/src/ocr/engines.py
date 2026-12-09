"""OCR engines: library OCR from ALTO, EasyOCR and Tesseract."""
import xml.etree.ElementTree as ET

import numpy as np

from src.harvest.alto import _local, _num, page_size


def alto_text_in_box(xml: bytes, box, img_w: int, img_h: int) -> str:
    """Library OCR words whose centre is inside `box` (x, y, w, h in image pixels)."""
    alto_w, alto_h = page_size(xml)
    sx, sy = img_w / alto_w, img_h / alto_h
    x, y, w, h = box
    lines = []
    for line in ET.fromstring(xml).iter():
        if _local(line.tag) != "TextLine":
            continue
        words, hyphen = [], False
        for el in line:
            tag = _local(el.tag)
            if tag == "HYP":
                hyphen = True
            if tag != "String":
                continue
            cx = (_num(el, "HPOS") + _num(el, "WIDTH") / 2) * sx
            cy = (_num(el, "VPOS") + _num(el, "HEIGHT") / 2) * sy
            if x <= cx <= x + w and y <= cy <= y + h:
                words.append((cx, el.get("CONTENT", "")))
        if words:
            lines.append((_num(line, "VPOS"), _num(line, "HPOS"),
                          " ".join(t for _, t in sorted(words)), hyphen))
    lines.sort()
    text = ""
    for i, (_, _, t, _) in enumerate(lines):
        joined = i > 0 and lines[i - 1][3]
        text = text + t if joined else " ".join(filter(None, [text, t]))
    return text


class EasyOcrEngine:
    name = "easyocr"

    def __init__(self, gpu: bool = True):
        import easyocr  # optional dependency

        self.reader = easyocr.Reader(["pl"], gpu=gpu, verbose=False)

    def __call__(self, crop: np.ndarray) -> tuple[str, float]:
        # paragraph=False keeps per-line confidences; lines are sorted top to bottom.
        res = self.reader.readtext(crop, detail=1, paragraph=False)
        if not res:
            return "", 0.0
        res.sort(key=lambda r: (min(p[1] for p in r[0]), min(p[0] for p in r[0])))
        text = " ".join(r[1] for r in res)
        weights = [len(r[1]) for r in res]
        conf = float(np.average([r[2] for r in res], weights=weights)) if sum(weights) else 0.0
        return text, conf


class TesseractEngine:
    name = "tesseract"

    def __init__(self, lang: str = "pol", psm: int = 6):
        import pytesseract  # optional dependency

        pytesseract.get_tesseract_version()  # fails early if the program is missing
        self.pt, self.config, self.lang = pytesseract, f"--psm {psm}", lang

    def __call__(self, crop: np.ndarray) -> tuple[str, float]:
        d = self.pt.image_to_data(crop, lang=self.lang, config=self.config,
                                  output_type=self.pt.Output.DICT)
        words = [(w, float(c)) for w, c in zip(d["text"], d["conf"]) if w.strip() and float(c) >= 0]
        if not words:
            return "", 0.0
        return " ".join(w for w, _ in words), float(np.mean([c for _, c in words])) / 100

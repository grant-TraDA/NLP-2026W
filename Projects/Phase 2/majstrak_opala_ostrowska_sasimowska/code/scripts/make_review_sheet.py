"""Review sheet for the selected headlines: one tab per period, suspicious rows first.

Usage: python scripts/make_review_sheet.py [--no-images]
"""
import argparse
import json
import re
import tempfile
import zipfile
from pathlib import Path

import pandas as pd
from openpyxl import Workbook
from openpyxl.drawing.image import Image as XLImage
from openpyxl.styles import Alignment, Font, PatternFill, Protection
from openpyxl.worksheet.datavalidation import DataValidation
from PIL import Image, ImageDraw

from src.harvest.alto import Block, Line, line_headline_candidates, merge_adjacent, page_size, parse_lines
from src.headlines.variants import VERSIONS, page_detections, scan_versions
from src.ocr.postcorrect import correct
from src.periods import ROOT

TABS = {"interwar": "1918-39", "occupation": "1939-45", "prl": "1945-89", "post1989": "1989-now"}
GUIDE = [
    "Review of the selected headlines before the batches are sent out",
    "",
    "Each tab is one period (one reviewer). Suspicious rows are at the top (column reason).",
    "Versions of each headline (an empty cell = same as an earlier version, or nothing found):",
    "  Scans (1918-89): image = the page around the headline, the red box is version A.",
    "    A: the title alone (the tallest lines), OCR fixes applied (see ocr_fixes)",
    "    B: as detected: the title with its subtitle (deck), if there is one",
    "    C: extended: smaller lines and pieces below joined, a small word between tall lines kept",
    "    D: the whole OCR text block",
    "    E: with the line above (a kicker line over the title joined in front)",
    "    F: looser title (somewhat smaller lines also count as title)",
    "    G: joined with neighbouring headline pieces (from separate OCR blocks)",
    "    H: without the OCR correction (if the correction made A worse)",
    "  Web (1989-now, GDELT and Wayback): no image; open link.",
    "    A: the link text on the home page (often cut or with counters)",
    "    B: og:title of the article page, C: <title> of the article page, D: <h1> of the article",
    "    E: the link text before cleaning (with labels, counters, author names)",
    "  Rzeczpospolita corpus: only A (the title in the corpus).",
    "ocr_fixes: words changed by the automatic OCR correction (Slasku→Śląsku). If one is wrong, "
    "type the right text in corrected_text.",
    "choice = A-H: that version is a real, complete, readable headline; use it.",
    "choice = NO: notice, advert, section name, date/price, cut fragment, article text, "
    "unreadable OCR, a private person (crime report, obituary).",
    "corrected_text: when no version is right, type the correct headline (from the image or link).",
    "reserve = YES: a reserve row; it replaces rejected ones. Review the reserve too.",
    "Empty choice: the row stays selected automatically (version A).",
    "Then: python scripts/apply_review.py, python scripts/select_headlines.py, "
    "python scripts/make_batches.py --allow-review",
]
COLUMNS = ["no", "reserve", "reason", "image", *VERSIONS, "ocr_fixes", "choice", "corrected_text",
           "newspaper", "date", "link", "cand_file", "cand_row"]
WIDTHS = [6, 8, 14, 72, *[32] * 8, 16, 9, 38, 18, 11, 30, 18, 8]
CROP_W = 500  # px of a crop in the sheet
MAX_CROP_H = 360
WBC_ZOOM = 1.5  # must match scripts/fetch_wbc_pages.py

# A headline ending in a hyphenated word piece or a function word was probably cut.
CUT_END = re.compile(r"([a-ząćęłńóśźż]-|\b(w|we|na|i|z|ze|do|dla|o|że|od|po|przez|pod|nad|za|oraz|a|lub|"
                     r"się|jest|nie|by|aby|który|która|które|jak|co))$", re.IGNORECASE)


def reasons(text: str, conf: float, needs_review: bool) -> str:
    out = []
    if CUT_END.search(text.strip()):
        out.append("cut?")
    letters = [c for c in text if c.isalpha()]
    if letters and all(c.isupper() for c in letters):
        out.append("all caps")
    if len(text) < 15:
        out.append("short")
    if len(text) > 140:
        out.append("long")
    if any(k in text for k in ("|", ".pl", "www.")):
        out.append("portal/advert?")
    if conf < 0.95:
        out.append("uncertain OCR")
    if needs_review:
        out.append("surname?")
    return ", ".join(out)


def crop(img: Image.Image, box: tuple, out: Path):
    """Save the page around `box` (x, y, w, h in image px) with the box drawn in red."""
    x, y, w, h = box
    pad_x, pad_y = w * 0.1 + 40, max(h * 1.0, 80)
    x0, y0 = max(0, x - pad_x), max(0, y - pad_y * 0.6)
    x1, y1 = min(img.width, x + w + pad_x), min(img.height, y + h + pad_y * 1.4)
    piece = img.crop((int(x0), int(y0), int(x1), int(y1))).convert("RGB")
    ImageDraw.Draw(piece).rectangle((x - x0, y - y0, x - x0 + w, y - y0 + h),
                                    outline=(220, 30, 30), width=4)
    scale = min(CROP_W / piece.width, MAX_CROP_H / piece.height)
    piece = piece.resize((max(1, int(piece.width * scale)), max(1, int(piece.height * scale))))
    piece.save(out, "JPEG", quality=70)


def _fixed(versions: dict) -> dict:
    """OCR-correct the scan versions too (A already is), so they compare like for like;
    H stays raw (it is the uncorrected title)."""
    return {k: correct(v)[0] if v and k != "H" else v for k, v in versions.items()}


def alto_rows(rows: pd.DataFrame, tmp: Path) -> dict:
    """For ALTO rows: {key: (crop path or None, {B, C, D})}."""
    cand = pd.read_csv(ROOT / "data/interim/alto_candidates.csv")
    images = pd.read_csv(ROOT / "data/raw/images.csv").set_index(["object_id", "page"])
    rows = rows.assign(_oid=[cand.at[int(r), "object_id"] for r in rows["cand_row"]],
                       _page=[int(cand.at[int(r), "page"]) for r in rows["cand_row"]])
    out = {}
    for (oid, page), g in rows.groupby(["_oid", "_page"]):
        try:
            with zipfile.ZipFile(ROOT / "data/raw/alto" / f"{oid}.zip") as z:
                xml = z.read(f"pages/page{page}.xml")
        except (FileNotFoundError, KeyError):
            continue
        lines = parse_lines(xml)
        det = page_detections(lines)
        img, sx, sy = None, 1.0, 1.0
        if (oid, page) in images.index:
            info = images.loc[(oid, page)]
            img_path = ROOT / "data/raw/images" / info["file"]
            if img_path.exists():
                img = Image.open(img_path)
                aw, ah = page_size(xml)
                sx, sy = img.width / aw, img.height / ah
        for r in g.itertuples():
            x, y, w, h = (float(v) for v in str(cand.at[int(r.cand_row), "bbox"]).split(","))
            box = Block(r.text, 0, x, y, w, h)
            path = None
            if img is not None:
                path = tmp / f"alto_{int(r.cand_row)}.jpg"
                crop(img, (x * sx, y * sy, w * sx, h * sy), path)
            out[r.key] = (path, _fixed(scan_versions(box, r.text, str(cand.at[int(r.cand_row), "text"]),
                                                     lines, det)))
    return out


def pdf_rows(rows: pd.DataFrame, tmp: Path) -> dict:
    """For WBC rows: {key: (crop path or None, {B, C, D})}. Boxes are re-found by text."""
    cand = pd.read_csv(ROOT / "data/interim/pdf_candidates.csv")
    rows = rows.assign(_ed=[str(cand.at[int(r), "edition"]) for r in rows["cand_row"]])
    out = {}
    for ed, g in rows.groupby("_ed"):
        lines_path, page_path = ROOT / f"data/raw/wbc/{ed}.json", ROOT / f"data/raw/wbc_pages/{ed}.jpg"
        if not lines_path.exists():
            continue
        lines = [Line(**d) for d in json.loads(lines_path.read_text(encoding="utf-8"))]
        found = {b.text: b for b in merge_adjacent(line_headline_candidates(lines))}
        det = page_detections(lines)
        img = Image.open(page_path) if page_path.exists() else None
        for r in g.itertuples():
            text = str(cand.at[int(r.cand_row), "text"])
            box = found.get(text)
            if box is None:
                continue
            path = None
            if img is not None:
                path = tmp / f"pdf_{int(r.cand_row)}.jpg"
                crop(img, (box.hpos * WBC_ZOOM, box.vpos * WBC_ZOOM, box.width * WBC_ZOOM,
                           box.height * WBC_ZOOM), path)
            out[r.key] = (path, _fixed(scan_versions(box, r.text, text, lines, det)))
    return out


def web_rows(rows: pd.DataFrame) -> dict:
    """For GDELT and Wayback rows: {key: (None, {B: og:title, C: title, D: h1})}."""
    out = {}
    for name, g in rows.groupby("cand_file"):
        cand = pd.read_csv(ROOT / "data/interim" / name, dtype=str).fillna("")
        for r in g.itertuples():
            row = int(r.cand_row)
            vals = {k: cand.at[row, f] if f in cand else "" for k, f in
                    (("B", "og_title"), ("C", "title"), ("D", "h1"), ("E", "text"))}
            seen, versions = {" ".join(r.text.split()).casefold()}, {}
            for k, v in vals.items():
                v = "" if v == "-" else " ".join(v.split())
                versions[k] = "" if not v or v.casefold() in seen else v
                seen.add(v.casefold())
            out[r.key] = (None, versions)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-images", action="store_true", help="skip crops (versions are still shown)")
    args = ap.parse_args()

    head = pd.read_csv(ROOT / "data/processed/headlines.csv")
    head["reserve"] = "NO"
    res_path = ROOT / "data/interim/reserve.csv"
    res = pd.read_csv(res_path) if res_path.exists() else pd.DataFrame()
    if not res.empty:
        res["reserve"] = "YES"
    df = pd.concat([head, res], ignore_index=True)
    df["ocr_fixes"] = df.get("ocr_fixes", pd.Series("", index=df.index)).fillna("")
    df["reason"] = [reasons(str(t), c, bool(n)) for t, c, n in
                    zip(df["text"], df["conf"], df.get("needs_review", False))]
    df["key"] = df["cand_file"] + ":" + df["cand_row"].astype(int).astype(str)

    tmp = Path(tempfile.mkdtemp(prefix="review_crops_"))
    scan_tmp = tmp if not args.no_images else Path(tempfile.mkdtemp())
    extra = {}
    extra.update(alto_rows(df[df["cand_file"] == "alto_candidates.csv"], scan_tmp))
    extra.update(pdf_rows(df[df["cand_file"] == "pdf_candidates.csv"], scan_tmp))
    extra.update(web_rows(df[df["cand_file"].isin(["gdelt_candidates.csv", "web_candidates.csv"])]))
    if args.no_images:
        extra = {k: (None, v) for k, (_, v) in extra.items()}
    print(f"crops: {sum(1 for v in extra.values() if v[0])}, "
          f"rows with other versions: {sum(1 for v in extra.values() if any(v[1].values()))}")

    wb = Workbook()
    g = wb.active
    g.title = "Guide"
    for i, line in enumerate(GUIDE, 1):
        g.cell(row=i, column=1, value=line).alignment = Alignment(wrap_text=True)
    g["A1"].font = Font(bold=True, size=13)
    g.column_dimensions["A"].width = 120

    flag_fill = PatternFill("solid", fgColor="FFF2CC")
    col = {name: i + 1 for i, name in enumerate(COLUMNS)}
    for period, tab in TABS.items():
        part = df[df["period"] == period].copy()
        part["_flag"] = part["reason"] != ""
        part = part.sort_values(["reserve", "_flag"], ascending=[True, False]).reset_index(drop=True)
        ws = wb.create_sheet(tab)
        ws.append(COLUMNS)
        for i, r in part.iterrows():
            row = i + 2
            path, other = extra.get(r["key"], (None, {}))
            ws.append([i + 1, r["reserve"], r["reason"], "" if path else "(no image)", r["text"],
                       *(other.get(k, "") for k in VERSIONS[1:]), r["ocr_fixes"], "", "",
                       r["newspaper"], str(r["date"])[:10], r["source"], r["cand_file"],
                       int(r["cand_row"])])
            for name in ("reason", *VERSIONS, "ocr_fixes"):
                ws.cell(row=row, column=col[name]).alignment = Alignment(wrap_text=True, vertical="top")
            if r["reason"]:
                ws.cell(row=row, column=col["reason"]).fill = flag_fill
            if path:
                pic = XLImage(str(path))
                ws.add_image(pic, ws.cell(row=row, column=col["image"]).coordinate)
                ws.row_dimensions[row].height = pic.height * 0.75 + 6  # px -> points
            else:
                ws.row_dimensions[row].height = 60
        for j, w in enumerate(WIDTHS, 1):
            ws.column_dimensions[ws.cell(row=1, column=j).column_letter].width = w
        if period == "post1989":
            ws.column_dimensions[ws.cell(row=1, column=col["image"]).column_letter].width = 10
        for cell in ws[1]:
            cell.font = Font(bold=True)
        ws.freeze_panes = ws.cell(row=2, column=col["image"]).coordinate
        dv = DataValidation(type="list", formula1='"A,B,C,D,E,F,G,H,NO"', allow_blank=True)
        ws.add_data_validation(dv)
        letter = ws.cell(row=1, column=col["choice"]).column_letter
        dv.add(f"{letter}2:{letter}{len(part) + 1}")
        for cells in ws.iter_rows(min_row=2, min_col=col["choice"], max_col=col["corrected_text"]):
            for cell in cells:
                cell.protection = Protection(locked=False)
        ws.protection.sheet = True  # only choice and corrected_text are editable
        print(f"{tab}: {len(part)} rows, {int(part['_flag'].sum())} flagged")
    out = ROOT / "data/interim/review.xlsx"
    wb.save(out)
    print("->", out, f"({out.stat().st_size / 1e6:.0f} MB)")


if __name__ == "__main__":
    main()

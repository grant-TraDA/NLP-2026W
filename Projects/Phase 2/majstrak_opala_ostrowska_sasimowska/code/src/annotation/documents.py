"""Word (.docx) and plain-text (.txt) versions of an annotation batch, and their readers.

The student-facing text is Polish (the annotators are Polish students). Each batch is
written in three formats with the same content; a student returns one of them.
"""
import re
from pathlib import Path

import pandas as pd

GUIDE_PL = [
    "Przeczytaj instrukcję (instrukcja.pdf), ok. 5 min.",
    "Przy KAŻDYM nagłówku wpisz w kolumnie/polu clickbait: TAK albo NIE. "
    "Uzasadnienie nie jest potrzebne. Nie zostawiaj pustych pól.",
    "Clickbait = nagłówek wzbudza ciekawość lub emocje kosztem informacji "
    "(np. odesłanie „to/oto”, przemilczenie, zwrot do czytelnika, emocjonalne słowa).",
    "nieczytelne: wpisz 1, gdy błędy w tekście uniemożliwiają ocenę (i wpisz NIE).",
    "Nie zmieniaj tekstu nagłówków, numerów (id) ani nazwy pliku. Zapisz i oddaj plik.",
]
CONSENT_PL = ("Zgadzam się na wykorzystanie moich anotacji w projekcie i ich publikację w formie "
              "anonimowej (bez imienia, tylko numer paczki)")


def write_docx(path, batch_no: int, batch: pd.DataFrame):
    from docx import Document
    from docx.shared import Pt

    doc = Document()
    doc.add_heading(f"Paczka nr {batch_no}: anotacja nagłówków prasowych", level=1)
    for i, line in enumerate(GUIDE_PL, 1):
        doc.add_paragraph(f"{i}. {line}")
    consent = doc.add_table(rows=1, cols=2)
    consent.style = "Table Grid"
    consent.cell(0, 0).text = f"{CONSENT_PL}. Wpisz TAK lub NIE:"
    consent.cell(0, 1).text = ""
    doc.add_paragraph("")
    table = doc.add_table(rows=1, cols=4)
    table.style = "Table Grid"
    for cell, name in zip(table.rows[0].cells, ["id", "nagłówek", "clickbait (TAK/NIE)",
                                                "nieczytelne (1)"]):
        cell.text = name
        cell.paragraphs[0].runs[0].bold = True
    for r in batch.itertuples():
        cells = table.add_row().cells
        cells[0].text, cells[1].text = r.item_id, r.headline
    for row in table.rows:
        for cell in row.cells:
            for p in cell.paragraphs:
                for run in p.runs:
                    run.font.size = Pt(10)
    doc.save(path)


def read_docx(path) -> tuple[pd.DataFrame, str | None]:
    from docx import Document

    doc = Document(path)
    consent = None
    rows = []
    for table in doc.tables:
        first = [c.text.strip().lower() for c in table.rows[0].cells]
        if first and first[0].startswith("zgadzam"):
            consent = table.cell(0, 1).text.strip() or None
        elif first and first[0] == "id":
            for row in table.rows[1:]:
                c = [x.text.strip() for x in row.cells]
                rows.append({"item_id": c[0], "headline": c[1],
                             "clickbait": c[2] or None, "nieczytelne": c[3] or None})
    return pd.DataFrame(rows, dtype=object), consent


ITEM = re.compile(r"^\[([a-z]\d+)\]\s*(.*)$")   # i00001 (class), t001 (team)
FIELD = re.compile(r"^(clickbait|nieczytelne)\s*:\s*(.*)$", re.IGNORECASE)
CONSENT = re.compile(r"^ZGODA[^:]*:\s*(.*)$", re.IGNORECASE)


def write_txt(path, batch_no: int, batch: pd.DataFrame):
    lines = [f"# Paczka nr {batch_no}: anotacja nagłówków prasowych"]
    lines += [f"# {i}. {line}" for i, line in enumerate(GUIDE_PL, 1)]
    lines += ["# Wpisuj odpowiedź po dwukropku, np. 'clickbait: TAK'. Nie zmieniaj linii z [id].",
              "", f"ZGODA ({CONSENT_PL}; TAK/NIE): ", ""]
    for r in batch.itertuples():
        lines += [f"[{r.item_id}] {r.headline}", "clickbait: ", "nieczytelne: ", ""]
    Path(path).write_text("\n".join(lines), encoding="utf-8")


def read_txt(path) -> tuple[pd.DataFrame, str | None]:
    consent, rows, cur = None, [], None
    for raw in Path(path).read_text(encoding="utf-8-sig").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if m := CONSENT.match(line):
            consent = m.group(1).strip() or None
            if consent is None and (m := re.search(r";\s*(TAK|NIE)\)\s*:", line, re.IGNORECASE)):
                consent = m.group(1).upper()      # answer typed over "TAK/NIE" in the brackets
        elif m := ITEM.match(line):
            cur = {"item_id": m.group(1), "headline": m.group(2), "clickbait": None, "nieczytelne": None}
            rows.append(cur)
        elif (m := FIELD.match(line)) and cur is not None:
            cur[m.group(1).lower()] = m.group(2).strip() or None
    return pd.DataFrame(rows, dtype=object), consent

import pandas as pd
from openpyxl import load_workbook

from src.annotation.agreement import read_one
from src.annotation.batches import annotation_sheet
from src.annotation.sheet import CONSENT_CELL, SHEET_NAME, write_sheet

LABELS = ["clickbait"]
FLAGS = ["nieczytelne"]


def test_sheet_round_trip(tmp_path):
    batch = pd.DataFrame({"item_id": ["i00001", "i00002"], "headline": ["Wojna!", "Nowy rząd"]})
    path = tmp_path / "paczka_001.xlsx"
    write_sheet(path, 1, annotation_sheet(batch, LABELS, FLAGS), LABELS, FLAGS)

    wb = load_workbook(path)
    ws = wb[SHEET_NAME]
    assert ws.protection.sheet
    assert ws["B2"].protection.locked          # headline text is locked
    assert not ws["C2"].protection.locked      # label cells are editable
    assert [c.value for c in ws[1]] == ["id", "naglowek", "clickbait", "nieczytelne"]
    ws["C2"] = "TAK"                           # "Wojna!" is clickbait
    ws["C3"] = "NIE"
    wb["Instrukcja"][CONSENT_CELL] = "TAK"
    wb.save(path)

    df, consent = read_one(path)
    assert consent == "TAK"
    assert list(df["clickbait"]) == ["TAK", "NIE"]

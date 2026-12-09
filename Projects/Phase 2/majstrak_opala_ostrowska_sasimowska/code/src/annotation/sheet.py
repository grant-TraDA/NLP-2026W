"""Excel sheet for one annotator: short guide, then the headlines with TAK/NIE drop-downs.
The headline text is locked so it cannot be edited by accident."""
import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill, Protection
from openpyxl.worksheet.datavalidation import DataValidation

GUIDE = [
    "Anotacja nagłówków prasowych: projekt NLP, temat 1",
    "",
    "1. Przeczytaj instrukcję (instrukcja.pdf), ok. 5 min.",
    "2. W zakładce „Nagłówki” przy KAŻDYM nagłówku wybierz w kolumnie clickbait: "
    "TAK albo NIE. Nie zostawiaj pustych komórek. Uzasadnienie nie jest potrzebne.",
    "3. Clickbait = nagłówek wzbudza ciekawość lub emocje kosztem informacji "
    "(np. odesłanie „to/oto”, przemilczenie, zwrot do czytelnika, emocjonalne słowa).",
    "4. nieczytelne: wpisz 1, gdy błędy w tekście uniemożliwiają ocenę (i wybierz NIE).",
    "5. Nie zmieniaj tekstu nagłówków ani nazwy pliku. Zapisz i oddaj plik.",
    "",
    "Zgadzam się na wykorzystanie moich anotacji w projekcie i ich publikację w formie "
    "anonimowej (bez imienia, tylko numer paczki). Wpisz TAK lub NIE w żółtej komórce poniżej.",
]
CONSENT_CELL = f"A{len(GUIDE) + 1}"
SHEET_NAME = "Nagłówki"


def write_sheet(path, batch_no: int, sheet: pd.DataFrame, labels: list[str], flags: list[str]):
    wb = Workbook()
    guide = wb.active
    guide.title = "Instrukcja"
    for i, line in enumerate(GUIDE, 1):
        guide.cell(row=i, column=1, value=line)
    guide["A1"].font = Font(bold=True, size=13)
    guide[CONSENT_CELL].fill = PatternFill("solid", fgColor="FFF2CC")
    consent = DataValidation(type="list", formula1='"TAK,NIE"', allow_blank=True)
    guide.add_data_validation(consent)
    consent.add(CONSENT_CELL)
    guide.cell(row=len(GUIDE) + 3, column=1, value=f"Paczka nr {batch_no}")
    guide.column_dimensions["A"].width = 110
    for row in guide.iter_rows(min_row=2, max_row=len(GUIDE)):
        row[0].alignment = Alignment(wrap_text=True)

    ws = wb.create_sheet(SHEET_NAME)
    ws.append(list(sheet.columns))
    for row in sheet.itertuples(index=False):
        ws.append(list(row))
    for (cell,) in ws.iter_rows(min_row=2, min_col=2, max_col=2):  # headline: wrap, never cut off
        cell.alignment = Alignment(wrap_text=True, vertical="top")
    for cell in ws[1]:
        cell.font = Font(bold=True)
    ws.freeze_panes = "C2"
    ws.column_dimensions["A"].width = 9
    ws.column_dimensions["B"].width = 80

    tick = DataValidation(type="list", formula1='"1"', allow_blank=True)
    yes_no = DataValidation(type="list", formula1='"TAK,NIE"', allow_blank=True)
    ws.add_data_validation(tick)
    ws.add_data_validation(yes_no)
    n = len(sheet) + 1
    for j, col in enumerate(sheet.columns, 1):
        letter = ws.cell(row=1, column=j).column_letter
        editable = col not in ("item_id", "headline", "id", "naglowek")
        if col in labels:
            yes_no.add(f"{letter}2:{letter}{n}")
            ws.column_dimensions[letter].width = 12
        elif col in flags:
            tick.add(f"{letter}2:{letter}{n}")
            ws.column_dimensions[letter].width = 12
        if editable:
            for r in range(2, n + 1):
                ws.cell(row=r, column=j).protection = Protection(locked=False)
    ws.protection.sheet = True  # locks item_id and headline; no password
    wb.save(path)

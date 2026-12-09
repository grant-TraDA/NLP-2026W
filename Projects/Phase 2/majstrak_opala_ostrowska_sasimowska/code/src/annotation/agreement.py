"""Agreement (Krippendorff's alpha, Fleiss' kappa) and readers of returned annotation batches."""
from collections import Counter
from itertools import permutations
from pathlib import Path

import pandas as pd
from openpyxl import load_workbook

from src.annotation.sheet import CONSENT_CELL, SHEET_NAME


def krippendorff_alpha(units: dict) -> float:
    """Nominal alpha. `units` maps item -> list of values from different coders
    (missing values left out). Items with fewer than 2 values are ignored.
    """
    coincidence = Counter()
    for values in units.values():
        m = len(values)
        if m < 2:
            continue
        for a, b in permutations(range(m), 2):
            coincidence[(values[a], values[b])] += 1 / (m - 1)
    n_c = Counter()
    for (a, _), w in coincidence.items():
        n_c[a] += w
    n = sum(n_c.values())
    if n <= 1:
        return float("nan")
    observed = sum(w for (a, b), w in coincidence.items() if a != b)
    expected = (n * n - sum(v * v for v in n_c.values())) / (n - 1)
    if expected == 0:
        return 1.0  # every coder gave the same single value everywhere
    return 1 - observed / expected


def to_binary(value) -> int:
    """Sheet cell -> 0/1: anything ticked (1, x, tak, yes, True) counts as 1."""
    if pd.isna(value):
        return 0
    return int(str(value).strip().casefold() in {"1", "x", "tak", "t", "yes", "y", "true", "1.0"})


def to_label(value):
    """Label cell -> 1 (TAK/1/x/yes), 0 (NIE/0/no) or None (empty: not labelled)."""
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return None
    v = str(value).strip().casefold()
    if v in {"tak", "t", "1", "1.0", "x", "yes", "y", "true"}:
        return 1
    if v in {"nie", "n", "0", "0.0", "no", "false"}:
        return 0
    return None


def read_one(path: Path) -> tuple[pd.DataFrame, object]:
    """(rows, consent) from one returned batch: .xlsx, .docx, .txt or .csv."""
    from src.annotation.documents import read_docx, read_txt

    if path.suffix == ".csv":
        return pd.read_csv(path), None
    if path.suffix == ".docx":
        return read_docx(path)
    if path.suffix == ".txt":
        return read_txt(path)
    wb = load_workbook(path, read_only=True)
    consent = wb["Instrukcja"][CONSENT_CELL].value if "Instrukcja" in wb.sheetnames else None
    # some come back re-saved by other apps: the sheet renamed or a title row above the header
    sheet, header = SHEET_NAME, 0
    if SHEET_NAME not in wb.sheetnames:
        sheet = None
        for ws in wb.worksheets:
            for i, row in enumerate(ws.iter_rows(max_row=5, values_only=True)):
                if row and row[0] in ("id", "item_id"):
                    sheet, header = ws.title, i
                    break
            if sheet:
                break
    wb.close()
    if sheet is None:
        raise ValueError(f"{path.name}: no sheet with an 'id' column")
    return pd.read_excel(path, sheet_name=sheet, header=header), consent


def fleiss_kappa(units: dict) -> float:
    """Fleiss' kappa for items rated by the same number of raters.

    `units` maps item -> list of labels; only items with the most common number of
    ratings (e.g. 3 when some sheets have empty cells) are used.
    """
    sizes = Counter(len(v) for v in units.values() if len(v) >= 2)
    if not sizes:
        return float("nan")
    n = sizes.most_common(1)[0][0]
    items = [v for v in units.values() if len(v) == n]
    cats = sorted({x for v in items for x in v})
    counts = [[v.count(c) for c in cats] for v in items]
    N = len(counts)
    p_j = [sum(row[j] for row in counts) / (N * n) for j in range(len(cats))]
    P_i = [(sum(c * c for c in row) - n) / (n * (n - 1)) for row in counts]
    P_bar, P_e = sum(P_i) / N, sum(p * p for p in p_j)
    return 1.0 if P_e == 1 else (P_bar - P_e) / (1 - P_e)

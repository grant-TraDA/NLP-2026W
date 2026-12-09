"""Create the Excel annotation workbook, one sheet per annotator.

    python -m poc.data_preparation.make_workbook [--csv PATH] [--out PATH]

Reads ``annotation/sample_validation.csv`` (created by
``python -m poc.data_preparation.split``) and writes one worksheet per member.
Each sheet lists the papers assigned to that member and, for every dimension,
two empty columns: ``Score`` and ``Perfect sentences``.

Score cells have a 0 / 1 / 2 dropdown:
    0 = absent, 1 = partially present, 2 = present
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from .config import ROOT

DEFAULT_CSV = ROOT / "annotation" / "sample_validation.csv"
DEFAULT_OUT = ROOT / "annotation" / "annotation_workbook.xlsx"

DIMENSIONS = [
    "Limitations",
    "Ethics / Broader Impacts",
    "Code & Data Availability",
    "Computational Budget",
    "Responsible NLP Checklist",
]

HEADER_BLUE = "2A78D6"
SUBHEADER_BLUE = "5B9BD5"
BORDER_GREY = "D9D9D9"


def _sheet_name(member: str) -> str:
    """Excel sheet names are limited to 31 characters."""
    return member.replace("_", " ").title()[:31]


def build_workbook(df: pd.DataFrame, out: Path) -> dict[str, int]:
    try:
        from openpyxl import Workbook
        from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
        from openpyxl.utils import get_column_letter
        from openpyxl.worksheet.datavalidation import DataValidation
    except ImportError as e:
        raise SystemExit(
            "error: openpyxl is not installed. Run: pip install -r requirements.txt") from e

    required = {"anthology_id", "title", "annotator_1", "annotator_2"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"annotation CSV is missing columns: {sorted(missing)}")

    members = sorted(
        set(df["annotator_1"].dropna()) | set(df["annotator_2"].dropna()))
    if not members:
        raise SystemExit("error: the annotation CSV has no annotators.")

    thin = Side(style="thin", color=BORDER_GREY)
    border = Border(left=thin, right=thin, top=thin, bottom=thin)
    header_font = Font(bold=True, color="FFFFFF", size=11)
    group_fill = PatternFill("solid", fgColor=HEADER_BLUE)
    sub_fill = PatternFill("solid", fgColor=SUBHEADER_BLUE)
    center = Alignment(horizontal="center", vertical="center", wrap_text=True)
    left_top = Alignment(horizontal="left", vertical="top", wrap_text=True)

    wb = Workbook()
    wb.remove(wb.active)  # drop the default "Sheet"

    counts = {}
    n_dims = len(DIMENSIONS)
    last_col = 2 + 2 * n_dims
    last_col_letter = get_column_letter(last_col)

    for member in members:
        papers = df[(df["annotator_1"] == member) | (df["annotator_2"] == member)]
        counts[member] = len(papers)
        ws = wb.create_sheet(_sheet_name(member))

        # Two-row header: dimension names merged over their Score / Perfect sentences columns.
        ws.merge_cells("A1:A2")
        ws.merge_cells("B1:B2")
        ws["A1"] = "Paper number"
        ws["B1"] = "Paper name"
        for idx, dim in enumerate(DIMENSIONS):
            start = 3 + idx * 2
            end = start + 1
            ws.merge_cells(start_row=1, start_column=start, end_row=1, end_column=end)
            ws.cell(row=1, column=start, value=dim)
            ws.cell(row=2, column=start, value="Score")
            ws.cell(row=2, column=start + 1, value="Perfect sentences")

        for row in (1, 2):
            for col in range(1, last_col + 1):
                c = ws.cell(row=row, column=col)
                c.font = header_font
                c.fill = group_fill if row == 1 else sub_fill
                c.alignment = center
                c.border = border

        # Paper rows.
        for i, p in enumerate(papers.itertuples(index=False), start=3):
            ws.cell(row=i, column=1, value=p.anthology_id).alignment = left_top
            ws.cell(row=i, column=2, value=p.title).alignment = left_top
            for col in range(1, last_col + 1):
                c = ws.cell(row=i, column=col)
                c.border = border
                if col > 2:
                    c.alignment = center if col % 2 == 1 else left_top
            ws.row_dimensions[i].height = 45

        # Column widths.
        ws.column_dimensions["A"].width = 24
        ws.column_dimensions["B"].width = 55
        for idx in range(n_dims):
            score_col = get_column_letter(3 + idx * 2)
            text_col = get_column_letter(4 + idx * 2)
            ws.column_dimensions[score_col].width = 9
            ws.column_dimensions[text_col].width = 55

        ws.freeze_panes = "C3"
        ws.row_dimensions[1].height = 32
        ws.row_dimensions[2].height = 22

        # 0 / 1 / 2 dropdown for every score column.
        dv = DataValidation(
            type="list", formula1='"0,1,2"', allow_blank=True,
            showErrorMessage=True, errorTitle="Invalid score",
            error="Score must be 0 (absent), 1 (partial) or 2 (present).",
            promptTitle="Score", prompt="0 = absent, 1 = partial, 2 = present",
        )
        ws.add_data_validation(dv)
        last_row = max(3, 2 + len(papers))
        for idx in range(n_dims):
            score_col = get_column_letter(3 + idx * 2)
            dv.add(f"{score_col}3:{score_col}{last_row}")

    out.parent.mkdir(parents=True, exist_ok=True)
    wb.save(out)
    return counts


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", default=str(DEFAULT_CSV),
                    help="annotation CSV created by split.py")
    ap.add_argument("--out", default=str(DEFAULT_OUT),
                    help="output .xlsx file")
    args = ap.parse_args(argv)

    csv = Path(args.csv)
    if not csv.exists():
        raise SystemExit(
            f"error: {csv} not found.\n"
            "Run 'python -m poc.data_preparation.split' first."
        )

    df = pd.read_csv(csv)
    counts = build_workbook(df, Path(args.out))
    print(f"workbook: {args.out}")
    print("papers per sheet: " + ", ".join(
        f"{m}: {n}" for m, n in counts.items()))


if __name__ == "__main__":
    main()

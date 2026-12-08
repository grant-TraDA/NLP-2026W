"""Inter-annotator agreement between two human annotators."""

from collections import Counter, defaultdict
from pathlib import Path

from emnlp_audit.files import read_csv


def cohens_kappa(labels_a: list[str], labels_b: list[str]) -> float:
    assert len(labels_a) == len(labels_b) and len(labels_a) > 0
    n = len(labels_a)
    classes = sorted(set(labels_a) | set(labels_b))
    po = sum(1 for a, b in zip(labels_a, labels_b) if a == b) / n
    cnt_a = Counter(labels_a)
    cnt_b = Counter(labels_b)
    pe = sum((cnt_a[c] / n) * (cnt_b[c] / n) for c in classes)
    if abs(1.0 - pe) < 1e-9:
        return 1.0
    return round((po - pe) / (1.0 - pe), 4)


def raw_agreement(labels_a: list[str], labels_b: list[str]) -> float:
    return round(sum(1 for x, y in zip(labels_a, labels_b) if x == y) / len(labels_a), 4)


def _annotation_rows(sheet_path: Path) -> list[dict]:
    """Rows from `<sheet_path.parent>/by_annotator/*.csv` if any are filled, otherwise from `sheet_path`."""
    by_ann_dir = Path(sheet_path).parent / "by_annotator"
    rows = []
    if by_ann_dir.exists():
        for p in sorted(by_ann_dir.glob("annotation_sheet_*.csv")):
            rows.extend(read_csv(p))
    if rows:
        status_col = _col(rows[0], "evidence_status_human")
        if not any(r.get(status_col, "").strip() for r in rows):
            rows = []
    if not rows:
        rows = read_csv(sheet_path) if Path(sheet_path).exists() else []
    return rows


def _col(row: dict, prefix: str) -> str:
    return next((k for k in row.keys() if k.startswith(prefix)), prefix)


def load_double_annotations(sheet_path: Path) -> dict[tuple[str, str], list[tuple[str, str]]]:
    """Return {(anthology_id, item_id): [(annotator, evidence_status), ...]} for filled rows.

    Reads from individual files in `<sheet_path.parent>/by_annotator/*.csv` if any have filled labels,
    otherwise reads from `sheet_path`.
    """
    rows = _annotation_rows(sheet_path)
    if not rows:
        return {}
    status_col = _col(rows[0], "evidence_status_human")
    grouped = defaultdict(list)
    for r in rows:
        val = r[status_col].strip()
        if val:
            grouped[(r["anthology_id"], r["item_id"])].append((r["annotator_name"], val))
    return grouped


def load_human_evidence(sheet_path: Path) -> dict[tuple[str, str], list[dict]]:
    """{(anthology_id, item_id): [{annotator, status, quote, location}, ...]} (human evidence spans)."""
    rows = _annotation_rows(sheet_path)
    if not rows:
        return {}
    status_col = _col(rows[0], "evidence_status_human")
    out = defaultdict(list)
    for r in rows:
        if r.get(status_col, "").strip():
            out[(r["anthology_id"], r["item_id"])].append({
                "annotator": r["annotator_name"], "status": r[status_col].strip(),
                "quote": r.get("evidence_quote_human", ""), "location": r.get("page_or_section_human", "")})
    return out

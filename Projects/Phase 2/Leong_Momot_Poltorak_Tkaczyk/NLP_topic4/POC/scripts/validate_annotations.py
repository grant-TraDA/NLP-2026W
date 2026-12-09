"""Validate annotation structure and completion without inventing or adjudicating labels."""
from __future__ import annotations

import argparse
import csv
import json
import math
import re
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LABELS = {"COMPLETE", "PARTIAL", "ABSENT", "UNCLEAR", "NOT_APPLICABLE"}
CRITERIA = {"L", "D", "E", "H"}
FLAG_STATES = {"PRESENT", "PARTIAL", "MISSING", "UNCLEAR", "NOT_APPLICABLE"}
DETAILS = {"L": {"L-a", "L-b"}, "D": {"D-a", "D-b"}, "E": {"E-a", "E-b", "E-c"}, "H": {"H-a"}}
REQUIRED_COLUMNS = {"slot_id", "paper_id", "criterion", "rater", "rubric_version", "record_status",
                    "t1_label", "final_label", "applicability", "evidence_locators", "evidence_paraphrase",
                    "search_log", "full_search_completed", "ai_assistance", "human_reviewed"}


def read_records(path):
    if path.suffix.lower() == ".xlsx":
        from openpyxl import load_workbook
        wb = load_workbook(path, read_only=True, data_only=True)
        if "Ratings" not in wb.sheetnames:
            raise ValueError("Missing Ratings worksheet")
        values = wb["Ratings"].iter_rows(values_only=True)
        headers = next(values)
        return list(headers), [dict(zip(headers, row)) for row in values if any(v is not None for v in row)]
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        return reader.fieldnames or [], list(reader)


def validate(paths, assignments=None, require_complete=False):
    errors, incomplete, warnings, records, valid_record_keys = [], [], [], [], []
    assignment_rows = []
    if assignments and assignments.exists():
        with assignments.open(encoding="utf-8-sig", newline="") as f:
            assignment_rows = list(csv.DictReader(f))
    allowed = {r["slot_id"]: r for r in assignment_rows}
    seen, by_case = set(), defaultdict(list)
    submitted = Counter()
    for path in paths:
        try:
            headers, incoming = read_records(path)
        except Exception as exc:
            errors.append(f"{path.name}: cannot read: {exc}")
            continue
        missing_columns = REQUIRED_COLUMNS - set(headers)
        if missing_columns:
            errors.append(f"{path.name}: missing columns {sorted(missing_columns)}")
            continue
        for number, raw in enumerate(incoming, 2):
            row_error_start, row_incomplete_start = len(errors), len(incomplete)
            row = {k: str(v).strip() if v is not None else "" for k, v in raw.items()}
            where = f"{path.name}:{number} {row.get('slot_id')}/{row.get('criterion')}/{row.get('rater')}"
            records.append(row)
            criterion, rater, pid, slot = (row.get(k, "") for k in ("criterion", "rater", "paper_id", "slot_id"))
            key = (slot, criterion, rater)
            if key in seen:
                errors.append(f"{where}: duplicate slot/criterion/rater record")
            seen.add(key)
            by_case[(slot, criterion)].append(row)
            if criterion not in CRITERIA or rater not in "ABCD" or len(rater) != 1:
                errors.append(f"{where}: invalid criterion or rater")
            if allowed:
                assignment = allowed.get(slot)
                if not assignment:
                    errors.append(f"{where}: slot absent from assignments")
                elif rater not in {assignment['rater_1'], assignment['rater_2']} or pid != assignment['paper_id']:
                    errors.append(f"{where}: paper/rater differs from assignment")
            for field in ("t1_label", "final_label"):
                if row.get(field) and row[field] not in LABELS:
                    errors.append(f"{where}: invalid {field} {row[field]!r}")
            if row.get("record_status") not in {"NOT_STARTED", "IN_PROGRESS", "SUBMITTED"}:
                errors.append(f"{where}: invalid record_status")
            for field in ("full_search_completed", "material_blocks_judgment", "human_reviewed", "declaration_exposure"):
                if row.get(field) not in {"", "YES", "NO"}:
                    errors.append(f"{where}: invalid {field}")
            if row.get("applicability") not in {"", "APPLICABLE", "UNCLEAR", "NOT_APPLICABLE"}:
                errors.append(f"{where}: invalid applicability")
            if row.get("minutes_spent"):
                try:
                    if not math.isfinite(float(row["minutes_spent"])) or float(row["minutes_spent"]) < 0:
                        raise ValueError()
                except ValueError:
                    errors.append(f"{where}: minutes_spent must be nonnegative numeric")
            if row.get("recorded_date"):
                try:
                    datetime.fromisoformat(row["recorded_date"])
                except ValueError:
                    errors.append(f"{where}: recorded_date must be ISO date or datetime")
            if row.get("record_status") != "SUBMITTED":
                incomplete.append(f"{where}: not submitted")
                continue
            required = ["paper_id", "rubric_version", "policy_mapping_id", "t1_label", "applicability",
                        "final_label", "ai_assistance", "human_reviewed", "declaration_exposure",
                        "minutes_spent", "recorded_date", "decision_rationale", "material_blocks_judgment"]
            missing = [f for f in required if not row.get(f)]
            if missing:
                incomplete.append(f"{where}: submitted record missing {', '.join(missing)}")
            if row.get("human_reviewed") and row["human_reviewed"] != "YES":
                errors.append(f"{where}: submitted label is not human reviewed")
            label = row.get("final_label")
            if criterion == "L" and row.get("applicability") == "NOT_APPLICABLE":
                errors.append(f"{where}: limitations criterion is always applicable")
            if label == "NOT_APPLICABLE" and row.get("applicability") != "NOT_APPLICABLE":
                errors.append(f"{where}: NOT_APPLICABLE label requires matching applicability")
            if row.get("applicability") == "NOT_APPLICABLE" and label != "NOT_APPLICABLE":
                errors.append(f"{where}: inapplicable case has incompatible label")
            if label in {"COMPLETE", "PARTIAL", "ABSENT"} and row.get("applicability") != "APPLICABLE":
                errors.append(f"{where}: resolved content label requires applicable criterion")
            if row.get("material_blocks_judgment") == "YES" and label != "UNCLEAR":
                errors.append(f"{where}: decisive missing material requires UNCLEAR")
            if label in {"COMPLETE", "PARTIAL"}:
                absent_fields = [f for f in ("evidence_tiers", "evidence_locators", "evidence_paraphrase", "required_detail_flags") if not row.get(f)]
                if absent_fields:
                    incomplete.append(f"{where}: positive content missing {', '.join(absent_fields)}")
            if label == "ABSENT" and (row.get("full_search_completed") != "YES" or not row.get("search_log")):
                errors.append(f"{where}: ABSENT requires completed full search and search log")
            if row.get("material_blocks_judgment") == "YES" and not row.get("missing_material_reason"):
                incomplete.append(f"{where}: missing-material reason required")
            flags = {}
            for item in row.get("required_detail_flags", "").split(";"):
                if not item.strip():
                    continue
                match = re.fullmatch(r"([LDEH]-[abc])\s*=\s*([A-Z_]+)", item.strip())
                if not match or match[2] not in FLAG_STATES or match[1] not in DETAILS.get(criterion, set()):
                    errors.append(f"{where}: invalid required-detail flag {item!r}")
                elif match[1] in flags:
                    errors.append(f"{where}: repeated detail {match[1]}")
                else:
                    flags[match[1]] = match[2]
            if label == "COMPLETE" and any(v in {"MISSING", "PARTIAL", "UNCLEAR"} for v in flags.values()):
                errors.append(f"{where}: COMPLETE contradicts required-detail flags")
            if label in {"COMPLETE", "PARTIAL", "ABSENT"}:
                missing_details = DETAILS.get(criterion, set()) - set(flags)
                if missing_details:
                    incomplete.append(f"{where}: missing detail flags {sorted(missing_details)}; mark inapplicable details explicitly")
            if label == "COMPLETE" and flags and "PRESENT" not in flags.values():
                errors.append(f"{where}: COMPLETE needs qualifying required evidence")
            if label == "ABSENT" and any(v in {"PRESENT", "PARTIAL"} for v in flags.values()):
                errors.append(f"{where}: ABSENT contradicts positive required-detail flags")
            if label == "PARTIAL" and flags and not ("PARTIAL" in flags.values() or ("PRESENT" in flags.values() and "MISSING" in flags.values())):
                errors.append(f"{where}: PARTIAL needs a partial detail or present and missing details")
            if row.get("declaration_exposure") == "YES":
                warnings.append(f"{where}: masking failure; report exposure in agreement analysis")
            if row.get("evidence_tiers"):
                if set(row["evidence_tiers"].split(";")) - {"T1", "T2", "T3"}:
                    errors.append(f"{where}: evidence_tiers must use T1;T2;T3")
            if len(errors) == row_error_start and len(incomplete) == row_incomplete_start:
                submitted[rater] += 1
                valid_record_keys.append(list(key))
    expected_keys = {(a["slot_id"], c, r) for a in assignment_rows for c in CRITERIA for r in (a["rater_1"], a["rater_2"])}
    for key in sorted(expected_keys - seen):
        incomplete.append(f"Missing expected rating {'/'.join(key)}")
    for key, rows in by_case.items():
        if len(rows) > 2:
            errors.append(f"{key}: more than two original ratings")
    summary = {"status": "INVALID" if errors else "INCOMPLETE" if incomplete else "COMPLETE",
               "record_count": len(records), "submitted_complete_fields_per_rater": dict(submitted),
               "valid_record_keys": valid_record_keys,
               "error_count": len(errors), "incomplete_count": len(incomplete), "warning_count": len(warnings),
               "errors": errors, "incomplete": incomplete, "warnings": warnings,
               "note": "Schema checks cannot certify that a human actually read evidence or that labels are scientifically correct."}
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", nargs="+", type=Path)
    parser.add_argument("--assignments", type=Path, default=ROOT / "annotation" / "assignments.csv")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--require-complete", action="store_true")
    args = parser.parse_args()
    paths = args.input or sorted((ROOT / "annotation" / "per_rater").glob("rater_*.xlsx"))
    if not paths:
        raise SystemExit("No rating files found. Run POC/annotation/generate_workbooks.py first.")
    summary = validate(paths, args.assignments, args.require_complete)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k not in {"incomplete", "warnings"}}, indent=2))
    raise SystemExit(1 if summary["errors"] or (args.require_complete and summary["incomplete"]) else 0)


if __name__ == "__main__":
    main()

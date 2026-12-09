"""Create blank, independent pilot rating forms. Never generate human judgments."""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

from openpyxl import Workbook, load_workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.worksheet.datavalidation import DataValidation

ROOT = Path(__file__).resolve().parents[1]
CRITERIA = ("L", "D", "E", "H")
LABELS = ("COMPLETE", "PARTIAL", "ABSENT", "UNCLEAR", "NOT_APPLICABLE")
# Trial papers occupy slots 1 and 2. Each rater reads exactly five papers.
PAIRS = ("AB", "CD", "AB", "AC", "AC", "AD", "BC", "BD", "BD", "CD")
FIELDS = [
    "slot_id", "paper_id", "venue", "year", "sample_role", "criterion", "rater",
    "rubric_version", "policy_mapping_id", "record_status", "t1_label",
    "applicability", "in_scope_objects", "required_detail_flags", "descriptive_flags",
    "final_label", "evidence_tiers", "evidence_locators", "evidence_paraphrase",
    "full_search_completed", "search_log", "missing_material_reason",
    "material_blocks_judgment", "decision_rationale", "ai_assistance",
    "human_reviewed", "declaration_exposure", "minutes_spent", "recorded_date",
]
ADJ_FIELDS = ["slot_id", "paper_id", "criterion", "rater_1", "rater_2", "adjudicator",
              "rubric_version", "final_label", "rationale", "evidence_locators",
              "adjudication_status", "human_reviewed", "recorded_date"]
DECL_FIELDS = ["slot_id", "paper_id", "criterion", "question_id", "question_status",
               "raw_declaration", "normalized_declaration", "justification",
               "source_locator", "recorded_by", "revealed_after_adjudication",
               "recorded_date"]
INSTRUCTIONS = [
    "These are unfilled templates. No human labels or scientific results have been generated.",
    "A is Marcus. B/C/D are team codes until the team assigns names. Each rater reads five papers.",
    "Use only your own workbook. Do not inspect another rater's labels before independent submission.",
    "Read POC/rubric/codebook.md (POC-0.1). Verify the edition mapping before claiming compliance.",
    "Use masked assessment copies. Checklists/author declarations are not annotation evidence.",
    "Record t1_label after main text only; keep it unchanged when recording final_label after T1-T3.",
    "T1=main text; T2=appendices/Anthology attachments; T3=material explicitly linked for this detail.",
    "Enumerate datasets/models, main experiments, and human studies before deciding applicability.",
    "required_detail_flags example: E-a=PRESENT;E-b=MISSING;E-c=PRESENT. See codebook for each detail.",
    "Flag states: PRESENT, PARTIAL, MISSING, UNCLEAR, NOT_APPLICABLE. Keep descriptive flags separate.",
    "COMPLETE/PARTIAL require locators and paraphrases; ABSENT requires completed search and search log.",
    "Missing decisive material or unknown applicability => UNCLEAR with reason; do not infer ABSENT.",
    "NOT_APPLICABLE requires explicit activity/object rationale. Limitations (L) is always applicable.",
    "ai_assistance must state tools/tasks or NONE. Verify every suggested passage against the source.",
    "Shared AI-proposed labels can bias agreement. Record exposure; never present machine labels as human.",
    "declaration_exposure=NO unless masking failed; YES requires an explanation in decision_rationale.",
    "Set human_reviewed=YES and record_status=SUBMITTED only after your own source verification.",
    "Keep raw judgments. Enter adjudication in its separate file, by someone who rated neither copy.",
    "Populate declarations_after_adjudication.csv only after final evidence labels; not during coding.",
    "Before rubric revisions, archive submitted files; record a new rubric version and recheck affected cases.",
    "Run python POC/scripts/validate_annotations.py after saving; --require-complete fails unfinished records.",
]


def write_csv(path, fields, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def read_manifest(path):
    if not path.exists():
        return []
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    # Collection manifests must contain selected papers only, or mark selection explicitly.
    result = []
    for row in rows:
        pid = row.get("paper_id", row.get("anthology_id", "")).strip()
        if not pid or row.get("selected", "YES").upper() in {"NO", "FALSE", "0"}:
            continue
        role = row.get("sample_role", "development").lower()
        if role not in {"development", "dev", "pilot", "h_development", "development_h", "h-development"}:
            continue
        row["paper_id"] = pid
        result.append(row)
    if len({r["paper_id"] for r in result}) != len(result):
        raise ValueError("Manifest has duplicate selected paper IDs")
    if len(result) > 10:
        raise ValueError("Pilot manifest has more than ten selected development papers")
    # Deterministic first two trial slots; remaining manifest order is preserved.
    acl = next((r for r in result if r["paper_id"].startswith("2023.acl-long.")), None)
    eacl = next((r for r in result if r["paper_id"].startswith("2026.eacl-long.")), None)
    return [acl, eacl] + [r for r in result if r is not acl and r is not eacl]


def has_human_entries(path):
    if not path.exists():
        return False
    if path.suffix == ".xlsx":
        ws = load_workbook(path, read_only=True, data_only=True)["Ratings"]
        rows = ws.iter_rows(values_only=True)
        headers = next(rows)
        incoming = [dict(zip(headers, values)) for values in rows]
    else:
        with path.open(encoding="utf-8-sig", newline="") as f:
            incoming = list(csv.DictReader(f))
    editable = set(FIELDS[10:]) | {"adjudicator", "rationale", "question_id", "question_status",
                                 "raw_declaration", "normalized_declaration", "justification",
                                 "source_locator", "recorded_by", "revealed_after_adjudication"}
    return any(any(row.get(k) for k in editable)
               or row.get("record_status", "NOT_STARTED") != "NOT_STARTED"
               or row.get("adjudication_status", "NOT_STARTED") != "NOT_STARTED" for row in incoming)


def workbook(path, ratings):
    wb = Workbook()
    ws = wb.active
    ws.title = "Ratings"
    ws.append(FIELDS)
    for row in ratings:
        ws.append([row.get(k, "") for k in FIELDS])
    ws.freeze_panes = "K2"
    ws.auto_filter.ref = ws.dimensions
    for cell in ws[1]:
        cell.font = Font(bold=True, color="FFFFFF")
        cell.fill = PatternFill("solid", fgColor="234F72")
        cell.alignment = Alignment(wrap_text=True)
    ws.row_dimensions[1].height = 42
    for col in ws.columns:
        ws.column_dimensions[col[0].column_letter].width = 23
    for name in ("in_scope_objects", "required_detail_flags", "evidence_locators", "evidence_paraphrase",
                 "search_log", "decision_rationale", "ai_assistance"):
        ws.column_dimensions[ws.cell(1, FIELDS.index(name) + 1).column_letter].width = 42
    choices = {
        "record_status": "NOT_STARTED,IN_PROGRESS,SUBMITTED",
        "t1_label": ",".join(LABELS), "final_label": ",".join(LABELS),
        "applicability": "APPLICABLE,NOT_APPLICABLE,UNCLEAR",
        "full_search_completed": "YES,NO", "material_blocks_judgment": "YES,NO",
        "human_reviewed": "YES,NO", "declaration_exposure": "YES,NO",
    }
    for field, allowed in choices.items():
        dv = DataValidation(type="list", formula1=f'"{allowed}"', allow_blank=True)
        dv.errorTitle = "Choose an allowed value"
        dv.error = "Use the dropdown or leave blank until assessed."
        dv.showErrorMessage = True
        dv.errorStyle = "stop"
        ws.add_data_validation(dv)
        col = ws.cell(1, FIELDS.index(field) + 1).column_letter
        dv.add(f"{col}2:{col}{len(ratings) + 1}")
    guide = wb.create_sheet("Read first")
    guide.append(["Instruction"])
    for instruction in INSTRUCTIONS:
        guide.append([instruction])
    guide.column_dimensions["A"].width = 125
    for row in guide:
        row[0].alignment = Alignment(wrap_text=True, vertical="top")
        guide.row_dimensions[row[0].row].height = 32
    wb.save(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=ROOT / "data" / "manifest.csv")
    parser.add_argument("--output", type=Path, default=ROOT / "annotation")
    args = parser.parse_args()
    selected = read_manifest(args.manifest)
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    per_rater = output / "per_rater"
    per_rater.mkdir(exist_ok=True)
    protected = [output / "ratings_template.csv"] + [per_rater / f"rater_{r}.xlsx" for r in "ABCD"]
    if any(has_human_entries(p) for p in protected):
        raise SystemExit("Refusing to overwrite human entries. Archive workbooks and use a fresh --output directory.")
    # Edited adjudication/declaration records are preserved during template refresh.
    allocation, ratings, adjudication, declarations = [], [], [], []
    for index, pair in enumerate(PAIRS):
        paper = selected[index] if index < len(selected) else None
        pid = paper["paper_id"] if paper else ""
        venue = (paper or {}).get("venue", "EACL" if ".eacl-" in pid else "ACL" if pid else "")
        year = (paper or {}).get("year", pid.split(".")[0] if pid else "")
        slot = f"DEV{index + 1:02d}"
        record = {"slot_id": slot, "paper_id": pid, "venue": venue, "year": year,
                  "rater_1": pair[0], "rater_2": pair[1], "trial": "YES" if index < 2 else "NO",
                  "collection_status": "SELECTED" if pid else "NOT_COLLECTED"}
        allocation.append(record)
        for criterion in CRITERIA:
            for rater in pair:
                ratings.append({"slot_id": slot, "paper_id": pid, "venue": venue, "year": year,
                                "sample_role": "development", "criterion": criterion, "rater": rater,
                                "rubric_version": "POC-0.1", "record_status": "NOT_STARTED",
                                "policy_mapping_id": f"{venue}{year}_{criterion}" if pid else ""})
            adjudication.append({"slot_id": slot, "paper_id": pid, "criterion": criterion,
                                 "rater_1": pair[0], "rater_2": pair[1], "rubric_version": "POC-0.1",
                                 "adjudication_status": "NOT_STARTED"})
            declarations.append({"slot_id": slot, "paper_id": pid, "criterion": criterion})
    write_csv(output / "assignments.csv", list(allocation[0]), allocation)
    write_csv(output / "ratings_template.csv", FIELDS, ratings)
    for rater in "ABCD":
        workbook(per_rater / f"rater_{rater}.xlsx", [r for r in ratings if r["rater"] == rater])
    for name, fields, rows in [("adjudication.csv", ADJ_FIELDS, adjudication),
                               ("declarations_after_adjudication.csv", DECL_FIELDS, declarations)]:
        if not has_human_entries(output / name):
            write_csv(output / name, fields, rows)
    (output / "instructions.txt").write_text("\n\n".join(INSTRUCTIONS) + "\n", encoding="utf-8")
    summary = {"selected_papers": sum(bool(r["paper_id"]) for r in allocation),
               "planned_papers": 10, "paper_criterion_cases": 40, "planned_ratings": 80,
               "completed_human_ratings": 0, "paper_readings_per_rater": dict(Counter("".join(PAIRS))),
               "note": "Templates only. Human completion must be measured from current rating files."}
    (output / "template_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

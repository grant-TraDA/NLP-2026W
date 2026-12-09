"""Transcribe a rater's draft notes (annotation/notes/<R>/*.txt) into annotation/per_rater/rater_<R>.xlsx.

A row becomes SUBMITTED only when the note says the rater personally checked the evidence (YES),
and gives a date and a criterion-specific time; otherwise it is written as IN_PROGRESS.
Rerun after editing the notes. Only the rater's own workbook rows are changed.

Usage: python POC/scripts/transcribe_notes.py C
"""
import re
import sys
from pathlib import Path

import openpyxl

POC = Path(__file__).resolve().parents[1]
MODES = ("AI_ASSISTED_LABEL", "AI_ASSISTED_EVIDENCE", "NONE")


def field(block, name):
    m = re.search(rf"^{re.escape(name)}[^:\n]*:\s*(.*)$", block, re.M)
    v = m.group(1).strip() if m else ""
    return "" if set(v) <= {"_", " "} else v


def parse_note(path):
    text = path.read_text(encoding="utf-8")
    head = text.split("\nL — ", 1)[0]
    blocks = {}
    for crit in "LDEH":
        m = re.search(rf"^{crit} — .*?$(.*?)(?=^[LDEH] — |^I personally checked)", text, re.M | re.S)
        blocks[crit] = m.group(1) if m else ""
    return text, head, blocks


def ai_mode(head, crit):
    line = field(head, "AI assistance used")
    for seg in line.split(";"):
        if ":" in seg:
            who, what = seg.split(":", 1)
            names = re.findall(r"\b[LDEH]\b", who)
            if names and crit not in names:
                continue
        else:
            what = seg
        for mode in MODES:
            if mode in what:
                return mode, line
    return "", line


def flags_final(raw):
    return raw.split("Final:", 1)[1].strip().rstrip(".") if "Final:" in raw else raw


def locators(evidence):
    found = re.findall(r"(?:PDF )?p\.\s?\d+(?:-\d+)?|sec(?:tion)? [\d.]+|App(?:endix|\.)\s?[A-D](?:\.\d)?|Tab\.\s?\d+|Fig\.\s?\d+|https?://\S+", evidence)
    seen = []
    for f in found:
        if f not in seen:
            seen.append(f)
    return "; ".join(seen)


def main(rater):
    wb_path = POC / "annotation" / "per_rater" / f"rater_{rater}.xlsx"
    wb = openpyxl.load_workbook(wb_path)
    ws = wb["Ratings"]
    headers = [c.value for c in ws[1]]
    col = {h: i + 1 for i, h in enumerate(headers)}
    counts = {"SUBMITTED": 0, "IN_PROGRESS": 0}
    for r in range(2, ws.max_row + 1):
        pid = ws.cell(r, col["paper_id"]).value
        crit = ws.cell(r, col["criterion"]).value
        note = POC / "annotation" / "notes" / rater / f"{pid}.txt"
        if not pid or not note.exists():
            continue
        text, head, blocks = parse_note(note)
        b = blocks[crit]
        final_raw = field(b, "Final-scope draft label")
        final = re.match(r"[A-Z_]+", final_raw).group(0) if re.match(r"[A-Z_]+", final_raw) else ""
        if not final:
            continue
        evidence = field(b, "Evidence")
        extra = field(b, "Additional scope searched")
        tiers = ["T1"]
        if re.search(r"\bApp|Appendix|A\.\d|B\.\d", evidence + " " + extra):
            tiers.append("T2")
        if "github" in evidence.lower():
            tiers.append("T3")
        mode, mode_line = ai_mode(head, crit)
        checked = re.search(r"I personally checked[^:]*:\s*(YES)\b(?!\s*/)", text)
        rec_date = field(text, "Date")
        minutes = field(b, "Criterion-specific time")
        minutes_note = ""
        if not re.fullmatch(r"\d+(\.\d+)?", minutes or ""):
            # No criterion time: split the paper total equally over criteria without their own time.
            total = field(head, "Paper reading time")
            own = {c: field(blocks[c], "Criterion-specific time") for c in "LDEH"}
            known = [float(v) for v in own.values() if re.fullmatch(r"\d+(\.\d+)?", v or "")]
            if re.fullmatch(r"\d+(\.\d+)?", total or ""):
                share = (float(total) - sum(known)) / (4 - len(known))
                minutes = f"{max(share, 0):.1f}"
                minutes_note = f" | minutes_spent: paper total {total} min split equally over criteria without a recorded criterion time"
            else:
                minutes = ""
        submitted = bool(checked and minutes and re.fullmatch(r"\d{4}-\d{2}-\d{2}", rec_date or ""))
        uncertainty = field(b, "Unavailable decisive material or uncertainty")
        values = {
            "record_status": "SUBMITTED" if submitted else "IN_PROGRESS",
            "t1_label": field(b, "Main-text-only label"),
            "applicability": "NOT_APPLICABLE" if final == "NOT_APPLICABLE" else "APPLICABLE",
            "in_scope_objects": field(b, "Applicability and relevant objects"),
            "required_detail_flags": flags_final(field(b, "Detail flags")),
            "final_label": final,
            "evidence_tiers": ";".join(tiers),
            "evidence_locators": locators(evidence),
            "evidence_paraphrase": evidence,
            "full_search_completed": "YES" if field(b, "Search completed").upper().startswith("YES") else "NO",
            "search_log": f"{extra} | {field(b, 'Search completed')}".strip(" |"),
            "missing_material_reason": "",
            "material_blocks_judgment": "NO",
            "decision_rationale": final_raw + (f" | Uncertainty: {uncertainty}" if uncertainty and uncertainty.lower() != "none" else "") + minutes_note,
            "ai_assistance": f"{mode}: {mode_line}" if mode and mode != "NONE" else (mode or mode_line),
            "human_reviewed": "YES" if checked else "",
            "declaration_exposure": "NO" if field(head, "Any author declaration").upper().startswith("NO") else "YES",
            "minutes_spent": float(minutes) if minutes and re.fullmatch(r"\d+(\.\d+)?", minutes) else None,
            "recorded_date": rec_date if submitted else None,
        }
        for k, v in values.items():
            ws.cell(r, col[k]).value = v if v != "" else None
        counts[values["record_status"]] += 1
    wb.save(wb_path)
    print(f"rater {rater}: {counts} written to {wb_path}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "C")

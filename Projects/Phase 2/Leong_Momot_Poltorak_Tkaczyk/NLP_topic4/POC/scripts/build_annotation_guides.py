"""Build navigable annotation guides from existing inputs; preserve human notes/ratings.

Historical mappings are working references until the team confirms its consolidation.
No author declarations or proposed content labels are copied into the guides.
"""
from __future__ import annotations

import csv
import hashlib
import html
import json
import os
import re
from pathlib import Path
from urllib.parse import quote
from xml.sax.saxutils import escape as xml_escape
from zipfile import ZipFile, ZIP_DEFLATED

ROOT = Path(__file__).resolve().parents[1]
DETAILS = {
    "L": [("L-a", "Dedicated Limitations section, where the historical edition requires one."), ("L-b", "At least one specific limitation of this work; a heading or generic future work alone is insufficient.")],
    "D": [("D-a", "Identify and check attribution for every central reused dataset."), ("D-b", "Identify and check attribution for every central pretrained model.")],
    "E": [("E-a", "For each main experiment, locate the data split and training/inference procedure."), ("E-b", "Locate the hyperparameter-search procedure, or an explicit statement that none was run."), ("E-c", "Locate the final method-appropriate hyperparameter/decoding settings.")],
    "H": [("H-a", "First establish whether this work conducted a new human study; if so, locate full participant-facing instructions for each study.")],
}
LABELS = [
    ("COMPLETE", "All applicable required details are supported for every in-scope object."),
    ("PARTIAL", "Some required content is supported, but some details or object coverage are incomplete."),
    ("ABSENT", "The criterion applies and no required content was found after the agreed available scope was searched."),
    ("UNCLEAR", "Applicability, interpretation, or decisive evidence access cannot be resolved."),
    ("NOT_APPLICABLE", "The relevant activity or objects are absent; give a reason. L always applies."),
]
STYLE = """body{font:16px/1.55 system-ui,Segoe UI,sans-serif;color:#172b3a;background:#f5f7fa;margin:0}main{max-width:1050px;margin:30px auto;padding:26px;background:white;border-radius:12px}h1{font-size:28px;line-height:1.25}h2{font-size:21px;margin-top:30px}h3{font-size:18px}a{color:#0759a1}table{border-collapse:collapse;width:100%;margin:14px 0}th,td{padding:10px;border:1px solid #dce3ea;vertical-align:top;text-align:left}th{background:#eef3f7}.notice{background:#fff5d6;border-left:4px solid #b88200;padding:14px}.card{border:1px solid #dce3ea;border-radius:8px;padding:18px;margin:18px 0}.muted{color:#536675;font-size:14px}.button{display:inline-block;background:#0759a1;color:white;padding:10px 14px;border-radius:6px;margin:5px 10px 5px 0;text-decoration:none}.tag{font-size:13px;font-weight:600}summary{cursor:pointer;font-weight:600}code{background:#eef3f7;padding:1px 4px}li{margin:7px 0}@media print{body{background:white}main{padding:0;margin:0;max-width:none}.button{background:white;color:#0759a1;border:1px solid}.card{break-inside:avoid}details{display:block}}"""


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def href(start: Path, target: Path, fragment=""):
    return quote(os.path.relpath(target, start.parent).replace("\\", "/"), safe="/.") + fragment


def link(start, target, label, fragment="", button=False):
    return f'<a class="{"button" if button else ""}" href="{html.escape(href(start, target, fragment), quote=True)}">{html.escape(label)}</a>'


def page(title, body):
    return f'<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>{html.escape(title)}</title><style>{STYLE}</style></head><body><main>{body}</main></body></html>'


def paragraphs(text):
    return "".join(f"<p>{html.escape(part.strip())}</p>" for part in text.split("\n\n") if part.strip())


def notes_template(paper, slot, snapshot):
    lines = [f"MY ANNOTATION NOTES — {paper['paper_id']} ({slot})", "", "Fill your own copy only. These notes are not submitted ratings.", "Rater: ____", "Codebook: POC-0.1; historical mappings PROVISIONAL pending team consolidation.", f"Requirement-register snapshot: {snapshot}", "Paper reading time (total minutes; do not count the same time four times): ____", "AI assistance used (tools/purpose, or NONE): ____", "Any author declaration accidentally seen? NO / YES + explanation: ____", ""]
    for c in "LDEH":
        flags = ";".join(f"{key}=" for key, _ in DETAILS[c])
        lines += [f"{c} — {paper['paper_id']}", "Applicability and relevant objects/studies: ____", "Main-text-only label (before appendices): ____", f"Detail flags ({flags}): ____", "Evidence: PDF page + section/file; brief paraphrase: ____", "Additional scope searched (appendix/explicitly relevant linked file): ____", "Search completed? YES / NO; sections searched if evidence missing: ____", "Unavailable decisive material or uncertainty: ____", "Final-scope draft label + reason: ____", "Criterion-specific time if recorded: ____", ""]
    lines += ["I personally checked the cited PDF/evidence: YES / NO", "Date: ____", "", "Keep labels provisional while historical requirements are being consolidated.", "A confirmed note can later be transcribed into your own workbook without losing", "the original decision. Do not copy another rater's judgments or invent review/time."]
    return "\n".join(lines) + "\n"


TEAM_SECTIONS = [
    ("Team annotation guide", ["Purpose: inspect a small ACL/EACL paper sample and record evidence for four selected reporting categories. Historical venue/year requirements determine what can be called compliance. The ten papers are development material, not the final evaluation sample."]),
    ("1. Open your starting page", ["Open POC/START_A.html, START_B.html, START_C.html or START_D.html for your rater code. A is Marcus. Everyone has five papers, with four criterion judgments per paper. Each paper is read by two different people.", "Begin with the trial only: A/B read 2023.acl-long.308; C/D read 2026.eacl-long.59. Work separately before discussing answers. The trial counts toward your five papers."]),
    ("2. Read the paper guide and assessment PDF", ["Open the paper guide from your starting page. It puts working historical requirement summaries, evidence checks, source links and page hints together. Then use its Open assessment PDF button. Do not open original PDFs, checklists/declaration files or another person's notes while making your initial judgments.", "The requirements are currently provisional. A teammate is consolidating the historical sources. You can collect evidence now, but keep labels as draft until the team agrees the applicable rules and version. When rules change, recheck affected cases. Do not invent a requirement for an unresolved mapping."]),
    ("3. Check the four categories", ["L — Limitations: locate a dedicated section where historically required, and a specific limitation of this work.", "D — Dataset/model attribution: list every central reused dataset and pretrained model, then check each attribution.", "E — Experimental settings: list main experiments; locate splits/procedures, search or explicit no-search account, and final settings.", "H — Instructions to human participants: establish whether this work ran a new human study. If so, find full instructions for each study. Merely reusing human-labelled data does not make H applicable.", "These checks come from test6.tex. They operationalise selected historical requirements; extra research checks must not be presented as mandatory venue rules. Evidence-completeness labels alone are not final policy-violation verdicts."]),
    ("4. Record evidence first", ["Open My notes for that paper in VS Code or Notepad; fill your own per-rater file. If a browser displays it as read-only text, open the same file from annotation/notes/<your code>/ in your editor. List relevant datasets/models, experiments and human studies. Save a main-text-only label before reading appendices, then record the final-scope draft label after the agreed evidence search.", "For each category record page/section, a short paraphrase, detail flags, rationale and uncertainty. T1 is main text; T2 is appendices/non-declaration Anthology supplements; T3 is external material explicitly linked for that detail. A general code link is not automatic evidence for every missing item. Note actual time and assistance; do not duplicate a whole paper's reading time as four separate full-duration tasks."]),
    ("5. Choose a draft label", [f"{name}: {meaning}" for name, meaning in LABELS] + ["For ABSENT, record the sections/files searched. Missing decisive referenced material can mean UNCLEAR rather than ABSENT. For NOT_APPLICABLE, explain which relevant activity did not occur. A few keyword hits cannot establish complete coverage."]),
    ("6. Use AI transparently", ["AI evidence suggestions and reading guides can help navigation, but verify every passage in the PDF. Record AI_ASSISTED_EVIDENCE plus the tool and purpose when used. Shared suggestions can influence agreement; disclose assistance instead of describing the process as unassisted coding. Do not treat AI-suggested labels as human judgments.", "Work independently from your paired rater. Your own confirmation of source inspection is needed. Do not mark another person's work as reviewed, and do not estimate hours as though they were actual recorded time."]),
    ("7. Finish the trial, then compare", ["Keep your notes and original workbook judgments. Once requirements and the codebook are agreed, transcribe or confirm the four records in your own rater workbook and run validation. Existing workbook records are preserved; a note file is a drafting aid, not an extra independent observation.", "Only after both initial copies are submitted should the team compare them. A member who rated neither copy records adjudication separately with a reason. Calculate agreement from original ratings, not consensus labels. Reveal and compare authors' checklist declarations only after evidence judgments are final.", "Resolve trial ambiguities before continuing through the remaining eight papers. If a rule changes, version it and recheck affected trial ratings. The coordinator maintains the requirement register, adjudication table and post-adjudication declarations."]),
    ("Quick record example — format only", ["E / main-text label: [your judgment] / final draft label: [your judgment] / E-a=[flag];E-b=[flag];E-c=[flag] / PDF page and section / why the evidence meets or misses a detail / missing material / actual time. This is an empty format, not a proposed answer."]),
]


def write_docx(path, sections):
    # Minimal standards-based Word document, using only the Python standard library.
    body = []
    for i, (heading, texts) in enumerate(sections):
        style = "Title" if i == 0 else "Heading1"
        body.append(f'<w:p><w:pPr><w:pStyle w:val="{style}"/></w:pPr><w:r><w:t>{xml_escape(heading)}</w:t></w:r></w:p>')
        for text in texts:
            body.append(f'<w:p><w:r><w:t xml:space="preserve">{xml_escape(text)}</w:t></w:r></w:p>')
    document = '<?xml version="1.0" encoding="UTF-8" standalone="yes"?><w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body>' + "".join(body) + '<w:sectPr><w:pgSz w:w="11906" w:h="16838"/><w:pgMar w:top="1000" w:right="1100" w:bottom="1000" w:left="1100"/></w:sectPr></w:body></w:document>'
    styles = '<?xml version="1.0" encoding="UTF-8"?><w:styles xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:docDefaults><w:rPrDefault><w:rPr><w:rFonts w:ascii="Calibri" w:hAnsi="Calibri"/><w:sz w:val="22"/></w:rPr></w:rPrDefault><w:pPrDefault><w:pPr><w:spacing w:after="110"/></w:pPr></w:pPrDefault></w:docDefaults><w:style w:type="paragraph" w:default="1" w:styleId="Normal"><w:name w:val="Normal"/></w:style><w:style w:type="paragraph" w:styleId="Title"><w:name w:val="Title"/><w:rPr><w:b/><w:sz w:val="36"/></w:rPr></w:style><w:style w:type="paragraph" w:styleId="Heading1"><w:name w:val="heading 1"/><w:pPr><w:keepNext/></w:pPr><w:rPr><w:b/><w:sz w:val="26"/></w:rPr></w:style></w:styles>'
    with ZipFile(path, "w", ZIP_DEFLATED) as z:
        z.writestr("[Content_Types].xml", '<?xml version="1.0"?><Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"><Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/><Default Extension="xml" ContentType="application/xml"/><Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/><Override PartName="/word/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.styles+xml"/></Types>')
        z.writestr("_rels/.rels", '<?xml version="1.0"?><Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/></Relationships>')
        z.writestr("word/document.xml", document)
        z.writestr("word/styles.xml", styles)
        z.writestr("word/_rels/document.xml.rels", '<?xml version="1.0"?><Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Id="rIdStyles" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles" Target="styles.xml"/></Relationships>')


def main():
    manifest = {r["paper_id"]: r for r in read_csv(ROOT / "data" / "manifest.csv")}
    assignments = read_csv(ROOT / "annotation" / "assignments.csv")
    mappings = {r["policy_mapping_id"]: r for r in read_csv(ROOT / "rubric" / "policy_register.csv")}
    criteria = {r["criterion"]: r for r in read_csv(ROOT / "rubric" / "criteria.csv")}
    snapshot = hashlib.sha256((ROOT / "rubric" / "policy_register.csv").read_bytes()).hexdigest()[:12]
    output_count = 0
    for assignment in assignments:
        pid = assignment["paper_id"]
        paper = manifest[pid]
        folder = ROOT / "evidence" / pid
        folder.mkdir(exist_ok=True, parents=True)
        old_guide = folder / "annotation_guide.txt"
        notes_source = folder / "paper_notes.txt"
        if old_guide.exists() and not notes_source.exists() and not old_guide.read_text(encoding="utf-8").startswith("ANNOTATION GUIDE —"):
            notes_source.write_bytes(old_guide.read_bytes())
        guide = folder / "annotation_guide.html"
        pdf = ROOT / "data" / "assessment" / pid / "assessment.pdf"
        candidate_file = folder / "candidates.json"
        hints = json.loads(candidate_file.read_text(encoding="utf-8")) if candidate_file.exists() else {}
        nav = " ".join(link(guide, ROOT / f"START_{r}.html", f"Rater {r} start") for r in assignment["rater_1"] + assignment["rater_2"])
        body = f'<p>{nav}</p><h1>{html.escape(pid)}</h1><p>{html.escape(paper["title"])}</p><p>{html.escape(paper["venue"])} {html.escape(paper["year"])} · {assignment["slot_id"]} · Assigned independently to {assignment["rater_1"]}/{assignment["rater_2"]}</p>'
        body += '<div class="notice"><strong>Working requirements — awaiting teammate consolidation.</strong> These summaries are AI-source-checked reference mappings, not final team-approved rules. Collect evidence now; keep labels provisional. Missing or partial historical mappings cannot support a policy-violation conclusion. The evidence checks below come from codebook POC-0.1 and must not all be assumed mandatory merely because they appear here.</div>'
        body += link(guide, pdf, "Open assessment PDF", button=True) + link(guide, ROOT / "TEAM_ANNOTATION_GUIDE.docx", "Team guide (Word)", button=True)
        body += '<h2>Reading order</h2><ol><li>Read the working rule and evidence checks for L/D/E/H below.</li><li>Read the main text and save your main-text-only judgments.</li><li>Inspect appendices and explicitly relevant supplementary material; save final-scope draft judgments.</li><li>Use your own notes link from your rater start page. Keep authors’ declarations and your partner’s answers hidden.</li></ol>'
        if notes_source.exists():
            body += '<details><summary>Paper-specific reading notes (AI assistance)</summary>' + paragraphs(notes_source.read_text(encoding="utf-8")) + '</details>'
        elif pid == "2026.eacl-long.59":
            notes = (ROOT / "rubric" / "trial_2026.eacl-long.59_notes.md").read_text(encoding="utf-8")
            body += '<details><summary>Reviewed page navigation (AI assistance)</summary><pre style="white-space:pre-wrap">' + html.escape(notes) + '</pre></details>'
        plain = [f"ANNOTATION GUIDE — {pid}", paper["title"], f"{paper['venue']} {paper['year']} | {assignment['slot_id']} | Raters {assignment['rater_1']}/{assignment['rater_2']}", "", "Open annotation_guide.html beside this file for clickable PDF, source and rule links.", "Historical requirements are PROVISIONAL pending teammate consolidation.", "Record evidence now; keep labels draft. No human labels are prefilled.", f"Register snapshot: {snapshot}. Codebook: POC-0.1.", ""]
        for c in "LDEH":
            item = mappings[f"{paper['venue']}{paper['year']}_{c}"]
            spec = criteria[c]
            status = item["mapping_status"]
            source = item.get("source_url", "")
            summary = item.get("requirement_paraphrase") or "No reliable historical mapping established. Collect descriptive evidence; leave historical compliance unresolved."
            body += f'<section class="card" id="{c}"><h2>{c} — {html.escape(spec["name"])}</h2><p><strong>Working historical requirement:</strong> {html.escape(summary)}</p><p class="tag">{html.escape(status)} · Human confirmation: {html.escape(item["human_confirmed"])}</p>'
            if source and ".checklist." not in source and "/attachments/" not in source:
                body += f'<p><a href="{html.escape(source, quote=True)}">Official/historical source</a> · {html.escape(item.get("source_locator", ""))}</p>'
            body += '<details><summary>Version and mapping qualification</summary>' + paragraphs(item.get("source_version", "") + "\n\n" + item.get("notes", "")) + '</details>'
            body += '<h3>Evidence checks from our codebook</h3><ul>' + "".join(f'<li><strong>{key}</strong>: {html.escape(text)}</li>' for key, text in DETAILS[c]) + '</ul>'
            body += f'<p><strong>Applies when:</strong> {html.escape(spec["applicability"])}.</p><p class="muted">Mapping caution: {html.escape(spec["mapping_caution"])}. Historical obligation and author-declaration question availability are separate.</p>'
            body += '<details><summary>Draft-label decision rules</summary>' + "".join(f'<p><strong>{label}</strong>: {html.escape(spec[field])}</p>' for label, field in [("COMPLETE", "complete_rule"), ("PARTIAL", "partial_rule"), ("ABSENT", "absent_rule"), ("UNCLEAR", "unclear_rule"), ("NOT_APPLICABLE", "na_rule")]) + '</details>'
            entries = hints.get(c, [])
            body += '<p><strong>Suggested pages to inspect:</strong> ' + (", ".join(link(guide, pdf, str(e["pdf_page"]), f'#page={e["pdf_page"]}') for e in entries) or "No candidate found; inspect the relevant sections yourself.") + '</p>'
            body += '<details><summary>Unverified evidence suggestions — record AI-assisted use</summary>' + "".join(f'<p><strong>PDF page {e["pdf_page"]}</strong>: {html.escape(e["text"])}</p>' for e in entries) + '<p>These snippets are navigation aids. They cannot establish completeness, applicability or absence.</p></details></section>'
            plain += [f"{c} — {spec['name']}", f"WORKING HISTORICAL REQUIREMENT: {summary}", f"Status: {status}; human confirmation: {item['human_confirmed']}", f"Source: {source}", f"Source version: {item.get('source_version', '')}", "EVIDENCE CHECKS (research codebook; check historical scope):"]
            plain += [f"  {key}: {text}" for key, text in DETAILS[c]]
            plain += [f"Mapping caution: {spec['mapping_caution']}", "Candidate PDF pages: " + ", ".join(str(e["pdf_page"]) for e in entries), ""]
        body += '<h2>Finish your own draft</h2><p>Keep page/section references, short paraphrases, object lists, uncertainties, assistance and actual time. A missing decisive referenced file can mean UNCLEAR. Use your own per-rater notes/workbook; compare answers only after independent submission.</p>'
        body += link(guide, ROOT / "rubric" / "codebook.md", "Full codebook") + " · " + link(guide, ROOT / "rubric" / "historical_mapping_notes.md", "Historical qualifications") + f'<p class="muted">Generated from existing sources; register snapshot {snapshot}. No requirement register, rating workbook or existing human note is changed.</p>'
        guide.write_text(page(f"Annotation: {pid}", body), encoding="utf-8")
        if notes_source.exists():
            plain += ["PAPER-SPECIFIC READING NOTES", notes_source.read_text(encoding="utf-8")]
        old_guide.write_text("\n".join(plain), encoding="utf-8")
        for r in assignment["rater_1"] + assignment["rater_2"]:
            notes_path = ROOT / "annotation" / "notes" / r / f"{pid}.txt"
            notes_path.parent.mkdir(parents=True, exist_ok=True)
            if not notes_path.exists():
                notes_path.write_text(notes_template(paper, assignment["slot_id"], snapshot), encoding="utf-8")
        output_count += 1
    for rater in "ABCD":
        start = ROOT / f"START_{rater}.html"
        mine = [a for a in assignments if rater in (a["rater_1"], a["rater_2"])]
        body = f'<h1>Your annotation workspace — rater {rater}</h1><p>{"Marcus · " if rater == "A" else ""}Five paper readings · four criteria per paper · keep your own decisions independent.</p>'
        body += '<div class="notice">A teammate is consolidating the historical requirements. The paper guides include our current provisional summaries and sources. Start collecting evidence; keep labels draft until the team confirms the applicable rules. Do not change the requirement register yourself just to resolve an ambiguous case.</div>'
        body += '<h2>Start with three files</h2><ol><li>Read the short team guide once.</li><li>Open your trial paper guide, then use its assessment PDF link.</li><li>Fill your own notes file. The workbook is for confirmed/transcribed records later.</li></ol>'
        body += link(start, ROOT / "TEAM_ANNOTATION_GUIDE.docx", "Team guide — Word", button=True) + link(start, ROOT / "TEAM_ANNOTATION_GUIDE.html", "Read team guide here", button=True)
        body += '<h2>Your papers, in order</h2><p>Complete the trial first. Review ambiguities before starting the other four. Edit My notes in VS Code or Notepad; if the browser only displays the text, open that file from <code>annotation/notes/' + rater + '/</code> in your editor.</p>'
        for a in mine:
            pid = a["paper_id"]
            paper = manifest[pid]
            body += f'<article class="card"><p class="tag">{a["slot_id"]} · {"START HERE — TRIAL" if a["trial"] == "YES" else "AFTER TRIAL REVIEW"}</p><h3>{html.escape(paper["title"])}</h3><p>{pid} · {paper["venue"]} {paper["year"]}</p>'
            body += link(start, ROOT / "evidence" / pid / "annotation_guide.html", "1. Paper guide", button=True)
            body += link(start, ROOT / "data" / "assessment" / pid / "assessment.pdf", "2. Assessment PDF", button=True)
            body += link(start, ROOT / "annotation" / "notes" / rater / f"{pid}.txt", "3. My notes", button=True) + '</article>'
        body += '<h2>When the draft is ready</h2><p>Send your own observations in chat for help applying the criteria, or transcribe into your workbook after confirming the rule version. Record AI assistance. Author declarations stay hidden until evidence judgments are final.</p>'
        body += link(start, ROOT / "annotation" / "per_rater" / f"rater_{rater}.xlsx", f"My existing workbook — {rater}", button=True) + link(start, ROOT / "rubric" / "codebook.md", "Full codebook if needed")
        body += '<p class="muted">No annotation labels or human-review confirmations have been filled by this workspace generator. Existing notes and workbooks are preserved.</p>'
        start.write_text(page(f"Rater {rater} annotation workspace", body), encoding="utf-8")
    team_text = "\n\n".join(heading + "\n" + "\n\n".join(texts) for heading, texts in TEAM_SECTIONS) + "\n"
    (ROOT / "TEAM_ANNOTATION_GUIDE.txt").write_text(team_text, encoding="utf-8")
    write_docx(ROOT / "TEAM_ANNOTATION_GUIDE.docx", TEAM_SECTIONS)
    body = "".join((f'<h1>{html.escape(h)}</h1>' if i == 0 else f'<h2>{html.escape(h)}</h2>') + paragraphs("\n\n".join(texts)) for i, (h, texts) in enumerate(TEAM_SECTIONS))
    (ROOT / "TEAM_ANNOTATION_GUIDE.html").write_text(page("Team annotation guide", body), encoding="utf-8")
    print(json.dumps({"paper_guides": output_count, "rater_start_pages": 4, "separate_draft_notes": 20, "team_guide_formats": ["docx", "html", "txt"], "requirement_snapshot": snapshot, "human_files_overwritten": False}, indent=2))


if __name__ == "__main__":
    main()

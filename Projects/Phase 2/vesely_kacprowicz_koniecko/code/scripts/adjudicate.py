"""Adjudicate annotator disagreements in data/questions/questions.json.

The validator (python -m src.questions) rejects an item whose annotators
disagree on answerability until adjudicated_by is filled. This script is the
one place that fills it, so every adjudication leaves the same trace: the
final label, who decided, and a dated note saying why.

Usage, from the repository root:

  python scripts/adjudicate.py html [path.html]
      Writes a self-contained page with every disputed item, the cited slides
      rendered as images with the quote lines highlighted (PyMuPDF; the text
      layer is folded underneath for copying) and a decision form. Open it in
      a browser, decide, export decisions.json, then run `apply`. Default
      path: outputs/adjudication_<today>.html, which git ignores: the page
      carries course material and must not be committed or uploaded anywhere.

  python scripts/adjudicate.py apply decisions.json
      Writes the decisions exported from the page into questions.json, with
      the same rules as `set`, and reports what each item still lacks.

  python scripts/adjudicate.py list
      Disputed items that still have no adjudicated_by, one line each.

  python scripts/adjudicate.py show WK001
      Everything recorded about one item in the terminal, with the cited page
      text if the lecture PDFs are in data/course_files/.

  python scripts/adjudicate.py set WK001 partial --by MV --note "why"
      [--point "+supported fact"] [--point "-unsupported fact"] [--drop-evidence]
      Records one decision by hand. Answer points are appended, "+" supported
      and "-" unsupported. An unanswerable label needs no spans and no
      supported points: pass --drop-evidence to clear them (quotes move into
      notes).

  python scripts/adjudicate.py status
      Every disputed item and what still blocks the validator for it.

  python scripts/adjudicate.py worksheet [path.md]
      Markdown worksheet of all disputed items, for reading offline.

Add --file other.json before the command to work on a copy.

The course corpus is sensitive (config.SENSITIVE_CORPORA): everything here
runs locally and nothing leaves the machine.
"""

import argparse
import base64
import datetime
import html
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config  # noqa: E402
from src.questions import check_item, collapse_whitespace  # noqa: E402

LABELS = config.ANSWERABILITY_CLASSES


# --- file handling ---------------------------------------------------------

_NEWLINE = "\n"


def load(path):
    with open(path, "rb") as handle:
        raw = handle.read()
    # Remember the file's line endings: a Windows checkout may hold CRLF, and
    # rewriting it with LF would turn a one-item change into a 5000-line diff.
    global _NEWLINE
    _NEWLINE = "\r\n" if b"\r\n" in raw else "\n"
    return json.loads(raw.decode("utf-8"))


def save(path, data):
    # Same serialisation the file already uses (indent 2, ASCII escapes,
    # trailing newline), so a git diff shows the adjudication and nothing else.
    text = json.dumps(data, ensure_ascii=True, indent=2) + "\n"
    with open(path, "w", encoding="utf-8", newline=_NEWLINE) as handle:
        handle.write(text)


# --- item helpers ----------------------------------------------------------

def labels_of(item):
    return {a["annotator"]: a["answerability"] for a in item.get("annotations") or []}


def is_disputed(item):
    return len(set(labels_of(item).values())) > 1


def disputed(items):
    return [it for it in items if is_disputed(it)]


def find(items, item_id):
    matches = [it for it in items if it.get("id") == item_id]
    if not matches:
        raise ValueError(f"no item with id {item_id}")
    if len(matches) > 1:
        raise ValueError(
            f"id {item_id} occurs {len(matches)} times; fix the duplicate id in the "
            f"file before adjudicating it"
        )
    return matches[0]


def item_problems(item):
    """Validator errors and warnings for one item, without corpus pages."""
    errors, warnings = [], []
    check_item(item, {}, errors, warnings)
    return errors, warnings


def annotator_names(items):
    names = set()
    for it in items:
        names.update(labels_of(it))
    return sorted(names)


def quote_lines(quote):
    return [collapse_whitespace(l) for l in str(quote).splitlines() if collapse_whitespace(l)]


# --- page text -------------------------------------------------------------

_PAGE_CACHE = {}


def page_texts(doc_name):
    """Page number -> text for one lecture, or None if the PDF is absent.

    Display only. PyMuPDF keeps slide text in reading order and renders
    formulas closer to what annotators copied (188/192 quotes resolve
    line-wise against it, 177 against pypdf), so it is preferred when present.
    The pipeline and validator still use src.documents (pypdf).
    """
    if doc_name in _PAGE_CACHE:
        return _PAGE_CACHE[doc_name]
    path = config.COURSE_FILES_DIR / doc_name
    if not path.exists():
        _PAGE_CACHE[doc_name] = None
        return None
    try:
        import fitz
        pages = {i + 1: page.get_text("text") for i, page in enumerate(fitz.open(path))}
    except ImportError:
        from src.documents import read_pdf
        pages = {p["page"]: p["text"] for p in read_pdf(path)}
    _PAGE_CACHE[doc_name] = pages
    return pages


def line_is_quoted(page_line, qlines):
    """A page line counts as quoted if it contains a quote line or is a
    sizeable piece of one (a quote line may wrap over two page lines)."""
    return any(q in page_line or (len(page_line) >= 4 and page_line in q) for q in qlines)


RENDER_ZOOM = 2.0  # 72 dpi * 2 = 144 dpi; a 16:9 slide becomes about 1920 px wide


def render_page_image(doc_name, page_no, quote):
    """Render one slide to PNG with the quote lines highlighted on the image.

    Returns (base64 png, lines located, lines total) or None when PyMuPDF or
    the PDF is absent. The document is reopened for every render so highlights
    from one span never leak into another span's picture of the same page.
    """
    try:
        import fitz
    except ImportError:
        return None
    path = config.COURSE_FILES_DIR / doc_name
    if not path.exists():
        return None
    doc = fitz.open(path)
    if not 1 <= page_no <= doc.page_count:
        return None
    page = doc[page_no - 1]
    qlines = quote_lines(quote)
    located = 0
    for q in qlines:
        rects = page.search_for(q)
        if not rects and len(q) > 60:
            # A long stitched line may wrap on the slide; try its halves.
            half = len(q) // 2
            cut = q.rfind(" ", 0, half)
            cut = cut if cut > 0 else half
            rects = page.search_for(q[:cut].strip()) + page.search_for(q[cut:].strip())
        if rects:
            located += 1
            for r in rects:
                page.add_highlight_annot(r)
    pix = page.get_pixmap(matrix=fitz.Matrix(RENDER_ZOOM, RENDER_ZOOM), alpha=False)
    png = pix.tobytes("png")
    doc.close()
    return base64.b64encode(png).decode("ascii"), located, len(qlines)


# --- the decision itself ---------------------------------------------------

def parse_point(raw):
    raw = str(raw).strip()
    if len(raw) < 2 or raw[0] not in "+-":
        raise ValueError(f'answer point must start with "+" (supported) or "-" (unsupported): {raw!r}')
    return {"text": raw[1:].strip(), "supported": raw[0] == "+"}


def next_point_id(points):
    used = {p.get("point_id") for p in points}
    n = len(points) + 1
    while f"p{n}" in used:
        n += 1
    return f"p{n}"


def apply_decision(item, label, by, note, points=(), drop_evidence=False, force=False):
    """Record one adjudication on the item, in place. Returns info lines.
    Raises ValueError when the decision cannot be applied as given."""
    if label not in LABELS:
        raise ValueError(f"label must be one of {LABELS}, got {label!r}")
    if not by:
        raise ValueError("adjudicator initials are required")
    if not is_disputed(item) and not force:
        raise ValueError(
            f"annotators agree ({labels_of(item)}); adjudicated_by is only for "
            f"disagreements. Use force to overrule them anyway."
        )
    if item.get("adjudicated_by") and not force:
        raise ValueError(
            f"already adjudicated by {item['adjudicated_by']} as "
            f"{item['answerability']!r}. Use force to change it."
        )

    info = []
    labs = labels_of(item)
    if label not in labs.values():
        info.append(f"note: {label!r} is neither annotator's label ({labs})")

    new_points = [parse_point(p) for p in points]  # validate all before touching the item
    item_points = item.setdefault("answer_points", [])
    for point in new_points:
        item_points.append({"point_id": next_point_id(item_points), **point})

    spans = item.get("spans") or []
    supported = [p for p in item_points if p.get("supported")]
    note_parts = [str(note).strip()] if str(note).strip() else []
    if label == "unanswerable" and (spans or supported):
        if not drop_evidence:
            raise ValueError(
                f"unanswerable needs no spans and no supported points, but the item has "
                f"{len(spans)} span(s) and {len(supported)} supported point(s). Use "
                f"drop_evidence to clear them (quotes are kept in notes) or choose another label."
            )
        if spans:
            kept = "; ".join(
                f"{s['doc_name']} p.{s['page']}: {collapse_whitespace(s['quote'])}" for s in spans
            )
            note_parts.append(f"evidence considered and rejected: {kept}")
            item["spans"] = []
            info.append(f"{len(spans)} span(s) moved into notes")
        for p in supported:
            p["supported"] = False
        if supported:
            note_parts.append(f"{len(supported)} answer point(s) marked unsupported")
            info.append(f"{len(supported)} point(s) marked unsupported")

    today = datetime.date.today().isoformat()
    item["answerability"] = label
    item["adjudicated_by"] = by
    stamp = (f"[adjudicated {today} by {by}] " + " ".join(note_parts)).rstrip()
    existing = (item.get("notes") or "").rstrip()
    item["notes"] = f"{existing}\n{stamp}" if existing else stamp
    return info


def report_problems(item, indent="  "):
    errors, warnings = item_problems(item)
    if not errors and not warnings:
        print(f"{indent}item passes every per-item rule of the validator")
        return
    for e in errors:
        print(f"{indent}ERROR   {e}")
    for w in warnings:
        print(f"{indent}warning {w}")


# --- terminal commands -----------------------------------------------------

def cmd_list(data, args):
    items = disputed(data["items"])
    names = annotator_names(items)
    pending = [it for it in items if not it.get("adjudicated_by")]
    print(f"{len(items)} disputed items, {len(pending)} still to adjudicate\n")
    header = f"{'id':7}" + "".join(f"{n:14}" for n in names) + "question"
    print(header)
    print("-" * len(header))
    for it in pending:
        labs = labels_of(it)
        row = f"{it['id']:7}" + "".join(f"{labs.get(n, '-'):14}" for n in names)
        print(row + it["question"])
    if len(pending) < len(items):
        print("\nalready adjudicated:")
        for it in items:
            if it.get("adjudicated_by"):
                print(f"  {it['id']:7}{it['answerability']:14}by {it['adjudicated_by']}")


def print_item(item):
    print("=" * 88)
    print(f"{item['id']}   final: {item.get('answerability') or '(none)'}   "
          f"adjudicated_by: {item.get('adjudicated_by') or '(none)'}   "
          f"split: {item.get('split') or '(none)'}")
    print(f"Q: {item['question']}")
    print("annotators:")
    for a in item.get("annotations") or []:
        print(f"  {a['annotator']:4} {a['answerability']:14} {a.get('date', '')}")
    if item.get("notes"):
        print("notes:")
        for line in str(item["notes"]).splitlines():
            print(f"  {line}")
    points = item.get("answer_points") or []
    print(f"answer points ({len(points)}):")
    for p in points:
        flag = "+" if p.get("supported") else "-"
        print(f"  {flag} {p.get('point_id', '?')}: {p.get('text', '')}")
    spans = item.get("spans") or []
    print(f"evidence spans ({len(spans)}):")
    for s in spans:
        print(f"  {s['doc_name']} p.{s['page']}: {collapse_whitespace(s['quote'])}")


def print_pages(item):
    for s in item.get("spans") or []:
        pages = page_texts(s["doc_name"])
        if pages is None:
            print(f"\n[{s['doc_name']} is not in {config.COURSE_FILES_DIR}, page text not shown]")
            continue
        text = pages.get(s["page"])
        if text is None:
            print(f"\n[{s['doc_name']} has no page {s['page']}]")
            continue
        qlines = quote_lines(s["quote"])
        out, found = [], set()
        for line in text.splitlines():
            flat = collapse_whitespace(line)
            if flat and line_is_quoted(flat, qlines):
                out.append(f">>> {line}")
                found.update(q for q in qlines if q in flat or flat in q)
            else:
                out.append(f"    {line}")
        print(f"\n--- {s['doc_name']} p.{s['page']} ({len(found)}/{len(qlines)} quote lines found) ---")
        print("\n".join(out))


def cmd_show(data, args):
    try:
        item = find(data["items"], args.id)
    except ValueError as exc:
        sys.exit(str(exc))
    print_item(item)
    print_pages(item)
    if not is_disputed(item):
        print("\nannotators agree on this item; nothing to adjudicate")
    print("\nvalidator, as the item stands now:")
    report_problems(item)


def cmd_set(data, args):
    try:
        item = find(data["items"], args.id)
        info = apply_decision(item, args.label, args.by, args.note, args.point or [],
                              drop_evidence=args.drop_evidence, force=args.force)
    except ValueError as exc:
        sys.exit(f"{args.id}: {exc}")
    for line in info:
        print(line)
    save(args.file, data)
    print(f"{item['id']} -> {args.label} (by {args.by}), written to {args.file}")
    report_problems(item)


def cmd_apply(data, args):
    with open(args.decisions, encoding="utf-8") as handle:
        decisions = json.load(handle)
    if isinstance(decisions, dict):
        decisions = decisions.get("decisions", [])
    applied, skipped = 0, []
    for dec in decisions:
        item_id = dec.get("id", "?")
        try:
            item = find(data["items"], item_id)
            info = apply_decision(item, dec.get("label"), dec.get("by"), dec.get("note", ""),
                                  dec.get("points") or [], drop_evidence=bool(dec.get("drop_evidence")),
                                  force=args.force)
        except ValueError as exc:
            skipped.append((item_id, str(exc)))
            continue
        applied += 1
        print(f"{item_id} -> {dec['label']} (by {dec['by']})" + (f"; {'; '.join(info)}" if info else ""))
        report_problems(item, indent="    ")
    if applied:
        save(args.file, data)
        print(f"\n{applied} decision(s) written to {args.file}")
    for item_id, why in skipped:
        print(f"SKIPPED {item_id}: {why}")
    if skipped and not applied:
        sys.exit(1)


def cmd_status(data, args):
    items = disputed(data["items"])
    pending = 0
    for it in items:
        done = bool(it.get("adjudicated_by"))
        pending += not done
        state = f"by {it['adjudicated_by']}" if done else "PENDING"
        print(f"{it['id']:7}{(it.get('answerability') or '-'):14}{state:12}{labels_of(it)}")
        errors, warnings = item_problems(it)
        for e in errors:
            if "adjudicated_by is empty" in e or 'split ""' in e:
                continue  # the first is the point of this tool, the second is a later step
            print(f"        ERROR   {e.split(': ', 1)[-1]}")
        for w in warnings:
            print(f"        warning {w.split(': ', 1)[-1]}")
    print(f"\n{len(items)} disputed, {pending} pending. Splits are assigned separately once labels are final.")


def cmd_worksheet(data, args):
    items = disputed(data["items"])
    today = datetime.date.today().isoformat()
    out = Path(args.out) if args.out else config.QUESTIONS_FILE.parent / f"adjudication_{today}.md"
    names = annotator_names(items)
    lines = [
        f"# Adjudication worksheet, {today}",
        "",
        f"{len(items)} items where the annotators disagree on answerability. "
        f"Generated from `{config.QUESTIONS_FILE.name}` by `scripts/adjudicate.py worksheet`.",
        "",
        "Labels, as `data/questions/SCHEMA.md` defines them:",
        "",
        "- **answerable**: at least one evidence span and at least one supported answer point.",
        "- **partial**: at least one span; at least one supported *and* one unsupported point, "
        "so the gated answer can be judged on covering the supported points and flagging the gap.",
        "- **unanswerable**: no spans, no supported points.",
        "",
        "Record each call with "
        '`python scripts/adjudicate.py set <ID> <label> --by <initials> --note "<why>"`, '
        'adding `--point "+fact"` / `--point "-fact"` where the item still lacks answer points '
        "and `--drop-evidence` when the call is unanswerable.",
        "",
    ]
    for it in items:
        labs = labels_of(it)
        head = "  ".join(f"{n}: **{labs.get(n, '-')}**" for n in names)
        lines.append(f"## {it['id']}  ({head})")
        lines.append("")
        lines.append(f"**Q:** {it['question']}")
        lines.append("")
        if it.get("notes"):
            lines.append(f"**Annotator notes:** {' '.join(str(it['notes']).split())}")
            lines.append("")
        points = it.get("answer_points") or []
        lines.append(f"**Answer points:** {'none recorded' if not points else ''}")
        for p in points:
            box = "[x]" if p.get("supported") else "[ ]"
            lines.append(f"- {box} {p.get('point_id', '?')}: {p.get('text', '')}")
        lines.append("")
        spans = it.get("spans") or []
        lines.append(f"**Evidence spans:** {'none recorded' if not spans else ''}")
        for s in spans:
            lines.append(f"- {s['doc_name']} p.{s['page']}: \"{collapse_whitespace(s['quote'])}\"")
        lines.append("")
        if it.get("adjudicated_by"):
            lines.append(f"**Decision:** {it['answerability']} (by {it['adjudicated_by']})")
        else:
            lines.append("**Decision:** [ ] answerable  [ ] partial  [ ] unanswerable")
            lines.append("")
            lines.append("**Why:**")
        lines.append("")
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {out} ({len(items)} items)")


# --- the browser page ------------------------------------------------------

PAGE_CSS = """
:root { --bg:#f7f7f5; --card:#fff; --ink:#1d1d1b; --mute:#6b6b66; --line:#e2e2dd; --mark:#fff2a8; --ok:#2e7d32; --warn:#b26a00; }
* { box-sizing:border-box; }
body { margin:0; padding:18px 16px 60px; font:15px/1.45 system-ui,-apple-system,"Segoe UI",sans-serif; color:var(--ink); background:var(--bg); }
h1 { font-size:20px; margin:0 0 4px; }
.top { position:sticky; top:0; z-index:3; background:var(--bg); padding:10px 0 12px; border-bottom:1px solid var(--line); margin-bottom:18px; display:flex; flex-wrap:wrap; gap:12px 24px; align-items:center; }
.top .lead { color:var(--mute); font-size:13px; }
.top label { font-size:13px; color:var(--mute); }
.top input { font:inherit; padding:4px 8px; border:1px solid var(--line); border-radius:6px; width:70px; }
.progress { font-weight:600; }
.item { background:var(--card); border:1px solid var(--line); border-radius:10px; padding:16px 18px; margin:0 0 18px; }
.item.done { border-color:#bfe0c2; }
.item h2 { font-size:17px; margin:0 0 6px; display:flex; gap:12px; align-items:baseline; flex-wrap:wrap; }
.item h2 .id { font-family:ui-monospace,Consolas,monospace; color:var(--mute); font-weight:500; }
.labels { display:flex; gap:8px; flex-wrap:wrap; margin:6px 0 10px; }
.chip { font-size:13px; padding:2px 9px; border-radius:999px; border:1px solid var(--line); background:#fafaf8; }
.chip b { font-weight:600; }
.notes { color:var(--mute); font-size:14px; margin:0 0 10px; white-space:pre-wrap; }
.cols { display:grid; grid-template-columns:minmax(0,1.3fr) minmax(0,1fr); gap:18px; }
@media (max-width:900px) { .cols { grid-template-columns:1fr; } }
.ev h3, .form h3 { font-size:13px; text-transform:uppercase; letter-spacing:.04em; color:var(--mute); margin:12px 0 6px; }
.span { border:1px solid var(--line); border-radius:8px; margin:0 0 10px; }
.span summary { cursor:pointer; padding:7px 10px; font-size:14px; background:#fafaf8; border-radius:8px; }
.span summary .q { color:var(--mute); }
.page { padding:8px 12px 10px; font-size:14px; max-height:420px; overflow:auto; white-space:pre-wrap; border-top:1px solid var(--line); }
.page mark { background:var(--mark); padding:0 2px; }
.page .missing { color:var(--warn); }
.shot { margin:0; padding:8px 10px 4px; border-top:1px solid var(--line); overflow:auto; }
.shot img { display:block; max-width:100%; height:auto; border:1px solid var(--line); border-radius:4px; cursor:zoom-in; }
.shot.full img { max-width:none; cursor:zoom-out; }
.shot figcaption { margin:4px 0 2px; }
.textlayer { padding:0 10px 8px; }
.textlayer summary { cursor:pointer; }
.textlayer .page { border-top:0; max-height:260px; }
.pts { margin:0; padding-left:18px; font-size:14px; }
.pts .sup::marker { color:var(--ok); }
.pts .uns::marker { color:var(--warn); }
.form .radios { display:flex; gap:14px; flex-wrap:wrap; margin:0 0 8px; }
.form .radios label { display:flex; gap:6px; align-items:center; font-size:15px; }
.form textarea { width:100%; font:inherit; font-size:14px; padding:6px 8px; border:1px solid var(--line); border-radius:6px; resize:vertical; }
.form .hint { color:var(--mute); font-size:12.5px; margin:2px 0 8px; }
.form .state { font-size:13px; margin-top:4px; min-height:1.2em; }
.state.ok { color:var(--ok); } .state.warn { color:var(--warn); }
.export { background:var(--card); border:1px solid var(--line); border-radius:10px; padding:16px 18px; }
.export textarea { width:100%; min-height:160px; font:12.5px/1.4 ui-monospace,Consolas,monospace; border:1px solid var(--line); border-radius:6px; padding:8px; }
button { font:inherit; padding:7px 14px; border-radius:7px; border:1px solid #c9c9c3; background:#fff; cursor:pointer; }
button.primary { background:#1d1d1b; color:#fff; border-color:#1d1d1b; }
.row { display:flex; gap:10px; flex-wrap:wrap; align-items:center; margin:8px 0; }
.small { font-size:13px; color:var(--mute); }
"""

PAGE_JS = """
const KEY = 'adjudication:' + document.body.dataset.file;
const store = (() => { try { return JSON.parse(localStorage.getItem(KEY) || '{}'); } catch (e) { return {}; } })();
function persist() { try { localStorage.setItem(KEY, JSON.stringify(store)); } catch (e) {} }
const items = Array.from(document.querySelectorAll('.item[data-id]'));
const byInput = document.getElementById('by');
byInput.value = store.__by || byInput.value;
byInput.addEventListener('input', () => { store.__by = byInput.value.trim(); persist(); refresh(); });

function readForm(el) {
  const id = el.dataset.id;
  const label = (el.querySelector('input[type=radio]:checked') || {}).value || '';
  const note = el.querySelector('.note').value.trim();
  const points = el.querySelector('.points').value.split('\\n').map(s => s.trim()).filter(Boolean);
  return { id, label, note, points };
}
function validate(el, d) {
  const hasSpans = el.dataset.spans !== '0';
  const sup = parseInt(el.dataset.supported, 10) + d.points.filter(p => p[0] === '+').length;
  const uns = parseInt(el.dataset.unsupported, 10) + d.points.filter(p => p[0] === '-').length;
  const bad = d.points.filter(p => !/^[+-]\\s*\\S/.test(p));
  const msgs = [];
  if (!d.label) return { ok: false, msgs: ['no label yet, not exported'] };
  if (!d.note) msgs.push('no reason (optional, but the notes will only carry the date and initials)');
  if (bad.length) msgs.push('every answer point must start with + or -');
  if (d.label === 'answerable') { if (!hasSpans) msgs.push('answerable needs a span'); if (sup < 1) msgs.push('still needs at least one + point before the validator passes'); }
  if (d.label === 'partial') { if (!hasSpans) msgs.push('partial needs a span'); if (sup < 1 || uns < 1) msgs.push('still needs at least one + and one - point before the validator passes'); }
  if (d.label === 'unanswerable' && (hasSpans || parseInt(el.dataset.supported, 10) > 0)) msgs.push('spans will be moved into notes and points marked unsupported (drop_evidence)');
  const ok = !bad.length && !msgs.some(m => /needs|must/.test(m));
  if (!ok) msgs.push('exported anyway; apply will list what is missing');
  return { ok, msgs };
}
function refresh() {
  let done = 0;
  items.forEach(el => {
    const d = readForm(el);
    const v = validate(el, d);
    const st = el.querySelector('.state');
    st.textContent = v.msgs.join(' / ');
    st.className = 'state ' + (v.ok ? 'ok' : (d.label ? 'warn' : ''));
    el.classList.toggle('done', v.ok);
    if (v.ok) done++;
    store[d.id] = d;
  });
  persist();
  const labelled = items.filter(el => readForm(el).label).length;
  document.getElementById('progress').textContent = labelled + ' / ' + items.length + ' labelled, ' + done + ' complete';
  document.getElementById('export').textContent = exportText();
}
function exportText() {
  const by = byInput.value.trim();
  const out = [];
  items.forEach(el => {
    const d = readForm(el);
    if (!d.label) return;
    const bad = d.points.filter(p => !/^[+-]\\s*\\S/.test(p));
    if (bad.length) return;
    const drop = d.label === 'unanswerable';
    out.push({ id: d.id, label: d.label, by, note: d.note, points: d.points, drop_evidence: drop });
  });
  return JSON.stringify(out, null, 2);
}
items.forEach(el => {
  const saved = store[el.dataset.id];
  if (saved) {
    if (saved.label) { const r = el.querySelector('input[value="' + saved.label + '"]'); if (r) r.checked = true; }
    el.querySelector('.note').value = saved.note || '';
    el.querySelector('.points').value = (saved.points || []).join('\\n');
  }
  el.querySelectorAll('input, textarea').forEach(i => i.addEventListener('input', refresh));
});
document.getElementById('download').addEventListener('click', () => {
  const blob = new Blob([exportText()], { type: 'application/json' });
  const a = document.createElement('a'); a.href = URL.createObjectURL(blob); a.download = 'decisions.json';
  document.body.appendChild(a); a.click(); a.remove();
});
document.getElementById('copy').addEventListener('click', async () => {
  try { await navigator.clipboard.writeText(exportText()); document.getElementById('copied').textContent = 'copied'; }
  catch (e) { document.getElementById('copied').textContent = 'select the text and copy it by hand'; }
});
document.querySelectorAll('.shot img').forEach(img => img.addEventListener('click', () => img.closest('.shot').classList.toggle('full')));
document.getElementById('reset').addEventListener('click', () => {
  if (!confirm('Forget every decision typed into this page?')) return;
  Object.keys(store).forEach(k => { if (k !== '__by') delete store[k]; }); persist(); location.reload();
});
refresh();
"""


def render_page_text(doc_name, page, quote):
    """The page's text layer with quoted lines marked, as HTML."""
    esc = html.escape
    pages = page_texts(doc_name)
    if pages is None:
        return f'<div class="page missing">{esc(doc_name)} is not in data/course_files, page not available.</div>'
    text = pages.get(page)
    if text is None:
        return f'<div class="page missing">{esc(doc_name)} has no page {page}.</div>'
    qlines = quote_lines(quote)
    found, out = set(), []
    for line in text.splitlines():
        flat = collapse_whitespace(line)
        if flat and line_is_quoted(flat, qlines):
            out.append(f"<mark>{esc(line)}</mark>")
            found.update(q for q in qlines if q in flat or flat in q)
        else:
            out.append(esc(line))
    missing = [q for q in qlines if q not in found]
    body = "\n".join(out)
    if missing:
        body += '\n\n<span class="missing">quote lines not found in the text layer: ' + \
                " | ".join(esc(m) for m in missing) + "</span>"
    return f'<div class="page">{body}</div>'


def render_page(doc_name, page, quote):
    """One evidence span as HTML: the rendered slide with the quote highlighted,
    and the text layer folded away underneath for copying."""
    esc = html.escape
    text_html = render_page_text(doc_name, page, quote)
    shot = render_page_image(doc_name, page, quote)
    if shot is None:
        if page_texts(doc_name) is None:
            return text_html  # the "not available" notice
        return f'<p class="small">slide image unavailable (PyMuPDF missing), text layer shown</p>{text_html}'
    b64, located, total = shot
    caption = (f"{located}/{total} quote lines highlighted on the slide" if total else "no quote lines")
    if located < total:
        caption += "; the rest did not match the slide text exactly, check the text layer"
    return (f'<figure class="shot"><img src="data:image/png;base64,{b64}" alt="{esc(doc_name)} page {page}" '
            f'title="click to toggle full size"><figcaption class="small">{caption}</figcaption></figure>'
            f'<details class="textlayer"><summary class="small">text layer</summary>{text_html}</details>')


def render_item(item, names):
    esc = html.escape
    labs = labels_of(item)
    points = item.get("answer_points") or []
    spans = item.get("spans") or []
    sup = sum(1 for p in points if p.get("supported"))
    uns = len(points) - sup
    chips = "".join(f'<span class="chip">{esc(n)}: <b>{esc(labs.get(n, "-"))}</b></span>' for n in names)
    done = item.get("adjudicated_by")
    if done:
        chips += f'<span class="chip">adjudicated: <b>{esc(item["answerability"])}</b> by {esc(done)}</span>'
    notes = f'<p class="notes">{esc(str(item["notes"]))}</p>' if item.get("notes") else ""
    if points:
        pts = '<ul class="pts">' + "".join(
            f'<li class="{"sup" if p.get("supported") else "uns"}">'
            f'{"+" if p.get("supported") else "-"} {esc(p.get("text", ""))}</li>' for p in points) + "</ul>"
    else:
        pts = '<p class="small">none recorded, so add them in the form</p>'
    ev = ""
    for s in spans:
        ev += (f'<details class="span" open><summary>{esc(s["doc_name"])} p.{s["page"]} '
               f'<span class="q">{esc(collapse_whitespace(s["quote"]))}</span></summary>'
               f'{render_page(s["doc_name"], s["page"], s["quote"])}</details>')
    if not spans:
        ev = '<p class="small">no evidence spans recorded</p>'
    radios = "".join(
        f'<label><input type="radio" name="label-{esc(item["id"])}" value="{l}"> {l}</label>' for l in LABELS)
    return f"""
<section class="item" data-id="{esc(item['id'])}" data-spans="{len(spans)}" data-supported="{sup}" data-unsupported="{uns}">
  <h2><span class="id">{esc(item['id'])}</span> {esc(item['question'])}</h2>
  <div class="labels">{chips}</div>
  {notes}
  <div class="cols">
    <div class="ev">
      <h3>Answer points on file</h3>{pts}
      <h3>Evidence</h3>{ev}
    </div>
    <div class="form">
      <h3>Your decision</h3>
      <div class="radios">{radios}</div>
      <textarea class="note" rows="2" placeholder="Why, in one sentence. This goes into the item's notes with today's date."></textarea>
      <div class="hint">Optional but recommended: the reason is the audit trail of this call.</div>
      <textarea class="points" rows="3" placeholder="+ a fact the corpus supports&#10;- a fact the question asks for that the corpus lacks"></textarea>
      <div class="hint">New answer points, one per line, starting with + (supported) or - (unsupported). Leave empty if the ones on file suffice.</div>
      <div class="state"></div>
    </div>
  </div>
</section>"""


def cmd_html(data, args):
    items = disputed(data["items"])
    today = datetime.date.today().isoformat()
    out = Path(args.out) if args.out else config.OUTPUT_DIR / f"adjudication_{today}.html"
    out.parent.mkdir(parents=True, exist_ok=True)
    names = annotator_names(items)
    missing_docs = sorted({s["doc_name"] for it in items for s in it.get("spans") or []
                           if page_texts(s["doc_name"]) is None})
    warn = ""
    if missing_docs:
        warn = ('<span class="small">not in data/course_files, so those pages are not shown: '
                + ", ".join(html.escape(d) for d in missing_docs) + "</span>")
    sections = "".join(render_item(it, names) for it in items)
    doc = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Adjudication {today}</title><style>{PAGE_CSS}</style></head>
<body data-file="{html.escape(config.QUESTIONS_FILE.name)}:{today}">
<div class="top">
  <div><h1>Adjudication, {today}</h1>
  <div class="lead">{len(items)} items where the annotators disagree. Local file with course text: do not commit, upload or share it. {warn}</div></div>
  <label>Your initials <input id="by" value="MV"></label>
  <span class="progress" id="progress"></span>
</div>
{sections}
<div class="export">
  <h3>Export</h3>
  <p class="small">Every labelled item is exported; items that are not green will be written too and <code>apply</code> lists what each still lacks. Decisions are kept in this browser until you reset them.
  Save as <code>decisions.json</code> in the repository root, then run
  <code>python scripts/adjudicate.py apply decisions.json</code> and <code>python -m src.questions</code>.</p>
  <div class="row"><button class="primary" id="download">Download decisions.json</button>
  <button id="copy">Copy JSON</button><span class="small" id="copied"></span>
  <button id="reset">Reset page</button></div>
  <textarea id="export" readonly></textarea>
</div>
<script>{PAGE_JS}</script>
</body></html>"""
    out.write_text(doc, encoding="utf-8")
    print(f"wrote {out} ({len(items)} items, {len(doc) // 1024} KB)")
    print("open it in a browser; it is a local file and git ignores it")


# --- entry point -----------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--file", default=str(config.QUESTIONS_FILE), help="questions JSON to read and write")
    sub = parser.add_subparsers(dest="command", required=True)

    p_html = sub.add_parser("html", help="write the browser page for deciding")
    p_html.add_argument("out", nargs="?", help="output path (default outputs/adjudication_<today>.html)")

    p_apply = sub.add_parser("apply", help="write decisions exported from the page into the questions file")
    p_apply.add_argument("decisions", help="decisions.json from the page")
    p_apply.add_argument("--force", action="store_true", help="overrule agreeing annotators or a previous adjudication")

    sub.add_parser("list", help="disputed items still without adjudicated_by")

    p_show = sub.add_parser("show", help="print one item in full, with page text if PDFs are present")
    p_show.add_argument("id")

    p_set = sub.add_parser("set", help="record an adjudication by hand")
    p_set.add_argument("id")
    p_set.add_argument("label", choices=LABELS)
    p_set.add_argument("--by", required=True, help="adjudicator initials, e.g. MV")
    p_set.add_argument("--note", default="", help="one sentence on why; stored in notes with the date (recommended)")
    p_set.add_argument("--point", action="append", metavar='"+text" | "-text"',
                       help="append an answer point; + supported, - unsupported (repeatable)")
    p_set.add_argument("--drop-evidence", action="store_true",
                       help="for unanswerable: clear spans and unsupport points, keeping quotes in notes")
    p_set.add_argument("--force", action="store_true", help="overrule agreeing annotators or a previous adjudication")

    sub.add_parser("status", help="every disputed item and what still blocks the validator")

    p_ws = sub.add_parser("worksheet", help="write a markdown worksheet of disputed items")
    p_ws.add_argument("out", nargs="?", help="output path (default data/questions/adjudication_<today>.md)")

    args = parser.parse_args()
    data = load(args.file)
    commands = {"html": cmd_html, "apply": cmd_apply, "list": cmd_list, "show": cmd_show,
                "set": cmd_set, "status": cmd_status, "worksheet": cmd_worksheet}
    commands[args.command](data, args)


if __name__ == "__main__":
    main()

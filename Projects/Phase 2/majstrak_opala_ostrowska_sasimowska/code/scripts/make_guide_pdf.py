"""Build annotation/instrukcja.pdf from annotation/manual_pl.md.

Usage: python scripts/make_guide_pdf.py
"""
import argparse
import html
import re
from pathlib import Path

import fitz  # PyMuPDF

from src.periods import ROOT

CSS = """
body { font-family: sans-serif; font-size: 10.5pt; line-height: 1.35; }
h1 { font-size: 17pt; margin-bottom: 4pt; }
h2 { font-size: 13pt; margin-top: 12pt; margin-bottom: 3pt; }
h3 { font-size: 11pt; margin-top: 8pt; margin-bottom: 2pt; }
p, li { margin-top: 2pt; margin-bottom: 2pt; }
table { border-collapse: collapse; margin: 4pt 0; }
td, th { border: 1px solid #888; padding: 2pt 5pt; }
th { background-color: #eeeeee; }
code { font-family: monospace; }
"""


def inline(text: str) -> str:
    t = html.escape(text, quote=False)
    t = re.sub(r"`([^`]+)`", r"<code>\1</code>", t)
    t = re.sub(r"\*\*([^*]+)\*\*", r"<b>\1</b>", t)
    t = re.sub(r"(?<![*\w])\*([^*]+)\*(?!\*)", r"<i>\1</i>", t)
    return t


def md_to_html(md: str) -> str:
    out, para, lst, table = [], [], None, []

    def flush():
        nonlocal para, lst, table
        if para:
            out.append(f"<p>{inline(' '.join(para))}</p>")
            para = []
        if lst:
            tag, items = lst
            out.append(f"<{tag}>" + "".join(f"<li>{inline(i)}</li>" for i in items) + f"</{tag}>")
            lst = None
        if table:
            rows = [r for r in table if not re.fullmatch(r"\|?[\s:|-]+\|?", r)]
            cells = [[c.strip() for c in r.strip("|").split("|")] for r in rows]
            body = "".join("<tr>" + "".join(f"<{'th' if i == 0 else 'td'}>{inline(c)}</{'th' if i == 0 else 'td'}>"
                                            for c in row) + "</tr>" for i, row in enumerate(cells))
            out.append(f"<table>{body}</table>")
            table = []

    for line in md.splitlines():
        s = line.rstrip()
        if not s.strip():
            flush()
            continue
        if s.startswith("|"):
            if para or lst:
                flush()
            table.append(s)
            continue
        if table:
            flush()
        m = re.match(r"^(#{1,3})\s+(.*)", s)
        if m:
            flush()
            n = len(m.group(1))
            out.append(f"<h{n}>{inline(m.group(2))}</h{n}>")
            continue
        m = re.match(r"^\s*(?:([-*])|(\d+)\.)\s+(.*)", s)
        if m:
            if para:
                flush()
            tag = "ul" if m.group(1) else "ol"
            if lst and lst[0] != tag:
                flush()
            lst = lst or (tag, [])
            lst[1].append(m.group(3))
            continue
        if lst:  # continuation of a list item
            lst[1][-1] += " " + s.strip()
            continue
        para.append(s.strip())
    flush()
    return "\n".join(out)


def write_pdf(html_body: str, out: Path):
    story = fitz.Story(html=f"<body>{html_body}</body>", user_css=CSS)
    writer = fitz.DocumentWriter(str(out))
    page, area = fitz.paper_rect("a4"), fitz.paper_rect("a4") + (50, 50, -50, -50)
    more = True
    while more:
        dev = writer.begin_page(page)
        more, _ = story.place(area)
        story.draw(dev)
        writer.end_page()
    writer.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=ROOT / "annotation/manual_pl.md")
    ap.add_argument("--out", default=ROOT / "annotation/instrukcja.pdf")
    args = ap.parse_args()
    write_pdf(md_to_html(Path(args.src).read_text(encoding="utf-8")), Path(args.out))
    with fitz.open(args.out) as d:
        print(f"{args.out}: {len(d)} pages")


if __name__ == "__main__":
    main()

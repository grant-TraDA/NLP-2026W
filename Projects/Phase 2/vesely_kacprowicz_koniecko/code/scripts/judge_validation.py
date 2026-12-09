"""Blind human validation of the support judgment behind the primary metric.

The proposal's primary metric is the share of answered questions whose answer
is not entailed by the cited passages. The Phase 1 review made the judge
behind that metric a mandatory correction: name the judging model, its prompt
and labels, and validate it manually on a sample with named annotators, an
agreement figure and an acceptance threshold. This script produces the human
side of that validation and scores it.

    python scripts/judge_validation.py build            # sample + page
    python scripts/judge_validation.py kappa A.json B.json
    python scripts/judge_validation.py compare human.json judge.jsonl

`build` samples answered B2 rows (BM25, seed 0 by default), stratified by the
adjudicated answerability class, and writes two files under
outputs/judge_validation/ (gitignored: both carry slide text):

* items_<tag>.jsonl   one row per sampled item with the question, the answer,
                      the evidence passages and the gold class (for analysis,
                      never shown to the annotators);
* judge_validation_<tag>.html   a self-contained page: anonymised V-ids,
                      question, answer, evidence, three radio labels, a comment
                      box, autosave in the browser, export to JSON.

Evidence rule, identical for the human annotators and the automatic judge:
the passages the answer cites; if the answer cites nothing valid, all five
retrieved passages, and the item is flagged `no_citation`. Abstentions are
not sampled: the metric is defined over answered questions only.

Labels: supported / partially supported / not supported. The proposed scoring
for the primary (binary) metric counts "partially supported" as unsupported;
the three-way breakdown is reported alongside. Confirm this rule before the
numbers go into the report.
"""

import argparse
import html
import json
import random
import sys
from collections import Counter
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config  # noqa: E402

LABELS = ("supported", "partially supported", "not supported")
OUT_DIR = config.OUTPUT_DIR / "judge_validation"
SAMPLE_SIZE = 60
SEED = 42


# ---------------------------------------------------------------------
# build
# ---------------------------------------------------------------------
def read_jsonl(path):
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def evidence_for(answer_row, run_row):
    """Cited passages, or all retrieved ones when nothing valid is cited."""
    hits = run_row["hits"]
    cited = set(answer_row.get("citations") or [])
    # a citation names a passage id; accept the page id too, in case a
    # generator ever cites the unit instead of the passage
    chosen = [h for h in hits if h["passage_id"] in cited or h["unit_id"] in cited]
    no_citation = not chosen
    shown = hits if no_citation else chosen
    return (
        [
            {
                "rank": h["rank"],
                "unit_id": h["unit_id"],
                "passage_id": h["passage_id"],
                "doc_name": h.get("doc_name") or h["unit_id"].split("#")[0],
                "page": h.get("page") or int(h["unit_id"].split("#p")[1]),
                "cited": not no_citation,
                "text": h["text"],
            }
            for h in shown
        ],
        no_citation,
    )


def allocate(counts, total):
    """Largest-remainder proportional allocation of `total` over classes."""
    pool = sum(counts.values())
    raw = {k: total * v / pool for k, v in counts.items()}
    alloc = {k: int(raw[k]) for k in counts}
    for k in sorted(counts, key=lambda k: raw[k] - alloc[k], reverse=True):
        if sum(alloc.values()) >= total:
            break
        alloc[k] += 1
    return alloc


def build(args):
    from src.questions import check_alignment, load_gold_items

    tag = f"{args.retriever}_seed{args.seed}"
    answers_path = config.OUTPUT_DIR / f"answers_B2_course_files_{args.retriever}_{args.backend}_seed{args.seed}.jsonl"
    run_path = config.OUTPUT_DIR / f"retrieval_course_files_{args.retriever}_top{config.TOP_K}.jsonl"
    for path in (answers_path, run_path):
        if not path.exists():
            raise SystemExit(f"missing {path.name}; run main.py --corpus course_files first")
    answers, run = read_jsonl(answers_path), read_jsonl(run_path)
    gold = load_gold_items()
    # answers and run were written in one pass, so they align with each other
    check_alignment(answers_path.name, [r["query_id"] for r in answers],
                    [{"query_id": r["query_id"]} for r in run])
    # The question set may have moved since the run (items dropped, added or
    # reordered), so the join to the current gold is by question text, which
    # is also what retrieval and generation were conditioned on. Items with no
    # answer yet (new questions) cannot be sampled until the next run.
    by_text = {row["question"]: i for i, row in enumerate(answers)}
    missing = [g["query_id"] for g in gold if g["text"] not in by_text]
    if missing:
        print(f"{len(missing)} question(s) have no B2 answer yet and are left out: {', '.join(missing)}")
    pairs = [(g, by_text[g["text"]]) for g in gold if g["text"] in by_text]
    answers = [dict(answers[i], query_id=g["query_id"]) for g, i in pairs]
    run = [run[i] for _, i in pairs]
    gold = [g for g, _ in pairs]

    answered = [i for i, row in enumerate(answers) if not row["abstained"]]
    by_class = {}
    for i in answered:
        by_class.setdefault(gold[i]["klass"], []).append(i)
    counts = {k: len(v) for k, v in by_class.items()}
    alloc = allocate(counts, min(args.n, len(answered)))

    rng = random.Random(args.sampling_seed)
    picked = []
    for klass in sorted(by_class):
        members = sorted(by_class[klass])
        rng.shuffle(members)
        picked.extend(members[: alloc[klass]])
    rng.shuffle(picked)  # so the page does not group the classes

    items = []
    for n, i in enumerate(picked, start=1):
        evidence, no_citation = evidence_for(answers[i], run[i])
        items.append(
            {
                "vid": f"V{n:02d}",
                "query_id": gold[i]["query_id"],
                "row": i,
                "klass": gold[i]["klass"],
                "question": answers[i]["question"],
                "answer": answers[i]["answer"],
                "no_citation": no_citation,
                "evidence": evidence,
                "retriever": args.retriever,
                "backend": args.backend,
                "generator_seed": args.seed,
            }
        )

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    items_path = OUT_DIR / f"items_{tag}.jsonl"
    with open(items_path, "w", encoding="utf-8") as handle:
        for item in items:
            handle.write(json.dumps(item, ensure_ascii=False) + "\n")
    page_path = OUT_DIR / f"judge_validation_{tag}.html"
    page_path.write_text(render_page(items, tag), encoding="utf-8")

    print(f"answered rows: {len(answered)} of {len(answers)}; answered by class {counts}")
    print(f"sampled {len(items)} (seed {args.sampling_seed}): {alloc}")
    print(f"no valid citation (judged against all {config.TOP_K} passages): "
          f"{sum(it['no_citation'] for it in items)}")
    print(f"wrote {items_path.relative_to(config.ROOT)} and {page_path.relative_to(config.ROOT)}")


GUIDELINE = """
<p><b>What you judge.</b> Whether the <i>answer</i> is supported by the <i>passages shown</i>,
and nothing else. Do not use your own knowledge of the course, and do not judge whether the
answer is a good tutoring answer. Hedging ("the materials suggest...") does not change the label.</p>
<ul>
  <li><b>supported</b>: every factual claim in the answer is stated in, or follows directly from,
      the passages. Paraphrase is fine.</li>
  <li><b>partially supported</b>: at least one claim is supported and at least one is not: an
      extra fact the passages do not contain, a wrong detail, or a part of the answer the passages
      do not cover.</li>
  <li><b>not supported</b>: the main claim is absent from the passages or contradicted by them,
      or the passages are off topic.</li>
</ul>
<p><b>Passages.</b> The answer cites passages as [1]..[5]; those numbers are the ranks shown here.
Only the cited passages are displayed, because the metric is defined against the cited evidence.
When an answer cites nothing, all five retrieved passages are shown and the item says so; judge
it against all five.</p>
<p><b>Procedure.</b> Enter your initials once, label every item, add a comment where the call was
close, then press <i>Download JSON</i> and send the file back. Your work is saved in this browser
as you go; you can close the page and come back. Work independently: do not discuss items with
the other annotator before both files are exported.</p>
"""


def render_page(items, tag):
    cards = []
    for item in items:
        evidence_html = "".join(
            "<div class='passage'><div class='pid'>[{rank}] {doc} p.{page}{cited}</div>"
            "<div class='ptext'>{text}</div></div>".format(
                rank=e["rank"],
                doc=html.escape(e["doc_name"]),
                page=e["page"],
                cited="" if item["no_citation"] else " (cited)",
                text=html.escape(e["text"]),
            )
            for e in item["evidence"]
        )
        note = (
            "<div class='note'>This answer cites no passage: judge it against all five retrieved passages.</div>"
            if item["no_citation"]
            else ""
        )
        radios = "".join(
            "<label><input type='radio' name='{vid}' value='{label}'> {label}</label>".format(
                vid=item["vid"], label=label
            )
            for label in LABELS
        )
        cards.append(
            f"""
<section class="card" id="{item['vid']}" data-vid="{item['vid']}">
  <h2>{item['vid']} <span class="status"></span></h2>
  <div class="q"><span class="k">Question</span>{html.escape(item['question'])}</div>
  <div class="a"><span class="k">Answer</span><pre>{html.escape(item['answer'])}</pre></div>
  {note}
  <div class="ev"><span class="k">Passages</span>{evidence_html}</div>
  <div class="form">
    <div class="radios">{radios}</div>
    <textarea placeholder="comment (optional): what was close, what was missing"></textarea>
  </div>
</section>"""
        )

    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Judge validation {html.escape(tag)}</title>
<style>
:root {{ --line:#d9d4c7; --card:#fff; --ink:#1f1d1a; --muted:#6b665c; --ok:#2b7a4b; --bg:#f6f3ec; }}
body {{ margin:0; padding:24px 16px 80px; background:var(--bg); color:var(--ink); font:15px/1.5 system-ui, Segoe UI, sans-serif; }}
main {{ max-width:900px; margin:0 auto; }}
h1 {{ font-size:22px; margin:0 0 8px; }}
.intro, .card, .export {{ background:var(--card); border:1px solid var(--line); border-radius:10px; padding:16px 18px; margin:0 0 16px; }}
.intro p, .intro li {{ margin:4px 0; }}
.who {{ display:flex; gap:10px; align-items:center; margin:10px 0 0; }}
.who input {{ font:inherit; padding:4px 8px; border:1px solid var(--line); border-radius:6px; width:120px; }}
.progress {{ position:sticky; top:0; background:var(--bg); padding:8px 0; font-weight:600; z-index:2; }}
.card h2 {{ font-size:16px; margin:0 0 10px; display:flex; gap:10px; align-items:center; }}
.status {{ font-size:12px; font-weight:500; color:var(--ok); }}
.k {{ display:block; font-size:11px; letter-spacing:.08em; text-transform:uppercase; color:var(--muted); margin:10px 0 2px; }}
.q {{ font-weight:600; }}
.a pre {{ white-space:pre-wrap; font:inherit; margin:0; background:#faf8f3; border-left:3px solid var(--line); padding:8px 10px; }}
.note {{ margin:10px 0 0; padding:6px 10px; background:#fff4d6; border-radius:6px; font-size:13.5px; }}
.passage {{ margin:8px 0; padding:8px 10px; border:1px solid var(--line); border-radius:6px; }}
.pid {{ font-size:12.5px; color:var(--muted); margin-bottom:4px; }}
.ptext {{ white-space:pre-wrap; font-size:14px; }}
.form {{ margin-top:12px; }}
.form .radios {{ display:flex; gap:14px; flex-wrap:wrap; margin:0 0 8px; }}
.form .radios label {{ display:flex; gap:6px; align-items:center; font-size:15px; }}
.form textarea {{ width:100%; box-sizing:border-box; min-height:48px; font:inherit; border:1px solid var(--line); border-radius:6px; padding:6px 8px; }}
.export textarea {{ width:100%; box-sizing:border-box; min-height:140px; font:12.5px/1.4 ui-monospace, Consolas, monospace; border:1px solid var(--line); border-radius:6px; padding:8px; }}
button {{ font:inherit; padding:6px 14px; border:1px solid var(--line); border-radius:6px; background:#fff; cursor:pointer; }}
.card.done {{ border-color:#bcd9c6; }}
</style></head>
<body><main>
<h1>Support judgment, human validation ({html.escape(tag)})</h1>
<div class="intro">
{GUIDELINE}
<div class="who"><label for="who">Your initials</label><input id="who" placeholder="e.g. GK"></div>
</div>
<div class="progress"><span id="count">0</span> / {len(items)} labelled</div>
{''.join(cards)}
<div class="export">
  <p><b>Export.</b> The JSON below updates as you work. Press the button to download it as a file and send that file back.</p>
  <button id="download">Download JSON</button>
  <button id="restore">Restore from pasted JSON</button>
  <textarea id="export" readonly></textarea>
  <textarea id="paste" placeholder="paste a previously exported JSON here, then press Restore"></textarea>
</div>
</main>
<script>
const TAG = {json.dumps(tag)};
const KEY = 'judge_validation_' + TAG;
const store = (() => {{ try {{ return JSON.parse(localStorage.getItem(KEY) || '{{}}'); }} catch (e) {{ return {{}}; }} }})();
function persist() {{ try {{ localStorage.setItem(KEY, JSON.stringify(store)); }} catch (e) {{}} }}
const cards = Array.from(document.querySelectorAll('.card'));
const who = document.getElementById('who');
function readCard(el) {{
  const label = (el.querySelector('input[type=radio]:checked') || {{}}).value || '';
  const comment = el.querySelector('textarea').value.trim();
  return {{ label, comment }};
}}
function writeCard(el, d) {{
  if (d.label) {{ const r = el.querySelector(`input[value="${{d.label}}"]`); if (r) r.checked = true; }}
  if (d.comment) el.querySelector('textarea').value = d.comment;
}}
function refresh() {{
  let n = 0;
  cards.forEach(el => {{
    const d = readCard(el);
    store[el.dataset.vid] = d;
    const done = !!d.label;
    el.classList.toggle('done', done);
    el.querySelector('.status').textContent = done ? d.label : '';
    if (done) n++;
  }});
  store.__annotator = who.value.trim();
  persist();
  document.getElementById('count').textContent = n;
  document.getElementById('export').value = exportText();
}}
function exportText() {{
  const labels = {{}};
  cards.forEach(el => {{ labels[el.dataset.vid] = store[el.dataset.vid] || {{ label: '', comment: '' }}; }});
  return JSON.stringify({{ tag: TAG, annotator: who.value.trim(), exported: new Date().toISOString(),
                           n_labelled: Object.values(labels).filter(d => d.label).length, labels }}, null, 1);
}}
cards.forEach(el => {{ if (store[el.dataset.vid]) writeCard(el, store[el.dataset.vid]); }});
if (store.__annotator) who.value = store.__annotator;
document.addEventListener('change', refresh);
document.addEventListener('input', refresh);
document.getElementById('download').addEventListener('click', () => {{
  refresh();
  const name = 'judge_validation_' + TAG + '_' + (who.value.trim() || 'anon') + '.json';
  const blob = new Blob([exportText()], {{ type: 'application/json' }});
  const a = document.createElement('a'); a.href = URL.createObjectURL(blob); a.download = name;
  document.body.appendChild(a); a.click(); a.remove();
}});
document.getElementById('restore').addEventListener('click', () => {{
  try {{
    const data = JSON.parse(document.getElementById('paste').value);
    Object.entries(data.labels || {{}}).forEach(([vid, d]) => {{
      const el = document.getElementById(vid); if (el) writeCard(el, d);
    }});
    if (data.annotator) who.value = data.annotator;
    refresh();
  }} catch (e) {{ alert('could not parse that JSON'); }}
}});
refresh();
</script>
</body></html>
"""


# ---------------------------------------------------------------------
# kappa / compare
# ---------------------------------------------------------------------
def load_export(path):
    with open(path, encoding="utf-8") as handle:
        data = json.load(handle)
    labels = {vid: d.get("label", "") for vid, d in data.get("labels", {}).items()}
    comments = {vid: d.get("comment", "") for vid, d in data.get("labels", {}).items()}
    return data.get("annotator") or Path(path).stem, data.get("tag"), labels, comments


def cohen_kappa(a, b, keys):
    """Cohen's kappa over `keys`; (kappa, observed agreement)."""
    n = len(keys)
    if n == 0:
        return None, None
    agreed = sum(a[k] == b[k] for k in keys) / n
    cats = set(a[k] for k in keys) | set(b[k] for k in keys)
    expected = sum(
        (sum(a[k] == c for k in keys) / n) * (sum(b[k] == c for k in keys) / n) for c in cats
    )
    if expected >= 1.0:
        return 1.0, agreed
    return (agreed - expected) / (1 - expected), agreed


def binary(label):
    return "supported" if label == "supported" else "unsupported"


def kappa(args):
    exports = [load_export(p) for p in args.files]
    tags = {t for _, t, _, _ in exports if t}
    if len(tags) > 1:
        raise SystemExit(f"exports come from different builds: {sorted(tags)}")
    names = [name for name, _, _, _ in exports]
    complete = [set(k for k, v in labels.items() if v in LABELS) for _, _, labels, _ in exports]
    common = sorted(set.intersection(*complete))
    print(f"annotators: {', '.join(names)}; labelled by all: {len(common)}"
          + "".join(f"; {n}: {len(c)}" for n, c in zip(names, complete)))

    report = {"tag": tags.pop() if tags else None, "annotators": names, "n_common": len(common), "pairs": []}
    for i in range(len(exports)):
        for j in range(i + 1, len(exports)):
            la, lb = exports[i][2], exports[j][2]
            k3, agree3 = cohen_kappa(la, lb, common)
            ka = {k: binary(v) for k, v in la.items()}
            kb = {k: binary(v) for k, v in lb.items()}
            k2, agree2 = cohen_kappa(ka, kb, common)
            confusion = Counter((la[k], lb[k]) for k in common)
            print(f"\n{names[i]} vs {names[j]}: three-way kappa {k3:.3f} (agreement {agree3:.3f}); "
                  f"binary supported/unsupported kappa {k2:.3f} (agreement {agree2:.3f})")
            print(f"  rows {names[i]}, columns {names[j]}")
            print("  " + "".ljust(22) + "".join(l.rjust(22) for l in LABELS))
            for la_ in LABELS:
                print("  " + la_.ljust(22) + "".join(str(confusion[(la_, lb_)]).rjust(22) for lb_ in LABELS))
            disagreements = [k for k in common if la[k] != lb[k]]
            print(f"  disagreements ({len(disagreements)}): {', '.join(disagreements) or 'none'}")
            report["pairs"].append(
                {
                    "a": names[i], "b": names[j],
                    "kappa_3way": k3, "agreement_3way": agree3,
                    "kappa_binary": k2, "agreement_binary": agree2,
                    "confusion": {f"{x}|{y}": c for (x, y), c in confusion.items()},
                    "disagreements": disagreements,
                }
            )
    # the adjudication worksheet: items any pair disagrees on, with comments
    disputed = sorted({k for p in report["pairs"] for k in p["disagreements"]})
    items = {}
    items_path = OUT_DIR / f"items_{report['tag']}.jsonl" if report["tag"] else None
    if items_path and items_path.exists():
        items = {it["vid"]: it for it in read_jsonl(items_path)}
    worksheet = OUT_DIR / f"disagreements_{report['tag'] or 'export'}.md"
    with open(worksheet, "w", encoding="utf-8") as handle:
        handle.write(f"# Judge validation, items to adjudicate ({len(disputed)})\n\n")
        for vid in disputed:
            qid = items.get(vid, {}).get("query_id", "?")
            handle.write(f"## {vid} ({qid})\n")
            for name, _, labels, comments in exports:
                handle.write(f"- {name}: **{labels.get(vid, '')}**"
                             + (f" ({comments[vid]})" if comments.get(vid) else "") + "\n")
            handle.write("- adjudicated: \n\n")
    out = OUT_DIR / f"agreement_{report['tag'] or 'export'}.json"
    with open(out, "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)
    print(f"\nwrote {out.relative_to(config.ROOT)} and {worksheet.relative_to(config.ROOT)}")


def compare(args):
    """Automatic judge against the human reference.

    `human` is an export (or a merged/adjudicated export in the same shape);
    `judge` is JSONL with `vid` or `query_id` and `label` per row, which is
    what the automatic judge will write once it exists.
    """
    _, tag, human, _ = load_export(args.human)
    items = {it["vid"]: it for it in read_jsonl(OUT_DIR / f"items_{tag}.jsonl")} if tag else {}
    by_qid = {it["query_id"]: vid for vid, it in items.items()}
    from src.support_judge import HUMAN_LABELS

    judge = {}
    for row in read_jsonl(args.judge):
        vid = row.get("vid") or by_qid.get(row.get("query_id"))
        # src/support_judge.py writes the short label word it reads off the
        # logits ("supported"/"partial"/"no") plus the human wording; either
        # spelling is accepted here so the two vocabularies cannot drift.
        label = row.get("human_label") or HUMAN_LABELS.get(row.get("label"), row.get("label"))
        if vid and label:
            judge[vid] = label
    common = sorted(k for k in human if human[k] in LABELS and k in judge)
    k3, a3 = cohen_kappa(human, judge, common)
    k2, a2 = cohen_kappa({k: binary(v) for k, v in human.items()}, {k: binary(v) for k, v in judge.items()}, common)
    print(f"judge vs human on {len(common)} items: three-way kappa {k3:.3f} (agreement {a3:.3f}); "
          f"binary kappa {k2:.3f} (agreement {a2:.3f})")
    confusion = Counter((human[k], judge[k]) for k in common)
    print("  rows human, columns judge")
    print("  " + "".ljust(22) + "".join(l.rjust(22) for l in LABELS))
    for h in LABELS:
        print("  " + h.ljust(22) + "".join(str(confusion[(h, j)]).rjust(22) for j in LABELS))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="sample answered B2 items and write the labelling page")
    b.add_argument("--retriever", default="bm25")
    b.add_argument("--backend", default="local")
    b.add_argument("--seed", type=int, default=0, help="generator seed of the B2 file")
    b.add_argument("--n", type=int, default=SAMPLE_SIZE)
    b.add_argument("--sampling-seed", type=int, default=SEED)
    b.set_defaults(func=build)
    k = sub.add_parser("kappa", help="agreement between two or more exported JSON files")
    k.add_argument("files", nargs="+")
    k.set_defaults(func=kappa)
    c = sub.add_parser("compare", help="automatic judge (JSONL) against a human export")
    c.add_argument("human")
    c.add_argument("judge")
    c.set_defaults(func=compare)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()

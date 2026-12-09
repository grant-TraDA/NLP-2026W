"""Helpers for EDA.ipynb: corpus loading, structural statistics, sampling checks (step 7), E1 comparison.

Leakage rule: held-out papers (main, supplement) get only aggregate structural statistics
(pages, words, checksums). Content features that are close to rating criteria (Limitations
heading, appendices, printed checklist) are computed for development papers only.
"""
from __future__ import annotations

import hashlib
import re
import sys
import xml.etree.ElementTree as ET
from itertools import combinations
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent          # .../POC
if not __package__:
    sys.path.insert(0, str(ROOT.parent))
DATA = ROOT / 'data'
RESULTS = ROOT / 'results'
STRUCTURE_CACHE = RESULTS / 'eda_structure.csv'

ROLES = ['development', 'development_H', 'main', 'supplement']
DEV_ROLES = {'development', 'development_H'}
STRATA = ['ACL-2023', 'ACL-2024', 'ACL-2025', 'ACL-2026', 'EACL-2023', 'EACL-2024', 'EACL-2026']
VOLUMES = {'ACL-2023': ('2023.acl', 'long'), 'ACL-2024': ('2024.acl', 'long'),
           'ACL-2025': ('2025.acl', 'long'), 'ACL-2026': ('2026.acl', 'long'),
           'EACL-2023': ('2023.eacl', 'main'), 'EACL-2024': ('2024.eacl', 'long'),
           'EACL-2026': ('2026.eacl', 'long')}

# Reference categorical palette (fixed order, one slot per role).
ROLE_COLORS = {'development': '#257de0', 'development_H': '#f47230', 'main': '#00b894', 'supplement': '#f2a600'}
GRAY = '#c8c8c8'
TEXT_SECONDARY = '#666666'

# Report figures: one ACL column (~3.0 in), saved as vector PDF next to phase2.tex.
REPORT_FIGURES = ROOT.parent / 'report' / 'figures'
COLUMN_WIDTH_IN = 3.2
REPORT_RC = {'font.size': 7, 'axes.labelsize': 7, 'xtick.labelsize': 6.5, 'ytick.labelsize': 6.5,
             'legend.fontsize': 6.5, 'font.family': 'serif'}


def save_report_figure(make, name: str, *args, **kwargs) -> Path:
    """Build a figure with compact report styling and save it as report/figures/<name>.pdf."""
    import matplotlib.pyplot as plt
    REPORT_FIGURES.mkdir(parents=True, exist_ok=True)
    with plt.rc_context(REPORT_RC):
        fig = make(*args, compact=True, **kwargs)
        path = REPORT_FIGURES / f'{name}.pdf'
        fig.savefig(path, bbox_inches='tight', metadata={'CreationDate': None})
    plt.close(fig)
    return path


# --------------------------------------------------------------------------- loading
def load_sample() -> pd.DataFrame:
    """All 60 sampled papers from manifest.csv (development) and manifest_eval.csv (held-out)."""
    dev = pd.read_csv(DATA / 'manifest.csv', encoding='utf-8-sig', dtype=str)
    ev = pd.read_csv(DATA / 'manifest_eval.csv', encoding='utf-8-sig', dtype=str)
    cols = ['paper_id', 'venue', 'year', 'stratum', 'sample_role', 'title', 'sha256']
    df = pd.concat([dev[cols + ['checklist_status']], ev[cols]], ignore_index=True)
    df['pdf'] = df['paper_id'].map(lambda p: DATA / 'originals' / f'{p}.pdf')
    df['sample_role'] = pd.Categorical(df['sample_role'], ROLES, ordered=True)
    df['stratum'] = pd.Categorical(df['stratum'], STRATA, ordered=True)
    return df


# --------------------------------------------------------------------------- structure
REFERENCES = re.compile(r'(?m)^[ \t]*(?:#{1,6}[ \t]+)?References[ \t]*$')
LIMITATIONS = re.compile(r'(?m)^[ \t]*(?:#{1,6}[ \t]+)?(?:\d+\.?\s*)?Limitations?\s*$')
APPENDIX = re.compile(r'(?m)^[ \t]*(?:#{1,6}[ \t]+)?(?:Appendix\b|A\s+[A-Z][a-z]+)')
PRINTED_CHECKLIST = re.compile(r'Responsible\s+NLP\s+Checklist|ACL\s+2023\s+Responsible', re.I)
WORD = re.compile(r'[^\W\d_]+(?:[-\'][^\W\d_]+)*')


def pdf_structure(pdf: Path, content_features: bool) -> dict:
    """Pages and word counts from the PDF text layer; content features only when allowed."""
    from POC.experiments.docling_pdf import read_pdf_pages

    pages = read_pdf_pages(pdf)
    ref = next((i for i, t in enumerate(pages) if REFERENCES.search(t)), None)
    body = pages[:ref] if ref is not None else pages
    out = dict(extractor="docling", pages=len(pages), references_page=(ref + 1) if ref is not None else None,
               words=sum(len(WORD.findall(t)) for t in pages),
               words_before_references=sum(len(WORD.findall(t)) for t in body))
    if content_features:
        after = pages[ref + 1:] if ref is not None else []
        out |= dict(has_limitations=any(LIMITATIONS.search(t) for t in pages[:(ref or 0) + 1]),
                    has_appendix=any(APPENDIX.search(t) for t in after),
                    printed_checklist=any(PRINTED_CHECKLIST.search(t) for t in pages))
    return out


def structure_table(df: pd.DataFrame, refresh: bool = False) -> pd.DataFrame:
    """Per-paper structure, cached in results/eda_structure.csv. Use refresh=True to run Docling."""
    if STRUCTURE_CACHE.exists() and not refresh:
        table = pd.read_csv(STRUCTURE_CACHE, dtype={'paper_id': str})
        if set(table['paper_id']) != set(df['paper_id']):
            return structure_table(df, refresh=True)
    else:
        table = pd.DataFrame([dict(paper_id=pid, **pdf_structure(Path(pdf), role in DEV_ROLES))
                              for pid, pdf, role in zip(df['paper_id'], df['pdf'], df['sample_role'])])
        RESULTS.mkdir(exist_ok=True)
        table.to_csv(STRUCTURE_CACHE, index=False)
    out = df.merge(table, on='paper_id')
    # A PDF without a usable text layer (scanned or outlined fonts) yields almost no words.
    out['text_layer_ok'] = out['words'] >= MIN_WORDS_PER_PAGE * out['pages']
    return out


MIN_WORDS_PER_PAGE = 50


def median_range(s: pd.Series) -> str:
    s = s.dropna()
    return f'{s.median():,.0f} ({s.min():,.0f}–{s.max():,.0f})' if len(s) else '–'


def length_summary(st: pd.DataFrame, by: str) -> pd.DataFrame:
    """Pages over all papers; words only over papers with a usable text layer."""
    g = st.groupby(by, observed=True)
    ok = st[st['text_layer_ok']].groupby(by, observed=True)
    return pd.DataFrame({'papers': g.size(),
                         'no text layer': g['text_layer_ok'].apply(lambda s: int((~s).sum())),
                         'pages, median (range)': g['pages'].apply(median_range),
                         'words, median (range)': ok['words'].apply(median_range),
                         'words before References': ok['words_before_references'].apply(median_range)})


NOT_INSPECTED = 'not inspected'   # held-out content features stay unseen before rating


def eda_table(st: pd.DataFrame) -> pd.DataFrame:
    """Values for tab:eda in phase2.tex: development (10) beside main (40).

    Content rows are filled for development only; for main they are withheld by design.
    Duplicate and overlap rows are computed over the papers of each column against all 60.
    """
    masked = pd.read_csv(RESULTS / 'corpus_eda.csv', encoding='utf-8-sig', dtype=str)
    n_masked = masked['masked_pages'].fillna('').str.len().gt(0).sum()
    columns = {}
    for name, part in (('development', st[st['sample_role'].isin(DEV_ROLES)]),
                       ('main', st[st['sample_role'] == 'main'])):
        n, ok = len(part), part[part['text_layer_ok']]
        others = st.loc[~st.index.isin(part.index), 'paper_id']
        dev = name == 'development'
        dup = [int(part['paper_id'].duplicated().sum()),
               int(part['title'].map(normalise_title).duplicated().sum()),
               int(part['sha256'].duplicated().sum())]
        columns[f'{name} ({n})'] = {
            'Pages per paper, median (range)': median_range(part['pages']),
            'Words per paper, median (range)': median_range(ok['words']),
            'Words before References, median (range)': median_range(ok['words_before_references']),
            'Papers with a usable text layer': f'{len(ok)}/{n}',
            'Papers with a Limitations section':
                f"{int(part['has_limitations'].sum())}/{n}" if dev else NOT_INSPECTED,
            'Papers with appendices; with checklist attachment':
                f"{int(part['has_appendix'].sum())}; {int((part['checklist_status'] == 'SEPARATE_ATTACHMENT').sum())}"
                if dev else NOT_INSPECTED,
            'Printed checklists masked (text-level check)':
                f"{n_masked}/{int(part['printed_checklist'].sum())}" if dev else NOT_INSPECTED,
            'Duplicate IDs; titles; checksums': '; '.join(map(str, dup)),
            'Overlap with other roles': str(int(part['paper_id'].isin(others).sum())),
        }
    return pd.DataFrame(columns)


# --------------------------------------------------------------------------- population
def population_pages() -> pd.DataFrame:
    """Page counts of every paper in the 7 ranked frames, from the Anthology XML <pages>a-b</pages>.

    (The frame CSVs have empty page columns: collect.py read pages/first, see finding F11.)
    """
    rows = []
    for stratum, (collection, volume_id) in VOLUMES.items():
        frame = set(pd.read_csv(DATA / 'frames' / f'{collection}-{volume_id}.csv',
                                encoding='utf-8-sig', dtype=str)['paper_id'])
        tree = ET.parse(DATA / 'metadata' / f'{collection}.xml')
        volume = next(v for v in tree.getroot().findall('volume') if v.get('id') == volume_id)
        for paper in volume.findall('paper'):
            pid = f"{collection}-{volume_id}.{paper.get('id')}"
            span = re.fullmatch(r'(\d+)[-–](\d+)', (paper.findtext('pages') or '').strip())
            if pid in frame and span:
                rows.append(dict(paper_id=pid, stratum=stratum,
                                 xml_pages=int(span[2]) - int(span[1]) + 1))
    out = pd.DataFrame(rows)
    out['stratum'] = pd.Categorical(out['stratum'], STRATA, ordered=True)
    return out


def plot_pages_vs_population(st: pd.DataFrame, pop: pd.DataFrame, compact: bool = False):
    """Population page counts per stratum (gray box) with the sampled papers as dots by role."""
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(COLUMN_WIDTH_IN, 2.5) if compact else (9, 4.2))
    data = [pop.loc[pop['stratum'] == s, 'xml_pages'] for s in STRATA]
    ax.boxplot(data, positions=range(len(STRATA)), widths=0.55, showfliers=False, patch_artist=True,
               boxprops=dict(facecolor='#efefef', edgecolor=GRAY), medianprops=dict(color=TEXT_SECONDARY),
               whiskerprops=dict(color=GRAY), capprops=dict(color=GRAY))
    offsets = {'development': -0.18, 'development_H': -0.06, 'main': 0.06, 'supplement': 0.18}
    for role in ROLES:
        sub = st[st['sample_role'] == role]
        x = sub['stratum'].cat.codes + offsets[role]
        ax.scatter(x, sub['pages'], s=14 if compact else 36, color=ROLE_COLORS[role], edgecolor='white',
                   linewidth=0.8 if compact else 1.5, label=f'{role} (n={len(sub)})', zorder=3)
    labels = [s.replace('-', '\n') for s in STRATA] if compact else STRATA
    ax.set_xticks(range(len(STRATA)), labels)
    ax.set_ylabel('Pages per paper')
    if not compact:   # the report caption carries the title
        ax.set_title('Sampled papers against the page distribution of their stratum', loc='left', fontsize=11)
    ax.grid(axis='y', color='#eeeeee')
    ax.set_axisbelow(True)
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
    ax.legend(frameon=False, fontsize=None if compact else 8, ncol=2 if compact else 4, loc='upper left',
              bbox_to_anchor=(0, -0.2 if compact else -0.1))
    fig.tight_layout()
    return fig


# --------------------------------------------------------------------------- step 7 checks
def normalise_title(title: str) -> str:
    return re.sub(r'[^a-z0-9]+', ' ', title.casefold()).strip()


def duplicate_checks(df: pd.DataFrame) -> pd.DataFrame:
    keys = {'Anthology ID': df['paper_id'], 'normalised title': df['title'].map(normalise_title),
            'SHA-256 (manifest)': df['sha256']}
    return pd.DataFrame([dict(key=k, papers=len(v), unique=v.nunique(), duplicates=int(v.duplicated().sum()))
                         for k, v in keys.items()]).set_index('key')


def role_overlap(df: pd.DataFrame) -> pd.DataFrame:
    """Pairwise ID overlap between roles; every off-diagonal cell must be 0."""
    ids = {r: set(df.loc[df['sample_role'] == r, 'paper_id']) for r in ROLES}
    m = pd.DataFrame(0, index=ROLES, columns=ROLES)
    for a in ROLES:
        for b in ROLES:
            m.loc[a, b] = len(ids[a]) if a == b else len(ids[a] & ids[b])
    return m


def file_integrity(df: pd.DataFrame) -> pd.DataFrame:
    """Recompute SHA-256 of every local PDF and compare with the manifest."""
    actual = df['pdf'].map(lambda p: hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else None)
    status = pd.Series('match', index=df.index)
    status[actual.isna()] = 'missing'
    status[actual.notna() & (actual != df['sha256'])] = 'MISMATCH'
    return df.assign(integrity=status).groupby(['sample_role', 'integrity'], observed=True).size().unstack(fill_value=0)


ANTHOLOGY_ID = re.compile(r'\b20\d\d\.(?:acl|eacl)-(?:long|main)\.\d+\b')


def e2_overlap(df: pd.DataFrame, e2_path: Path | None = None) -> pd.DataFrame | None:
    """Sampled papers that also occur in E2 (What Limits Us?, human-coded release).

    Returns None when the E2 file is not available locally. Matching uses any Anthology ID found
    in the file plus normalised titles.
    """
    e2_path = e2_path or DATA / 'external_internal_only' / 'E2_human_code.csv'
    if not e2_path.exists():
        return None
    e2 = pd.read_csv(e2_path, dtype=str).fillna('')
    text = e2.astype(str).agg(' '.join, axis=1)
    e2_ids = set(ANTHOLOGY_ID.findall(' '.join(text)))
    e2_titles = {normalise_title(t) for col in e2.columns if 'title' in col.lower() for t in e2[col]}
    hit = df['paper_id'].isin(e2_ids) | df['title'].map(normalise_title).isin(e2_titles)
    return df.loc[hit, ['paper_id', 'sample_role', 'stratum']]


# --------------------------------------------------------------------------- E1 comparison
E1_QUESTIONS = {'acl_question_a1': 'A1 limitations', 'acl_question_b1': 'B1 artifacts cited',
                'acl_question_c2': 'C2 experimental setup', 'acl_question_d1': 'D1 instructions to participants'}
E1_STATES = ['Yes', 'No', 'N/A', 'Blank', 'No response', 'Other']


def e1_state(answer) -> str:
    """Normalise an author answer; a '[Yes] Left blank.' stays Yes (missing pointer recorded elsewhere)."""
    text = '' if pd.isna(answer) else str(answer).strip()
    if not text or text.lower() in {'left blank.', 'left blank'}:
        return 'Blank'
    if re.match(r'^\[?\s*yes\b', text, re.I):
        return 'Yes'
    if re.match(r'^\[?\s*(n/a|not applicable)', text, re.I):
        return 'N/A'
    if re.match(r'^\[?\s*no response', text, re.I):
        return 'No response'
    if re.match(r'^\[?\s*no\b', text, re.I):
        return 'No'
    return 'Other'


def e1_declarations() -> pd.DataFrame:
    """Declaration states of the 910 ACL 2023 Main-long papers in E1 (ConfReady), four questions."""
    e1 = pd.read_excel(DATA / 'external_internal_only' / 'ConfReady_all_datasets.xlsx', sheet_name='ACL Main Long')
    counts = {label: e1[col].map(e1_state).value_counts() for col, label in E1_QUESTIONS.items()}
    return pd.DataFrame(counts).T.reindex(columns=E1_STATES).fillna(0).astype(int)


def plot_e1(counts: pd.DataFrame, compact: bool = False):
    """100% horizontal bars per question; Yes first so the Yes shares line up on the left edge."""
    import matplotlib.pyplot as plt
    colors = dict(zip(E1_STATES, ['#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac', '#6a4ce2']))
    share = counts.div(counts.sum(axis=1), axis=0)
    if compact:   # 'A1 limitations' -> 'A1' so the bars keep the column width
        share.index = [q.split()[0] for q in share.index]
    states = [s for s in E1_STATES if counts[s].sum() > 0]
    fig, ax = plt.subplots(figsize=(COLUMN_WIDTH_IN, 1.7) if compact else (9, 2.8))
    left = pd.Series(0.0, index=share.index)
    for state in states:
        ax.barh(share.index, share[state], left=left, color=colors[state], edgecolor='white',
                linewidth=1 if compact else 2, height=0.6, label=state)
        left += share[state]
    for i, q in enumerate(counts.index):
        ax.text(0.01, i, f"Yes {counts.loc[q, 'Yes']}/{counts.loc[q].sum()}", va='center',
                color='white', fontsize=6 if compact else 8, fontweight='bold')
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.xaxis.set_major_formatter(lambda v, _: f'{v:.0%}')
    if not compact:
        ax.set_title('E1: author declarations, ACL 2023 Main-long (n=910)', loc='left', fontsize=11)
    for side in ('top', 'right', 'left'):
        ax.spines[side].set_visible(False)
    ax.legend(frameon=False, fontsize=None if compact else 8, ncol=3 if compact else len(states),
              loc='upper left', bbox_to_anchor=(0, -0.22 if compact else -0.15))
    fig.tight_layout()
    return fig


# --------------------------------------------------------------------------- labels (pilot)
def pilot_label_counts() -> pd.DataFrame:
    """final_label counts per criterion over the four rater workbooks (empty until the pilot is rated)."""
    frames = [pd.read_excel(p, sheet_name='Ratings', dtype=str)
              for p in sorted((ROOT / 'annotation' / 'per_rater').glob('rater_[A-D].xlsx'))]
    ratings = pd.concat(frames, ignore_index=True)
    status = ratings['record_status'].value_counts()
    labels = ratings.dropna(subset=['final_label']).groupby(['criterion', 'final_label']).size().unstack(fill_value=0)
    return status, labels

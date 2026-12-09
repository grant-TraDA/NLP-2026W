"""Pick about N headlines per period from all candidate files.

Usage: python scripts/select_headlines.py --per-period 500
"""
import argparse
import random
import re

import pandas as pd

from src.harvest.alto import is_boilerplate
from src.harvest.gdelt import SPONSORED, clean_link_text
from src.headlines.clean import NAME_LIKE, SENSITIVE, clean
from src.headlines.normalize import normalize_text
from src.ocr.confidence import text_confidence
from src.ocr.postcorrect import correct
from src.periods import ROOT

MIN_CONF = 0.85
MIN_PDF_RATIO, MIN_PDF_WIDTH = 2.0, 0.22  # size_ratio and rel_width from scripts/split_titles.py
ODD_CHARS = re.compile(r"[\^\[\]{}|\\<>@#~_*]")  # OCR noise in a headline
MASTHEADS = re.compile(r"robotnik|abc|dobry wiecz|wieczór|kurjer|kurier|głos wielkopolski|"
                       r"nowiny codzienne|ilustrowane pismo|partia socjalistyczna$|centralny organ",
                       re.IGNORECASE)
NOT_HEADLINE = re.compile(r"^\W*(I\s+)?([nm]iech żyje|precz z|popierajcie|pamiętajcie|towarzysze i towarzyszki|"
                          r"robotnicy!|proletarjusze|od redakcji|od wydawnictwa|od administracji|"
                          r"numer pojedynczy|prenumerata|dokończenie|ciąg dalszy)", re.IGNORECASE)
FURNITURE = re.compile(r"redakcja i administracja|numer pojedynczy|opłata pocztowa|cena numeru|"
                       r"proletar[ij]usze wszystkich|konto czekowe|kasa oszczędności|"
                       r"\bo godz\.|\bw lokalu\b|wstęp wolny|wyszł[aoy] z druku|czytelnicy!|"
                       r"jutro \d+ stron|na stronie \d|zwołane na dzień|konkurs filmowy|"
                       r"^wyd\. [a-d]\b|\bnr \d+ \(\d+\)", re.IGNORECASE)
BODY_TAG = re.compile(r"\((PAP|AP|API|Tel\. ?wł\.?|obsł\. ?wł\.?|Rps\.?|AW)\)", re.IGNORECASE)
PAGE_PREFIX = re.compile(r"^\W*(dziś\s+patrz\s+)?(str|sir|s1r)\.?\s*\d+\s*[:.]?\s+", re.IGNORECASE)
CAPS_NUMBER = re.compile(r"^[^a-ząćęłńóśźż]*\d[^a-ząćęłńóśźż]*$")
PRICE_PREFIX = re.compile(r"^.{0,30}?\bCena\s+\d+\s*(zł|gr)\.?\s+", re.IGNORECASE)
FIRST_NAMES = set("""adam agata agnieszka aleksander aleksandra andrzej anna barbara bartosz beata
bogdan bogusław cezary czesław dariusz dorota edward elżbieta ewa grażyna grzegorz halina henryk
irena jacek jadwiga jakub jan janina janusz jarosław jerzy joanna józef juliusz kamil karol
katarzyna kazimierz konrad krystyna krzysztof leszek lech maciej magdalena małgorzata marcin marek
maria mariusz marta mateusz michał mieczysław mirosław monika paweł piotr przemysław rafał robert
roman ryszard sławomir stanisław stefan sylwester szymon tadeusz teresa tomasz urszula wacław
waldemar wiesław witold władysław wojciech zbigniew zdzisław zenon zofia zygmunt""".split())


def is_person_name(text: str) -> bool:
    words = text.split()
    return 2 <= len(words) <= 3 and words[0].lower() in FIRST_NAMES and all(w[:1].isupper() for w in words)


def use_title(text: str, row) -> str:
    """The article's own title instead of the link text when the link text is cut
    ("... nowa p...") or carries page furniture ("TYLKO U NAS Smarzowski ...")."""
    for f in ("og_title", "h1", "title"):
        title = " ".join(str(row.get(f) or "").split())
        if title in ("", "-", "nan") or len(title.split()) < 3:
            continue
        stem = re.sub(r"\s*(\.\.\.|…)$", "", text)
        start = " ".join(stem.split()[:-1]).casefold()
        if len(title) > len(stem) and start and title.casefold().startswith(start):
            return title  # cut link text
        if len(title) >= 15 and title.casefold() in text.casefold() and title != text:
            return title  # furniture around the title
    return text


def tidy(row) -> tuple[str, str]:
    """(text to use, OCR fixes made) for one candidate."""
    text = str(row["text"]).strip()
    if row["extraction"] in ("gdelt", "wayback"):
        text = clean_link_text(text)
        return text if not row.get("og_title") else use_title(text, row), ""
    if row["extraction"] in ("alto", "pdf"):
        title = str(row.get("main_title") or "").strip()
        if title and title != "nan":
            text = title  # the title without its subtitle (scripts/split_titles.py)
        for prefix in (PRICE_PREFIX, PAGE_PREFIX):
            m = prefix.match(text)
            if m and len(text[m.end():].split()) >= 2:
                text = text[m.end():]
        text = re.sub(r"\s+['\"]$", "", text)  # stray quote at the end of a PDF line
        text, fixes = correct(text)
        return text, ", ".join(fixes)
    return text, ""


def auto_ok(text: str, conf: float) -> bool:
    """True if an unreviewed candidate looks like a clean headline."""
    t = str(text).strip()
    first = next((c for c in t if c.isalpha()), "")
    return (conf >= MIN_CONF and len(t) >= 8 and len(t.split()) >= 2 and len(t) <= 200
            and first.isupper() and not t.endswith("-") and not is_boilerplate(t)
            and not ODD_CHARS.search(t) and not SPONSORED.search(t)
            and not (MASTHEADS.search(t) and len(t.split()) <= 4)
            and not (CAPS_NUMBER.match(t) and len(t.split()) <= 3)
            and not is_person_name(t) and not re.fullmatch(r"\w+, \w+", t)
            and not NOT_HEADLINE.search(t) and not BODY_TAG.search(t) and not FURNITURE.search(t)
            and not (SENSITIVE.search(t) and NAME_LIKE.search(t)))  # private persons


def load(name: str, group_col: str, extraction: str, period: str | None = None) -> pd.DataFrame:
    path = ROOT / "data/interim" / name
    if not path.exists():
        return pd.DataFrame()
    df = pd.read_csv(path, dtype={"keep": str})
    if period:
        df["period"] = period
    df["group"] = df[group_col].astype(str)
    df["extraction"] = extraction
    df["cand_file"], df["cand_row"] = name, df.index
    return df


def pick(df: pd.DataFrame, n: int, rng: random.Random) -> pd.DataFrame:
    """Round robin over issues/pages in random order, most prominent first in each.

    A longer pick starts with the same rows as a shorter one (reserve rows come last).
    """
    groups = [g.sort_values("rank").to_dict("records") for _, g in df.groupby("group")]
    rng.shuffle(groups)
    out = []
    while len(out) < n and any(groups):
        for g in groups:
            if g and len(out) < n:
                out.append(g.pop(0))
    return pd.DataFrame(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-period", type=int, default=500)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--reserve", type=int, default=100,
                    help="extra headlines per period for review (data/interim/reserve.csv)")
    args = ap.parse_args()
    rng = random.Random(args.seed)

    meta = pd.read_csv(ROOT / "data/raw/harvest.csv").set_index("object_id")["period"]
    alto = load("alto_candidates.csv", "object_id", "alto")
    if not alto.empty:
        alto["period"] = alto["object_id"].map(meta)
    parts = [alto, load("pdf_candidates.csv", "edition", "pdf", "prl"),
             load("rz_candidates.csv", "date", "rzeczpospolita", "post1989"),
             load("web_candidates.csv", "page_id", "wayback", "post1989"),
             load("gdelt_candidates.csv", "page_id", "gdelt", "post1989")]
    df = pd.concat([p for p in parts if not p.empty], ignore_index=True)

    df["text_raw"] = df["text"].astype(str).str.strip()
    tidied = [tidy(r) for _, r in df.iterrows()]
    df["text"] = [t for t, _ in tidied]
    df["ocr_fixes"] = [f for _, f in tidied]
    df["conf"] = df["text"].map(text_confidence)
    keep = pd.to_numeric(df["keep"], errors="coerce")
    auto = pd.Series([auto_ok(t, c) for t, c in zip(df["text"], df["conf"])], index=df.index)
    if "size_ratio" in df:  # PDF: small type in one narrow column is mostly article text
        ratio = pd.to_numeric(df["size_ratio"], errors="coerce").fillna(0)
        width = pd.to_numeric(df["rel_width"], errors="coerce").fillna(1)
        auto &= ~((ratio > 0) & (ratio < MIN_PDF_RATIO) & (width < MIN_PDF_WIDTH))
    df["accepted"] = (keep == 1) | (keep.isna() & auto)
    df["reviewed"] = keep.notna()
    usable = clean(df[df["accepted"]].copy())
    print("usable after filters and dedup:")
    print(usable.groupby(["period", "extraction"]).size().to_string())

    chosen, reserve = [], []
    for period, g in usable.groupby("period"):
        sources = sorted(g["extraction"].unique())
        quota, left = {}, args.per_period  # split evenly, leftovers go to larger sources
        for i, src in enumerate(sorted(sources, key=lambda x: (g["extraction"] == x).sum())):
            quota[src] = min(left // (len(sources) - i), int((g["extraction"] == src).sum()))
            left -= quota[src]
        for src in sources:
            part = g[g["extraction"] == src]
            extra = round(args.reserve * quota[src] / max(args.per_period, 1))
            confirmed = part[part["reviewed"] & (pd.to_numeric(part["keep"], errors="coerce") == 1)]
            ordered = pick(part.drop(confirmed.index), quota[src] + extra, rng)
            ordered = pd.concat([confirmed, ordered], ignore_index=True)
            chosen.append(ordered.iloc[:quota[src]])
            reserve.append(ordered.iloc[quota[src]:quota[src] + extra])
        sel = pd.concat(chosen[-len(sources):])
        print(f"{period}: {len(sel)} selected", sel["extraction"].value_counts().to_dict())
    out = pd.concat(chosen, ignore_index=True)
    out["date"] = out["date"].astype(str)
    out.insert(0, "id", [f"h{n:05d}" for n in range(1, len(out) + 1)])
    out["text_norm"] = out["text"].map(normalize_text)
    cols = ["id", "period", "newspaper", "date", "text", "text_norm", "text_raw", "ocr_fixes", "source", "license",
            "extraction", "conf", "reviewed", "needs_review", "cand_file", "cand_row"]
    path = ROOT / "data/processed/headlines.csv"
    out[[c for c in cols if c in out.columns]].to_csv(path, index=False, encoding="utf-8-sig")
    print(f"{len(out)} headlines -> {path}")
    res = pd.concat(reserve, ignore_index=True)
    res["date"] = res["date"].astype(str)
    res[[c for c in cols if c in res.columns and c != "id"]].to_csv(
        ROOT / "data/interim/reserve.csv", index=False, encoding="utf-8-sig")
    print(f"{len(res)} reserve headlines -> data/interim/reserve.csv")


if __name__ == "__main__":
    main()

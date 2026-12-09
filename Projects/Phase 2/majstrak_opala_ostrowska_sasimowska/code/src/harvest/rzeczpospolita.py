"""Titles from the Korpus Rzeczpospolitej (D. Weiss), 1993 - March 2002."""
import glob
import html
import random
import re
import subprocess
import tempfile
import zipfile
from pathlib import Path

SEVEN_ZIP = r"C:\Program Files\7-Zip\7z.exe"
SKIP_TITLE = re.compile(
    r"^(ustawa|rozporządzenie|obwieszczenie|uchwała|zarządzenie|postanowienie|wyrok|"
    r"notowania|wyniki|kursy|tabela|kalendarz|program|kronika|rynek - \d|ogłoszeni|"
    r"komunikat|sprostowanie|errata|w skrócie|krótko|listy)\b",
    re.IGNORECASE,
)
SKIP_RUBRIC = {"WYNIKI", "NOTOWANIA", "TABELA", "KURSY", "PROGRAM TV", "KALENDARZ"}


def months(zip_path) -> list[str]:
    with zipfile.ZipFile(zip_path) as z:
        return sorted(Path(n).stem for n in z.namelist() if n.endswith(".rar"))


def _cell(parts: list[str], label: str) -> str:
    return parts[parts.index(label) + 1] if label in parts and parts.index(label) + 1 < len(parts) else ""


def parse_article(raw: bytes) -> dict:
    s = raw.decode("iso-8859-2", "replace")
    i = s.find("Informacje o doku")
    parts = [p.strip() for p in html.unescape(re.sub(r"<[^>]+>", "|", s[i:i + 4000])).split("|")
             if p.strip()]
    title = " ".join(_cell(parts, "Tytuł").split())
    date = _cell(parts, "Data wydania").replace(".", "-")
    after = parts[parts.index("Artykuł w") + 1:] if "Artykuł w" in parts else parts
    rubric = next((p for p in after[:6] if p.isupper() and 2 < len(p) < 40 and p != "ROL"), "")
    return {"title": title, "date": date, "rubric": rubric}


def keep_title(art: dict) -> bool:
    t = art["title"]
    return (len(t.split()) >= 2 and len(t) <= 200 and not SKIP_TITLE.search(t)
            and art["rubric"] not in SKIP_RUBRIC and not t.isupper())


def _rar_names(rar: str) -> list[str]:
    """File names inside a RAR, without unpacking (7z technical listing)."""
    res = subprocess.run([SEVEN_ZIP, "l", "-slt", "-ba", rar], check=True, capture_output=True)
    text = res.stdout.decode("utf-8", "replace")
    return [line[7:].strip() for line in text.splitlines()
            if line.startswith("Path = ") and line.lower().endswith((".html", ".htm"))]


def month_articles(zip_path, month: str, n_days: int | None = None, rng=None) -> list[dict]:
    """Articles of one month (file id, date, title, rubric).

    With n_days, only the files of n_days random days are unpacked: a whole month
    is ~3000 files, and writing them all to disk is slow (antivirus scanning).
    """
    with tempfile.TemporaryDirectory() as tmp, zipfile.ZipFile(zip_path) as z:
        rar = z.extract(f"Rzeczpospolita/{month}.rar", tmp)
        names = _rar_names(rar)
        if n_days:
            days = sorted({Path(n).name[:8] for n in names})
            chosen = set((rng or random).sample(days, k=min(n_days, len(days))))
            names = [n for n in names if Path(n).name[:8] in chosen]
        if not names:
            return []
        listfile = Path(tmp) / "files.txt"
        listfile.write_text("\n".join(names), encoding="utf-8")
        subprocess.run([SEVEN_ZIP, "x", "-y", f"-o{tmp}/out", rar, f"@{listfile}"],
                       check=True, capture_output=True)
        out = []
        for path in sorted(glob.glob(f"{tmp}/out/**/*.htm*", recursive=True)):
            art = parse_article(Path(path).read_bytes())
            art["file_id"] = Path(path).stem
            out.append(art)
        return out
